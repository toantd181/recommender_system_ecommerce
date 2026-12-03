"""Does using event_type and event_time more directly help the logged-in users?

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python src/run_timetype.py [--nov data/nov_u5.parquet]

Baseline = the router already chosen for the 'new products only' protocol (results/router_new.json).
New members of the fusion (src/timetype.py):
  repeat  - the user's own items ranked by P(come back | strongest earlier event, recency)
  intent  - co-visitation neighbours of the user's last events, weighted by event type and age
Stage 1 (validation 17-23/11): for each group (light, heavy) pick the weights of repeat / intent
(0 = not used) by ndcg@10 under the STANDARD protocol (the repeat module cannot help 'new only': it
only returns items the user already touched). Stage 2 (test 24-30/11): baseline router vs the new one,
once, under both protocols, with paired bootstrap. Writes results/timetype.{txt,json}.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evalkit import GROUPS, bootstrap_ci, evaluate, load_events, paired_bootstrap, three_way_split  # noqa: E402
from router import HybridRouter, RankFusion  # noqa: E402
from run_full import COLS, build  # noqa: E402
from timetype import RecentIntent, RepeatModel  # noqa: E402

VAL_START, TEST_START = "2019-11-17", "2019-11-24"
W_REPEAT, W_INTENT = (0, 1, 2, 3, 4), (0, 0.5, 1)
LOG: list[str] = []
T0 = time.time()


def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def gm(res, g, metric="ndcg@10"):
    pu = res.per_user
    return float(pu.loc[pu["group"] == g, metric].mean())


def modules(cfg, fit_df, threads, use_intent):
    # the memory-hungry modules first, while little else is resident (the full month is tight in 14 GB)
    repeat, intent = RepeatModel(), (RecentIntent() if use_intent else None)
    for name, m in (("repeat", repeat), ("intent", intent)):
        if m is None:
            continue
        t = time.time()
        m.fit(fit_df)
        gc.collect()
        log(f"  fitted {name} in {time.time() - t:.0f}s")
    mods = build(cfg, fit_df, threads)
    return mods, repeat, intent


def variant(base, repeat, intent, wr, wi):
    members, weights = [base], [1.0]
    if wr:
        members.append(repeat); weights.append(wr)
    if wi:
        members.append(intent); weights.append(wi)
    return base if len(members) == 1 else RankFusion(members, weights)


def stage1(args, cfg, routing, fit_v, val, use_intent):
    """Validation: weights of repeat / intent per group, by ndcg@10 under the protocol given by --select."""
    log(f"######## STAGE 1 – validation {VAL_START} → {TEST_START}, protocol '{args.select}', ndcg@10")
    w_intent = W_INTENT if use_intent else (0,)
    mods, repeat, intent = modules(cfg, fit_v, args.threads, use_intent)
    rows, scores = [], {}
    for g in ("light", "heavy"):
        base = mods[routing[g]]
        for wr, wi in itertools.product(W_REPEAT, w_intent):
            res = evaluate(variant(base, repeat, intent, wr, wi), fit_v, val, fit=False,
                           only_new=args.select == "new", keep_recs=False)
            scores[(g, wr, wi)] = gm(res, g)
            rows.append({"group": g, "w_repeat": wr, "w_intent": wi, "ndcg@10": scores[(g, wr, wi)]})
            del res
            gc.collect()
        log(f"  {g}: scored {len(W_REPEAT) * len(w_intent)} variants")
    tab = pd.DataFrame(rows)
    log(tab.pivot_table(index=["group", "w_repeat"], columns="w_intent", values="ndcg@10").round(4).to_string())
    chosen = {g: max(((wr, wi) for wr in W_REPEAT for wi in w_intent), key=lambda w: scores[(g,) + w])
              for g in ("light", "heavy")}
    log("CHOSEN (w_repeat, w_intent):", chosen, "| baseline routing:", routing)
    return chosen


def stage2(args, cfg, routing, fit_t, test, chosen, use_intent):
    log(f"######## STAGE 2 – test {TEST_START} → end (single run)")
    mods, repeat, intent = modules(cfg, fit_t, args.threads, use_intent)
    base_router = HybridRouter({g: mods[n] for g, n in routing.items()})
    new_router = HybridRouter({"unseen": mods[routing["unseen"]],
                               **{g: variant(mods[routing[g]], repeat, intent, *chosen[g]) for g in ("light", "heavy")}})
    for r in (base_router, new_router):
        r.fit(fit_t)
    systems = {"Router (baseline)": base_router, "Router (time+type)": new_router, "Repeat only": repeat}
    if use_intent:
        systems["Intent only"] = intent
    out = {"chosen": {g: list(w) for g, w in chosen.items()}, "baseline_routing": routing, "test": {}}
    for proto, only_new in (("all", False), ("new", True)):
        log(f"-- protocol '{proto}'")
        res = {}
        for n, m in systems.items():
            res[n] = evaluate(m, fit_t, test, name=n, fit=False, only_new=only_new, keep_recs=False)
        blk = {}
        for n, r in res.items():
            pu = r.per_user
            h, d = bootstrap_ci(pu["hit@10"].to_numpy()), bootstrap_ci(pu["ndcg@10"].to_numpy())
            groups = {g: float(pu.loc[pu["group"] == g, "hit@10"].mean()) for g in GROUPS}
            blk[n] = {"n_users": len(pu), "hit@10": list(h), "ndcg@10": list(d), "groups_hit@10": groups}
            log(f"  {n:20s} n={len(pu):6d} hit@10 {h[0]:.4f} [{h[1]:.4f}, {h[2]:.4f}] ndcg@10 {d[0]:.4f}  " +
                " ".join(f"{g}:{groups[g]:.4f}" for g in GROUPS))
        a = res["Router (time+type)"].per_user.set_index("user_id")
        b = res["Router (baseline)"].per_user.set_index("user_id").loc[a.index]
        for m in ("hit@10", "ndcg@10"):
            dl = paired_bootstrap(a[m].to_numpy(), b[m].to_numpy())
            blk[f"time+type - baseline:{m}"] = list(dl)
            log(f"  time+type - baseline {m}: {dl[0]:+.4f} [{dl[1]:+.4f}, {dl[2]:+.4f}] p={dl[3]:.3f}")
        out["test"][proto] = blk
        del res
        gc.collect()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nov", default="data/nov_u5.parquet")
    ap.add_argument("--cfg", default="results/router.json")
    ap.add_argument("--routing", default="results/router_new.json", help="json with 'routing' or 'routing_new'")
    ap.add_argument("--out", default="results/timetype")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-intent", action="store_true",
                    help="drop RecentIntent (its pure-Python co-visitation is too heavy for the full month)")
    ap.add_argument("--stage", choices=["1", "2", "both"], default="both",
                    help="1 = pick weights on validation; 2 = test (reads the weights saved by stage 1)")
    ap.add_argument("--select", choices=["all", "new"], default="all",
                    help="protocol whose validation ndcg@10 picks the weights (new = 'new products only')")
    args = ap.parse_args()

    cfg = json.loads(Path(args.cfg).read_text())
    rj = json.loads(Path(args.routing).read_text())
    routing = rj.get("routing") or rj["routing_new"]
    use_intent = not args.no_intent
    df = load_events(args.nov, columns=COLS + ["user_session"])
    fit_v, val, fit_t, test = three_way_split(df, VAL_START, TEST_START)
    log(f"loaded {len(df):,} events; fit(val) {len(fit_v):,}, val {len(val):,}, fit(test) {len(fit_t):,}, test {len(test):,}")
    chosen_path = Path(args.out + "_chosen.json")

    if args.stage in ("1", "both"):
        chosen = stage1(args, cfg, routing, fit_v, val, use_intent)
        chosen_path.parent.mkdir(parents=True, exist_ok=True)
        chosen_path.write_text(json.dumps({g: list(w) for g, w in chosen.items()}))
        Path(args.out + "_stage1.txt").write_text("\n".join(LOG) + "\n")
        gc.collect()
    if args.stage in ("2", "both"):
        chosen = {g: tuple(w) for g, w in json.loads(chosen_path.read_text()).items()}
        out = stage2(args, cfg, routing, fit_t, test, chosen, use_intent)
        Path(args.out + ".txt").write_text("\n".join(LOG) + "\n")
        Path(args.out + ".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        log("saved", args.out + ".txt", args.out + ".json")


if __name__ == "__main__":
    main()

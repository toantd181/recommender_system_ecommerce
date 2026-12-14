"""Can type/time-aware co-visitation (OTTO-style) help logged-in users find NEW products?

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/run_typed_covis.py [--nov data/nov_u5.parquet]

Baseline = Router (time+type): the router chosen for 'new products only' (results/router_new.json) plus the
repeat module (src/timetype.py), with the repeat weight 2 for both groups (best on validation without
RecentIntent, results/timetype.txt). The repeat module only re-ranks products the user already touched,
so it cannot help 'new products only'; this script adds an exploration member to the same RankFusion:
  typed   - TypedCoVisit (src/typed_covis.py): click->cart/purchase pairs of the same user within 24 h,
            queried with the user's last 31 days weighted by event type and age, seen products removed
  intent  - RecentIntent (src/timetype.py): session co-visitation queried the same way, seen products removed
  both    - typed and intent with the same weight
Selection rule (fixed before looking at the test week): per group (light, heavy) pick (member, weight)
with the best validation ndcg@10 under 'new products only', among the settings whose validation ndcg@10
under the standard protocol is at most 0.002 below the baseline (weight 0). Test week: once, both
protocols, paired bootstrap against the baseline. Writes results/typed_covis.{txt,json}.
"""
from __future__ import annotations

import argparse
import gc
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
from typed_covis import TypedCoVisit  # noqa: E402

VAL_START, TEST_START = "2019-11-17", "2019-11-24"
W_REPEAT = {"light": 2, "heavy": 2}
WEIGHTS = (0.25, 0.5, 1, 2)
MEMBERS = ("typed", "intent", "both")
TOL = 0.002
LOG: list[str] = []
T0 = time.time()


def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


class DropSeen:
    """Wrap a recommender: remove products the user already touched (reuses TypedCoVisit's seen index)."""

    def __init__(self, model, seen_from: TypedCoVisit):
        self.m, self.s = model, seen_from

    def recommend(self, user_ids, k):
        out = self.m.recommend(user_ids, 3 * k)
        return {u: [b for b in lst if b not in self.s._seen(u)][:k] for u, lst in out.items()}


def fit_all(cfg, fit_df, threads, use_intent=True):
    repeat, typed = RepeatModel(), TypedCoVisit(query_days=31, last_n=40, w_b2b=0)
    intent = RecentIntent() if use_intent else None
    for name, m in (("repeat", repeat), ("typed", typed), ("intent", intent)):
        if m is None:
            continue
        t = time.time()
        m.fit(fit_df)
        gc.collect()
        log(f"  fitted {name} in {time.time() - t:.0f}s")
    mods = build(cfg, fit_df, threads)
    return mods, repeat, typed, (DropSeen(intent, typed) if intent is not None else None)


def system(base, repeat, typed, intent, wr, member, w):
    members, weights = [base, repeat], [1.0, wr]
    if w:
        if member in ("typed", "both"):
            members.append(typed); weights.append(w)
        if member in ("intent", "both"):
            members.append(intent); weights.append(w)
    return RankFusion(members, weights)


def gm(res, g):
    pu = res.per_user
    return float(pu.loc[pu["group"] == g, "ndcg@10"].mean())


def stage1(cfg, routing, fit_v, val, threads, members):
    log(f"######## STAGE 1 – validation {VAL_START} → {TEST_START}, members {members}")
    mods, repeat, typed, intent = fit_all(cfg, fit_v, threads, use_intent=members != ("typed",))
    rows, chosen = [], {}
    for g in ("light", "heavy"):
        base = mods[routing[g]]
        grid = [("none", 0)] + [(m, w) for m in members for w in WEIGHTS]
        sc = {}
        for member, w in grid:
            s = system(base, repeat, typed, intent, W_REPEAT[g], member, w)
            a = gm(evaluate(s, fit_v, val, fit=False, keep_recs=False), g)
            n = gm(evaluate(s, fit_v, val, fit=False, only_new=True, keep_recs=False), g)
            sc[(member, w)] = (a, n)
            rows.append({"group": g, "member": member, "weight": w, "ndcg_all": a, "ndcg_new": n})
            gc.collect()
        a0 = sc[("none", 0)][0]
        ok = [key for key, (a, n) in sc.items() if a >= a0 - TOL]
        chosen[g] = max(ok, key=lambda key: sc[key][1])
        log(f"  {g}: baseline ndcg all {a0:.4f} new {sc[('none', 0)][1]:.4f}; chosen {chosen[g]} "
            f"-> all {sc[chosen[g]][0]:.4f} new {sc[chosen[g]][1]:.4f}")
    tab = pd.DataFrame(rows)
    log("validation ndcg@10 (standard / new products only):\n" +
        tab.assign(v=tab["ndcg_all"].map("{:.4f}".format) + " / " + tab["ndcg_new"].map("{:.4f}".format))
        .pivot_table(index=["member", "weight"], columns="group", values="v", aggfunc="first").to_string())
    return chosen, rows


def stage2(cfg, routing, fit_t, test, chosen, threads):
    log(f"######## STAGE 2 – test {TEST_START} → end (single run)")
    need_intent = any(c[0] in ("intent", "both") for c in chosen.values())
    mods, repeat, typed, intent = fit_all(cfg, fit_t, threads, use_intent=need_intent)
    base = HybridRouter({"unseen": mods[routing["unseen"]],
                         **{g: system(mods[routing[g]], repeat, typed, intent, W_REPEAT[g], "none", 0) for g in ("light", "heavy")}})
    new = HybridRouter({"unseen": mods[routing["unseen"]],
                        **{g: system(mods[routing[g]], repeat, typed, intent, W_REPEAT[g], *chosen[g]) for g in ("light", "heavy")}})
    for r in (base, new):
        r.fit(fit_t)
    systems = {"Router (time+type)": base, "Router (time+type) + typed co-vis": new, "Typed co-vis only": typed}
    out = {"chosen": {g: list(c) for g, c in chosen.items()}, "routing": routing, "w_repeat": W_REPEAT, "test": {}}
    for proto, only_new in (("all", False), ("new", True)):
        log(f"-- protocol '{proto}'")
        res = {n: evaluate(m, fit_t, test, name=n, fit=False, only_new=only_new, keep_recs=False) for n, m in systems.items()}
        blk = {}
        for n, r in res.items():
            pu = r.per_user
            h, d = bootstrap_ci(pu["hit@10"].to_numpy()), bootstrap_ci(pu["ndcg@10"].to_numpy())
            groups = {g: float(pu.loc[pu["group"] == g, "hit@10"].mean()) for g in GROUPS}
            blk[n] = {"n_users": len(pu), "hit@10": list(h), "ndcg@10": list(d), "groups_hit@10": groups}
            log(f"  {n:36s} n={len(pu):6d} hit@10 {h[0]:.4f} [{h[1]:.4f}, {h[2]:.4f}] ndcg@10 {d[0]:.4f}  " +
                " ".join(f"{g}:{groups[g]:.4f}" for g in GROUPS))
        a = res["Router (time+type) + typed co-vis"].per_user.set_index("user_id")
        b = res["Router (time+type)"].per_user.set_index("user_id").loc[a.index]
        for m in ("hit@10", "ndcg@10"):
            dl = paired_bootstrap(a[m].to_numpy(), b[m].to_numpy())
            blk[f"delta:{m}"] = list(dl)
            log(f"  + typed co-vis - baseline {m}: {dl[0]:+.4f} [{dl[1]:+.4f}, {dl[2]:+.4f}] p={dl[3]:.3f}")
        out["test"][proto] = blk
        del res
        gc.collect()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nov", default="data/nov_u5.parquet")
    ap.add_argument("--cfg", default="results/router.json")
    ap.add_argument("--routing", default="results/router_new.json")
    ap.add_argument("--out", default="results/typed_covis")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--members", default="typed,intent,both",
                    help="exploration members to try; the full month uses 'typed' only (RecentIntent is pure Python)")
    ap.add_argument("--w-repeat", default="2,2", help="repeat weight for light,heavy (full month: 2,3, results/timetype_full_chosen.json)")
    args = ap.parse_args()
    W_REPEAT.update(zip(("light", "heavy"), (float(x) for x in args.w_repeat.split(","))))
    cfg = json.loads(Path(args.cfg).read_text())
    rj = json.loads(Path(args.routing).read_text())
    routing = rj.get("routing") or rj["routing_new"]
    members = tuple(args.members.split(","))
    # user_session is only needed by RecentIntent (session co-visitation); leaving it out saves memory on the full month
    df = load_events(args.nov, columns=COLS + (["user_session"] if members != ("typed",) else []))
    fit_v, val, fit_t, test = three_way_split(df, VAL_START, TEST_START)
    log(f"loaded {len(df):,} events; fit(val) {len(fit_v):,}, val {len(val):,}, fit(test) {len(fit_t):,}, test {len(test):,}")
    chosen, rows = stage1(cfg, routing, fit_v, val, args.threads, members)
    gc.collect()
    out = stage2(cfg, routing, fit_t, test, chosen, args.threads)
    out["validation"] = rows
    Path(args.out + ".txt").write_text("\n".join(LOG) + "\n")
    Path(args.out + ".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    log("saved", args.out + ".txt", args.out + ".json")


if __name__ == "__main__":
    main()

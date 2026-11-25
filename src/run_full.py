"""Logged-in-user evaluation (router) on any events parquet, built to fit a full month in 16 GB.

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python src/run_full.py --nov data/nov_full.parquet --out results/full_users

Same protocol as run_router.py / run_router_new.py: validation 17-23/11 picks the module of each user
group (unseen/light/heavy) from the same candidates, the test week 24-30/11 is scored once, under the
standard protocol and under 'new products only'. Hyperparameters are NOT re-tuned here: ALS and
content-based settings come from results/router.json (chosen on the 5% sample), because every extra fit
on 67M events costs many minutes. Two routings are produced:
  Router (std)  - modules chosen by ndcg@10 under the standard protocol
  Router (new)  - modules chosen by ndcg@10 under 'new products only' (candidates also include trending fusions)
Run it on data/nov_u5.parquet first: it should land close to results/router.txt / router_new.txt.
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
from als import ALSRecommender  # noqa: E402
from baselines import PopularByCategory, PopularRecent  # noqa: E402
from content_based import ContentBased  # noqa: E402
from evalkit import GROUPS, bootstrap_ci, evaluate, load_events, paired_bootstrap, three_way_split  # noqa: E402
from router import HybridRouter, RankFusion  # noqa: E402

VAL_START, TEST_START = "2019-11-17", "2019-11-24"
COLS = ["event_time", "event_type", "product_id", "category_id", "brand", "price", "user_id"]
LOG: list[str] = []
T0 = time.time()


def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def build(cfg: dict, fit_df: pd.DataFrame, threads: int) -> dict:
    als = ALSRecommender(**{**cfg["als"], "threads": threads})
    cb = ContentBased(**cfg["content"])
    pr, pc = PopularRecent(7), PopularByCategory(7)
    for name, m in (("ALS", als), ("ContentBased", cb), ("PopularRecent", pr), ("PopularByCategory", pc)):
        t = time.time()
        m.fit(fit_df)
        log(f"  fitted {name} in {time.time() - t:.0f}s")
    mods = {"PopularRecent": pr, "PopularByCategory": pc, "ALS": als, "ContentBased": cb}
    for wa, wc in [(1, 1), (2, 1), (1, 2)]:
        mods[f"Fusion(ALS×{wa}, Content×{wc})"] = RankFusion([als, cb], [wa, wc])
    for wa, wp in [(1, 1), (2, 1), (1, 2)]:
        mods[f"Fusion(ALS×{wa}, Trending×{wp})"] = RankFusion([als, pr], [wa, wp])
    for wc, wp in [(1, 1), (2, 1), (1, 2)]:
        mods[f"Fusion(Content×{wc}, Trending×{wp})"] = RankFusion([cb, pr], [wc, wp])
    mods["Fusion(ALS×1, Content×1, Trending×1)"] = RankFusion([als, cb, pr], [1, 1, 1])
    return mods


def candidate_names():
    yield from ("PopularRecent", "PopularByCategory", "ALS", "ContentBased")
    yield from (f"Fusion(ALS×{a}, Content×{c})" for a, c in [(1, 1), (2, 1), (1, 2)])
    yield from (f"Fusion(ALS×{a}, Trending×{p})" for a, p in [(1, 1), (2, 1), (1, 2)])
    yield from (f"Fusion(Content×{c}, Trending×{p})" for c, p in [(1, 1), (2, 1), (1, 2)])
    yield "Fusion(ALS×1, Content×1, Trending×1)"


def gm(res, group: str, metric: str = "ndcg@10") -> float:
    pu = res.per_user
    return float(pu.loc[pu["group"] == group, metric].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nov", default="data/nov_u5.parquet")
    ap.add_argument("--cfg", default="results/router.json")
    ap.add_argument("--out", default="results/full_users")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    cfg = json.loads(Path(args.cfg).read_text())
    df = load_events(args.nov, columns=COLS)
    fit_v, val, fit_t, test = three_way_split(df, VAL_START, TEST_START)
    log(f"loaded {len(df):,} events, {df['user_id'].nunique():,} users; fit(val) {len(fit_v):,}, val {len(val):,}, "
        f"fit(test) {len(fit_t):,}, test {len(test):,}")

    # ---- 1. choose the module of each group on validation (each candidate's scores are cached on disk,
    #         so an interrupted run resumes instead of starting over)
    log(f"######## STAGE 1 – validation {VAL_START} → {TEST_START}")
    cache_path = Path(args.out + "_val_cache.json")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    names = list(candidate_names())
    if all(n in cache for n in names):
        log("  all validation scores found in", cache_path)
    else:
        mods = build(cfg, fit_v, args.threads)
        for n, m in mods.items():
            if n in cache:
                continue
            t = time.time()
            std = evaluate(m, fit_v, val, name=n, fit=False, keep_recs=False)
            new = evaluate(m, fit_v, val, name=n, fit=False, only_new=True, keep_recs=False)
            cache[n] = {"std": {g: gm(std, g) for g in GROUPS}, "new": {g: gm(new, g) for g in GROUPS}}
            cache_path.write_text(json.dumps(cache, indent=1))
            del std, new
            gc.collect()
            log(f"  scored {n:38s} {time.time() - t:4.0f}s  std ndcg@10 " + " ".join(f"{g}:{cache[n]['std'][g]:.4f}" for g in GROUPS)
                + " | new " + " ".join(f"{g}:{cache[n]['new'][g]:.4f}" for g in GROUPS))
        del mods
        gc.collect()
    std_cand = [n for n in names if "Trending" not in n]  # run_router.py's candidate set
    chosen_std = {g: max(std_cand, key=lambda n: cache[n]["std"][g]) for g in GROUPS}
    chosen_new = {g: max(names, key=lambda n: cache[n]["new"][g]) for g in GROUPS}
    log("ROUTING (standard protocol):", chosen_std)
    log("ROUTING (new products only):", chosen_new)

    # ---- 2. test, once
    log(f"######## STAGE 2 – test {TEST_START} → end (single run)")
    mods = build(cfg, fit_t, args.threads)
    routers = {"Router (std)": HybridRouter({g: mods[n] for g, n in chosen_std.items()}),
               "Router (new)": HybridRouter({g: mods[n] for g, n in chosen_new.items()})}
    for r in routers.values():
        r.fit(fit_t)
    systems = {**routers, **{n: mods[n] for n in ("ALS", "ContentBased", "PopularByCategory", "PopularRecent")}}
    out = {"events": len(df), "users": int(df["user_id"].nunique()), "routing_std": chosen_std,
           "routing_new": chosen_new, "test": {}}
    for proto, only_new in (("all", False), ("new", True)):
        log(f"-- protocol '{proto}'")
        res = {n: evaluate(m, fit_t, test, name=n, fit=False, only_new=only_new, keep_recs=False) for n, m in systems.items()}
        blk = {}
        for n, r in res.items():
            pu = r.per_user
            h, d = bootstrap_ci(pu["hit@10"].to_numpy()), bootstrap_ci(pu["ndcg@10"].to_numpy())
            groups = {g: {"n_users": int((pu["group"] == g).sum()), "hit@10": float(pu.loc[pu["group"] == g, "hit@10"].mean()),
                          "ndcg@10": float(pu.loc[pu["group"] == g, "ndcg@10"].mean())} for g in GROUPS}
            blk[n] = {"n_users": len(pu), "hit@10": list(h), "ndcg@10": list(d), "groups": groups}
            log(f"  {n:20s} n={len(pu):7d} hit@10 {h[0]:.4f} [{h[1]:.4f}, {h[2]:.4f}] ndcg@10 {d[0]:.4f}  " +
                " ".join(f"{g}:{groups[g]['hit@10']:.4f}" for g in GROUPS))
        for ref_name in ("Router (std)", "Router (new)"):
            ref = res[ref_name].per_user.set_index("user_id")
            for other in ("ALS", "PopularByCategory", "PopularRecent") + (("Router (std)",) if ref_name == "Router (new)" else ()):
                o = res[other].per_user.set_index("user_id").loc[ref.index]
                dlt = paired_bootstrap(ref["hit@10"].to_numpy(), o["hit@10"].to_numpy())
                blk[f"{ref_name} - {other}:hit@10"] = list(dlt)
                log(f"  {ref_name} - {other:18s} hit@10 {dlt[0]:+.4f} [{dlt[1]:+.4f}, {dlt[2]:+.4f}] p={dlt[3]:.3f}")
        out["test"][proto] = blk

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".txt").write_text("\n".join(LOG) + "\n")
    Path(args.out + ".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    log("saved", args.out + ".txt", args.out + ".json")


if __name__ == "__main__":
    main()

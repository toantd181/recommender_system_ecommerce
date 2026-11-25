"""Re-choose the router's module per user group for the 'new products only' protocol, then test once.

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python src/run_router_new.py

Stage 1 (history < 17/11, validation 17-23/11): every candidate is scored with
evaluate(..., only_new=True); for each group (unseen / light / heavy) the candidate with the best ndcg@10
is chosen (same criterion as run_router.py). Candidates: the original ones plus rank-fusions with the
7-day trending list, which is strong on new products (see results/new_items.txt).
Stage 2 (history < 24/11, test 24-30/11): the new router and the original one (results/router.json) are
scored once, under both protocols. ALS / content-based settings are the ones already chosen
(results/router.json); nothing is selected on the test week. Writes results/router_new.{txt,json}.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from als import ALSRecommender  # noqa: E402
from baselines import PopularByCategory, PopularRecent  # noqa: E402
from content_based import ContentBased  # noqa: E402
from evalkit import GROUPS, bootstrap_ci, evaluate, paired_bootstrap, three_way_split  # noqa: E402
from router import HybridRouter, RankFusion  # noqa: E402

VAL_START, TEST_START = "2019-11-17", "2019-11-24"
COLS = ["event_time", "event_type", "product_id", "category_id", "brand", "price", "user_id"]
LOG: list[str] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def candidates(cfg: dict, fit_df: pd.DataFrame) -> dict:
    als, cb = ALSRecommender(**cfg["als"]), ContentBased(**cfg["content"])
    pr, pc = PopularRecent(7), PopularByCategory(7)
    for m in (als, cb, pr, pc):
        m.fit(fit_df)
    mods = {"PopularRecent": pr, "PopularByCategory": pc, "ALS": als, "ContentBased": cb}
    for wa, wc in [(1, 1), (2, 1), (1, 2)]:
        mods[f"Fusion(ALS×{wa}, Content×{wc})"] = RankFusion([als, cb], [wa, wc])
    for wa, wp in [(1, 1), (2, 1), (1, 2)]:
        mods[f"Fusion(ALS×{wa}, Trending×{wp})"] = RankFusion([als, pr], [wa, wp])
    for wc, wp in [(1, 1), (2, 1), (1, 2)]:
        mods[f"Fusion(Content×{wc}, Trending×{wp})"] = RankFusion([cb, pr], [wc, wp])
    mods["Fusion(ALS×1, Content×1, Trending×1)"] = RankFusion([als, cb, pr], [1, 1, 1])
    return mods


def group_mean(res, group: str, metric: str = "ndcg@10") -> float:
    pu = res.per_user
    return float(pu.loc[pu["group"] == group, metric].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nov", default="data/nov_u5.parquet")
    ap.add_argument("--cfg", default="results/router.json")
    ap.add_argument("--out", default="results/router_new")
    args = ap.parse_args()

    cfg = json.loads(Path(args.cfg).read_text())
    df = pd.read_parquet(args.nov, columns=COLS)
    df["event_type"] = df["event_type"].astype("string")
    df = df.sort_values("event_time", kind="stable").reset_index(drop=True)
    fit_v, val, fit_t, test = three_way_split(df, VAL_START, TEST_START)

    # ---- 1. choose on validation, new products only
    log(f"######## STAGE 1 – module per group, validation {VAL_START} → {TEST_START}, new products only "
        "(ndcg@10 / hit@10)")
    mods = candidates(cfg, fit_v)
    val_res = {n: evaluate(m, fit_v, val, name=n, fit=False, only_new=True) for n, m in mods.items()}
    rows = {n: {g: f"{group_mean(r, g):.4f} / {group_mean(r, g, 'hit@10'):.4f}" for g in GROUPS}
            for n, r in val_res.items()}
    log(pd.DataFrame(rows).T.to_string())
    chosen = {g: max(val_res, key=lambda n: group_mean(val_res[n], g)) for g in GROUPS}
    # 'unseen' users have no history: every history-based module falls back to the same trending list
    log("ROUTING CHOSEN (new products only):", chosen)
    log("ROUTING BEFORE (standard protocol): ", cfg["routing"])

    # ---- 2. test once
    log(f"\n######## STAGE 2 – test {TEST_START} → end (single run), both protocols")
    mods = candidates(cfg, fit_t)
    routers = {"Router (mới)": HybridRouter({g: mods[n] for g, n in chosen.items()}),
               "Router (cũ)": HybridRouter({g: mods[n] for g, n in cfg["routing"].items()})}
    for r in routers.values():
        r.fit(fit_t)
    out = {"routing": chosen, "routing_before": cfg["routing"], "test": {}}
    for proto, only_new in (("all", False), ("new", True)):
        log(f"\n-- protocol '{proto}'")
        res = {n: evaluate(m, fit_t, test, name=n, fit=False, only_new=only_new) for n, m in routers.items()}
        res["PopularRecent"] = evaluate(mods["PopularRecent"], fit_t, test, name="PopularRecent", fit=False,
                                        only_new=only_new)
        blk = {}
        for n, r in res.items():
            pu = r.per_user
            h, d = bootstrap_ci(pu["hit@10"].to_numpy()), bootstrap_ci(pu["ndcg@10"].to_numpy())
            groups = {g: float(pu.loc[pu["group"] == g, "hit@10"].mean()) for g in GROUPS}
            blk[n] = {"n_users": len(pu), "hit@10": list(h), "ndcg@10": list(d), "groups_hit@10": groups}
            log(f"  {n:14s} n={len(pu):5d}  hit@10 {h[0]:.4f} [{h[1]:.4f}, {h[2]:.4f}]  ndcg@10 {d[0]:.4f}  "
                + "  ".join(f"{g}:{groups[g]:.4f}" for g in GROUPS))
        ref = res["Router (mới)"].per_user.set_index("user_id")
        for other in ("Router (cũ)", "PopularRecent"):
            o = res[other].per_user.set_index("user_id").loc[ref.index]
            for m in ("hit@10", "ndcg@10"):
                dlt = paired_bootstrap(ref[m].to_numpy(), o[m].to_numpy())
                blk[f"mới-{other}:{m}"] = list(dlt)
                log(f"  Router (mới) - {other:13s} {m}: {dlt[0]:+.4f} [{dlt[1]:+.4f}, {dlt[2]:+.4f}] p={dlt[3]:.3f}")
        out["test"][proto] = blk

    Path(args.out + ".txt").write_text("\n".join(LOG) + "\n")
    Path(args.out + ".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    log("\nsaved", args.out + ".txt", args.out + ".json")


if __name__ == "__main__":
    main()

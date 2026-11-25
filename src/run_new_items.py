"""Score the logged-in-user models on the test week under two protocols, without re-tuning anything.

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python src/run_new_items.py

- "all":  the standard protocol of run_router.py (positives = cart/purchase in the test week). Used as a
          sanity check: it must reproduce results/router.txt.
- "new":  'new products only' (evalkit.new_only): products the user already interacted with before the
          test week are removed from the positives and from every recommendation list (refilled from
          further down). Answers "is the model more than a reminder of what the user already saw?"

The models, their settings and the routing come from results/router.json (chosen on validation by
run_router.py); nothing is selected on the test week here. Writes results/new_items.{txt,json}.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from als import ALSRecommender  # noqa: E402
from baselines import PopularByCategory, PopularRecent  # noqa: E402
from content_based import ContentBased  # noqa: E402
from evalkit import (GROUPS, bootstrap_ci, evaluate, ground_truth, paired_bootstrap, seen_items,  # noqa: E402
                     three_way_split)
from router import HybridRouter, RankFusion  # noqa: E402

VAL_START, TEST_START = "2019-11-17", "2019-11-24"
COLS = ["event_time", "event_type", "product_id", "category_id", "brand", "price", "user_id"]
NAMES = ["Router", "ALS", "ContentBased", "PopularByCategory", "PopularRecent"]
LOG: list[str] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def build(cfg: dict, fit_df: pd.DataFrame) -> dict:
    als, cb = ALSRecommender(**cfg["als"]), ContentBased(**cfg["content"])
    pr, pc = PopularRecent(7), PopularByCategory(7)
    for m in (als, cb, pr, pc):
        m.fit(fit_df)
    mods = {"PopularRecent": pr, "PopularByCategory": pc, "ALS": als, "ContentBased": cb}
    for name in set(cfg["routing"].values()):
        m = re.fullmatch(r"Fusion\(ALS×(\d+), Content×(\d+)\)", name)
        if m:
            mods[name] = RankFusion([als, cb], [int(m.group(1)), int(m.group(2))])
    router = HybridRouter({g: mods[n] for g, n in cfg["routing"].items()})
    router.fit(fit_df)
    mods["Router"] = router
    return mods


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nov", default="data/nov_u5.parquet")
    ap.add_argument("--cfg", default="results/router.json")
    ap.add_argument("--out", default="results/new_items")
    args = ap.parse_args()

    cfg = json.loads(Path(args.cfg).read_text())
    df = pd.read_parquet(args.nov, columns=COLS)
    df["event_type"] = df["event_type"].astype("string")
    df = df.sort_values("event_time", kind="stable").reset_index(drop=True)
    _, _, fit_t, test = three_way_split(df, VAL_START, TEST_START)

    # ---- how much of the test signal is about products the user already knew
    truth, seen = ground_truth(test), seen_items(fit_t)
    pos = [(u, p) for u, ps in truth.items() for p in ps]
    rep_pos = np.mean([p in seen.get(u, ()) for u, p in pos])
    only_rep = np.mean([ps <= seen.get(u, set()) for u, ps in truth.items()])
    log(f"######## Test week {TEST_START} → end: {len(truth):,} users with cart/purchase, {len(pos):,} positive (user, product) pairs")
    log(f"  positives the user had already interacted with before the test week: {rep_pos:.1%}")
    log(f"  users whose positives are ALL previously-seen products (dropped under 'new'): {only_rep:.1%}")

    mods = build(cfg, fit_t)
    out: dict = {"positives_seen_share": float(rep_pos), "users_only_seen_share": float(only_rep), "protocols": {}}
    for proto in ("all", "new"):
        log(f"\n######## Protocol '{proto}'" + (" – new products only" if proto == "new" else " – standard (as run_router.py)"))
        res = {n: evaluate(mods[n], fit_t, test, name=n, fit=False, only_new=proto == "new") for n in NAMES}
        block: dict = {}
        for n, r in res.items():
            pu = r.per_user
            h, d = bootstrap_ci(pu["hit@10"].to_numpy()), bootstrap_ci(pu["ndcg@10"].to_numpy())
            groups = {g: {"n_users": int((pu["group"] == g).sum()),
                          "hit@10": float(pu.loc[pu["group"] == g, "hit@10"].mean()),
                          "ndcg@10": float(pu.loc[pu["group"] == g, "ndcg@10"].mean())} for g in GROUPS}
            block[n] = {"n_users": len(pu), "hit@10": list(h), "ndcg@10": list(d), "groups": groups}
            log(f"  {n:18s} n={len(pu):5d}  hit@10 {h[0]:.4f} [{h[1]:.4f}, {h[2]:.4f}]  ndcg@10 {d[0]:.4f} [{d[1]:.4f}, {d[2]:.4f}]  "
                + "  ".join(f"{g}:{groups[g]['hit@10']:.4f}" for g in GROUPS))
        if proto == "all":  # share of the Router's hits that are products the user had already seen
            hits = [(u, p) for u, recs in res["Router"].recs.items() if u in truth
                    for p in recs[:10] if p in truth[u]]
            share = float(np.mean([p in seen.get(u, ()) for u, p in hits])) if hits else 0.0
            out["router_hits_seen_share"] = share
            log(f"  Router: {share:.1%} of its correct top-10 items are products the user had already interacted with")
        ref = res["Router"].per_user.set_index("user_id")
        for other in ("PopularByCategory", "PopularRecent", "ALS"):
            o = res[other].per_user.set_index("user_id").loc[ref.index]
            dlt = paired_bootstrap(ref["hit@10"].to_numpy(), o["hit@10"].to_numpy())
            block[f"Router-{other}"] = list(dlt)
            log(f"  Router - {other:18s} hit@10: {dlt[0]:+.4f} [{dlt[1]:+.4f}, {dlt[2]:+.4f}] p={dlt[3]:.3f}")
        out["protocols"][proto] = block

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".txt").write_text("\n".join(LOG) + "\n")
    Path(args.out + ".json").write_text(json.dumps(out, indent=1))
    log("\nsaved", args.out + ".txt", args.out + ".json")


if __name__ == "__main__":
    main()

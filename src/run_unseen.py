"""Users with no history ('unseen', ~1/3 of test users): trending list vs. their own in-week browsing.

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python src/run_unseen.py

The router (run_router.py / run_router_new.py) can only give an unseen user the 7-day trending list,
because it looks at history before the window. In the demo a guest is personalised from the products
viewed in the current visit. This script scores that setting:

- query  = products the user viewed in the window BEFORE their first cart/purchase (consecutive
           repeats collapsed); users whose first event is already a cart keep an empty query.
- target = products carted/purchased from that moment on.
- protocols: "all" (every target) and "new" (products in the query removed from targets and from the
  recommendation lists, which are refilled) - the same idea as evalkit.new_only.

Stage 1 picks the session system on validation (17-23/11) by ndcg@10 under "new"; stage 2 scores every
system once on the test week (24-30/11) with paired bootstrap against trending. The LightGBM re-ranker is
trained on validation-week sessions (as in the demo), so it is only scored on the test week.
Writes results/unseen.{txt,json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evalkit import (METRICS, POSITIVE_EVENTS, bootstrap_ci, load_events, paired_bootstrap,  # noqa: E402
                     three_way_split)
from item2vec import CoVisitation, CoVisitThenItem2Vec, Item2Vec, _popular  # noqa: E402
from ltr_session import FEATURES, build, fit_ranker, item_table  # noqa: E402

VAL_START, TEST_START = "2019-11-17", "2019-11-24"
K, PAD = 10, 100
LOG: list[str] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def unseen_queries(fit: pd.DataFrame, window: pd.DataFrame):
    """(user_ids, queries, targets) for users with a cart/purchase in the window and no event in fit."""
    known = set(fit["user_id"].unique())
    w = window[~window["user_id"].isin(known)].sort_values(["user_id", "event_time"], kind="stable")
    pos = w["event_type"].isin(POSITIVE_EVENTS)
    first = w[pos].groupby("user_id")["event_time"].min()
    w = w[w["user_id"].isin(first.index)]
    cut = w["user_id"].map(first)
    before = w[(w["event_time"] < cut) & (w["event_type"] == "view")]
    after = w[(w["event_time"] >= cut) & w["event_type"].isin(POSITIVE_EVENTS)]
    before = before[before["product_id"] != before.groupby("user_id")["product_id"].shift()]
    q = before.groupby("user_id")["product_id"].agg(list)
    t = after.groupby("user_id")["product_id"].agg(set)
    users = t.index.tolist()
    return users, [q.get(u, []) for u in users], [t[u] for u in users]


def with_revisits(prefix: list[int], recs: list[int], n: int) -> list[int]:
    """The n most recently viewed products first (people often cart what they just looked at)."""
    rev = list(dict.fromkeys(reversed(prefix)))[:n]
    return rev + [p for p in recs if p not in rev]


def systems(cv, hyb, trending, P, ltr=None) -> dict[str, list[list[int]]]:
    n = K + PAD
    Q = [p or [-1] for p in P]  # placeholder for empty queries (replaced by trending below)
    # the hybrid reserves i2v_share of the first k slots for Item2Vec: build the top-K at k=K, pad from a long list
    hyb_recs = [a + [p for p in b if p not in set(a)]
                for a, b in zip(hyb.recommend_batch(Q, K), hyb.recommend_batch(Q, n))]
    out = {
        "Thịnh hành (router hiện tại)": [list(trending[:n]) for _ in P],
        "Co-visitation": cv.recommend_batch(Q, n),
        "Co-visitation → Item2Vec": hyb_recs,
        "Co-vis → Item2Vec + 3 đã xem trước": [with_revisits(p, r, 3) for p, r in zip(P, hyb_recs)],
    }
    if ltr is not None:  # (ranker, item table): score every candidate row at once, keep the full ranking
        ranker, items = ltr
        idx = [i for i, p in enumerate(P) if p]
        f = build(cv, hyb.i2v, items, [P[i] for i in idx])
        f = f.assign(s=ranker.predict(f[FEATURES])).sort_values(["qid", "s"], ascending=[True, False])
        ranked = f.groupby("qid")["cand"].agg(list)
        lists = [[] for _ in P]
        for q, i in enumerate(idx):
            lists[i] = ranked.get(q, [])
        out["LightGBM re-ranker"] = [r + [p for p in trending if p not in set(r)] for r in lists]
    # a session model with an empty query has nothing to go on: everyone falls back to trending
    for name, recs in out.items():
        out[name] = [r if p else list(trending[:n]) for p, r in zip(P, recs)]
    return out


def score(recs, P, T, only_new: bool):
    rows = []
    for r, p, t in zip(recs, P, T):
        if only_new:
            s = set(p)
            t = t - s
            if not t:
                continue
            r = [i for i in r if i not in s]
        rows.append({m: METRICS[m](r, t, K) for m in ("hit", "ndcg")} | {"has_query": bool(p)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nov", default="data/nov_u5.parquet")
    ap.add_argument("--chosen", default="results/experiments.json")
    ap.add_argument("--out", default="results/unseen")
    args = ap.parse_args()

    chosen = json.loads(Path(args.chosen).read_text())["chosen"]
    df = load_events(args.nov)
    fit_v, val, fit_t, test = three_way_split(df, VAL_START, TEST_START)

    def models(fit):
        cv = CoVisitation(**chosen["covisit"]).fit(fit)
        i2v = Item2Vec(side_info=True).fit(fit)
        hyb = CoVisitThenItem2Vec(cv, i2v, i2v_share=chosen["share"])
        hyb.popular = cv.popular
        return cv, i2v, hyb, _popular(fit, n=K + PAD)

    out: dict = {}
    # ---- 1. choose on validation
    log(f"######## STAGE 1 – validation {VAL_START} → {TEST_START}, users with no history before {VAL_START}")
    cv, _, hyb, trending = models(fit_v)
    users, P, T = unseen_queries(fit_v, val)
    log(f"  {len(users):,} unseen users with cart/purchase; {np.mean([bool(p) for p in P]):.1%} viewed something first")
    recs = systems(cv, hyb, trending, P)
    val_tab = {}
    for name, r in recs.items():
        a, n = score(r, P, T, False), score(r, P, T, True)
        val_tab[name] = {"all hit@10": a["hit"].mean(), "all ndcg@10": a["ndcg"].mean(),
                         "new hit@10": n["hit"].mean(), "new ndcg@10": n["ndcg"].mean()}
    log(pd.DataFrame(val_tab).T.round(4).to_string())
    pick = max((n for n in val_tab if not n.startswith("Thịnh")), key=lambda n: val_tab[n]["new ndcg@10"])
    log("CHOSEN (best new ndcg@10 on validation):", pick)
    out["chosen"] = pick

    # ---- 2. test once
    log(f"\n######## STAGE 2 – test {TEST_START} → end (single run)")
    cv, i2v, hyb, trending = models(fit_t)
    log("  training the session re-ranker on validation-week sessions (as the demo does) ...")
    ltr = (fit_ranker(df, chosen["covisit"], verbose=False), item_table(fit_t))
    users, P, T = unseen_queries(fit_t, test)
    share_q = float(np.mean([bool(p) for p in P]))
    rep = float(np.mean([bool(t & set(p)) for p, t in zip(P, T) if p]))
    log(f"  {len(users):,} unseen users with cart/purchase; {share_q:.1%} viewed something first; "
        f"median {np.median([len(p) for p in P if p]):.0f} products viewed before the first cart")
    log(f"  among those, {rep:.1%} cart at least one product they had just viewed")
    out |= {"n_users": len(users), "query_share": share_q, "cart_viewed_share": rep, "test": {}}
    recs = systems(cv, hyb, trending, P, ltr)
    ref = "Thịnh hành (router hiện tại)"
    for proto, only_new in (("all", False), ("new", True)):
        log(f"\n-- protocol '{proto}'")
        sc = {n: score(r, P, T, only_new) for n, r in recs.items()}
        blk = {}
        for n, s in sc.items():
            h, d = bootstrap_ci(s["hit"].to_numpy()), bootstrap_ci(s["ndcg"].to_numpy())
            blk[n] = {"n_users": len(s), "hit@10": list(h), "ndcg@10": list(d),
                      "hit@10_with_query": float(s.loc[s["has_query"], "hit"].mean())}
            log(f"  {n:36s} n={len(s):5d}  hit@10 {h[0]:.4f} [{h[1]:.4f}, {h[2]:.4f}]  ndcg@10 {d[0]:.4f}  "
                f"(viewed first: hit@10 {blk[n]['hit@10_with_query']:.4f})")
        for n in sc:
            if n == ref:
                continue
            dlt = paired_bootstrap(sc[n]["hit"].to_numpy(), sc[ref]["hit"].to_numpy())
            blk[f"{n} - trending:hit@10"] = list(dlt)
            log(f"  {n:36s} - trending hit@10: {dlt[0]:+.4f} [{dlt[1]:+.4f}, {dlt[2]:+.4f}] p={dlt[3]:.3f}")
        out["test"][proto] = blk

    Path(args.out + ".txt").write_text("\n".join(LOG) + "\n")
    Path(args.out + ".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    log("\nsaved", args.out + ".txt", args.out + ".json")


if __name__ == "__main__":
    main()

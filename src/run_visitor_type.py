"""Session (guest) recommenders scored separately for first visits and returning visitors.

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python src/run_visitor_type.py

Same test queries as src/ltr_session.py (20,000 test-week sessions sampled with seed 0, every prefix ->
next product), same models and settings (results/experiments.json, ranker trained on the validation
week). Each session is tagged with src/visitor_type.py using Oct+Nov history: 'first_visit' = the
user_id was never seen before = our proxy for a guest. The overall row must reproduce
results/ltr_session.txt. Writes results/visitor_type.{txt,json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evalkit import bootstrap_ci, load_events, paired_bootstrap, three_way_split  # noqa: E402
from item2vec import CoVisitation, CoVisitThenItem2Vec, Item2Vec, session_sequences  # noqa: E402
from ltr_session import build, fit_ranker, item_table, rerank  # noqa: E402
from visitor_type import FIRST, LABEL, RETURNING, session_visitor_type  # noqa: E402

VAL_START, TEST_START = "2019-11-17", "2019-11-24"
K = 10
LOG: list[str] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def queries(test: pd.DataFrame, n_sessions: int, seed: int = 0):
    """As experiments.session_queries, but also returns the session id of every query."""
    seqs = session_sequences(test)["items"]
    if len(seqs) > n_sessions:
        seqs = seqs.sample(n_sessions, random_state=seed)
    P, T, C, S = [], [], [], []
    for sid, (sess, items) in enumerate(seqs.items()):
        for t in range(1, len(items)):
            P.append(items[:t]); T.append(items[t]); C.append(sid); S.append(sess)
    return P, np.array(T), np.array(C), np.array(S)


def with_revisits(P, recs, n_rev):
    out = []
    for prefix, r in zip(P, recs):
        rev = [p for p in dict.fromkeys(reversed(prefix[:-1])) if p != prefix[-1]][:n_rev]
        out.append((rev + [p for p in r if p not in rev])[:K])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nov", default="data/nov_u5.parquet")
    ap.add_argument("--octnov", default="data/octnov_u5.parquet", help="history for 'first seen' (Oct+Nov)")
    ap.add_argument("--chosen", default="results/experiments.json")
    ap.add_argument("--test-sessions", type=int, default=20000)
    ap.add_argument("--out", default="results/visitor_type")
    args = ap.parse_args()

    chosen = json.loads(Path(args.chosen).read_text())["chosen"]
    df = load_events(args.nov)
    _, _, fit_test, test = three_way_split(df, VAL_START, TEST_START)
    hist = pd.read_parquet(args.octnov, columns=["user_id", "event_time"])

    # ---- the field itself, on the whole test week
    vt = session_visitor_type(test, hist)
    ev = test["user_session"].map(vt)
    users_first = test.loc[ev == FIRST, "user_id"].nunique() / test["user_id"].nunique()
    conv = test.assign(vt=ev, pos=test["event_type"].isin(["cart", "purchase"])).groupby(["vt", "user_session"])["pos"].max()
    log(f"######## visitor_type on the test week {TEST_START} → end (history = Oct + Nov)")
    log(f"  sessions: {vt.eq(FIRST).mean():.1%} first visits ({vt.eq(FIRST).sum():,} / {len(vt):,}); "
        f"events: {ev.eq(FIRST).mean():.1%}; users with a first visit this week: {users_first:.1%}")
    log(f"  sessions with a cart/purchase: first visit {conv[FIRST].mean():.1%}, returning {conv[RETURNING].mean():.1%}")
    out = {"share_sessions_first": float(vt.eq(FIRST).mean()), "share_events_first": float(ev.eq(FIRST).mean()),
           "share_users_first": float(users_first),
           "conversion": {FIRST: float(conv[FIRST].mean()), RETURNING: float(conv[RETURNING].mean())}}

    # ---- models exactly as in ltr_session.py
    cv_kw, share = chosen["covisit"], chosen["share"]
    log("\n  fitting co-visitation + Item2Vec on history, re-ranker on the validation week ...")
    ranker = fit_ranker(df, cv_kw, verbose=False)
    cv, i2v = CoVisitation(**cv_kw).fit(fit_test), Item2Vec(side_info=True).fit(fit_test)
    hyb = CoVisitThenItem2Vec(cv, i2v, i2v_share=share)
    hyb.popular = cv.popular
    P, T, C, S = queries(test, args.test_sessions)
    f = build(cv, i2v, item_table(fit_test), P, T)
    hyb_recs = hyb.recommend_batch(P, K)
    systems = {"Co-visitation": cv.recommend_batch(P, K), "Co-vis → Item2Vec": hyb_recs,
               "+ 3 sp xem lại lên đầu": with_revisits(P, hyb_recs, 3), "LightGBM re-ranker": rerank(ranker, f, len(P))}
    qtype = pd.Series(S).map(vt).to_numpy()
    log(f"  {len(P):,} queries from {len(set(C)):,} sessions; {np.mean(qtype == FIRST):.1%} of queries are in first visits")

    hits = {n: np.array([float(t in r[:K]) for r, t in zip(recs, T)]) for n, recs in systems.items()}
    out["groups"] = {}
    for g, mask in (("all", np.ones(len(T), bool)), (FIRST, qtype == FIRST), (RETURNING, qtype == RETURNING)):
        name = "Tất cả" if g == "all" else LABEL[g]
        log(f"\n-- {name}: {mask.sum():,} queries, {len(set(C[mask])):,} sessions")
        blk = {"n_queries": int(mask.sum()), "n_sessions": int(len(set(C[mask])))}
        for n, h in hits.items():
            v = bootstrap_ci(h[mask], C[mask])
            blk[n] = list(v)
            log(f"  {n:26s} hit@10 {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]")
        d = paired_bootstrap(hits["LightGBM re-ranker"][mask], hits["Co-visitation"][mask], C[mask])
        blk["LightGBM - Co-visitation"] = list(d)
        log(f"  LightGBM - Co-visitation: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] p={d[3]:.3f}")
        out["groups"][g] = blk

    Path(args.out + ".txt").write_text("\n".join(LOG) + "\n")
    Path(args.out + ".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    log("\nsaved", args.out + ".txt", args.out + ".json")


if __name__ == "__main__":
    main()

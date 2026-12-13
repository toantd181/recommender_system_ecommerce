"""Does a larger candidate pool (higher recall ceiling) raise the LTR re-ranker's HitRate@10?

    .venv/bin/python src/ltr_candidates.py data/nov_u5.parquet
Same protocol as ltr_session.py; smaller query samples so that wider pools fit in memory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evalkit import bootstrap_ci, load_events, paired_bootstrap, three_way_split
from experiments import TEST_START, VAL_START, hit_rr, session_queries
from item2vec import CoVisitation, Item2Vec
from ltr_session import build, item_table, log, rerank, train_ranker

POOLS = {"30/30/10": dict(), "100/100/10": dict(n_cv=100, n_i2v=100)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--chosen", default="results/experiments.json")
    ap.add_argument("--train-sessions", type=int, default=6000)
    ap.add_argument("--test-sessions", type=int, default=8000)
    a = ap.parse_args()
    cv_kw = json.loads(Path(a.chosen).read_text())["chosen"]["covisit"]
    df = load_events(a.parquet)
    fit_val, val, fit_test, test = three_way_split(df, VAL_START, TEST_START)
    cv_v, i2v_v = CoVisitation(**cv_kw).fit(fit_val), Item2Vec(side_info=True).fit(fit_val)
    cv_t, i2v_t = CoVisitation(**cv_kw).fit(fit_test), Item2Vec(side_info=True).fit(fit_test)
    Pv, Tv, Cv = session_queries(val, a.train_sessions, seed=1)
    Pt, Tt, Ct = session_queries(test, a.test_sessions, seed=0)
    hits = {}
    for name, kw in POOLS.items():
        fv = build(cv_v, i2v_v, item_table(fit_val), Pv, Tv, **kw)
        m = train_ranker(fv, Cv)
        del fv
        ft = build(cv_t, i2v_t, item_table(fit_test), Pt, Tt, **kw)
        rec = ft.groupby("qid")["label"].max().reindex(range(len(Pt)), fill_value=0).mean()
        h, rr = hit_rr(rerank(m, ft, len(Pt)), Tt)
        hits[name] = h
        log(f"{name:12s} test recall {rec:.3f} | hit@10 {bootstrap_ci(h, Ct)} | mrr {bootstrap_ci(rr, Ct)}")
        del ft
    log("100/100/10 - 30/30/10:", paired_bootstrap(hits["100/100/10"], hits["30/30/10"], Ct))


if __name__ == "__main__":
    main()

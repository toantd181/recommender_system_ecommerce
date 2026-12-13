"""Ablation: add event-type and timeline features to the session LTR re-ranker.

Groups (on top of the 14 base features of ltr_session.py):
    ev   : last_w, max_w, n_cart (event strength inside the session prefix), cand_w
           (strongest event the user had on the candidate itself)
    time : dt_last, sess_age, hour (gaps / position in the session), pop_7d, cart_rate_7d,
           trend, item_age, days_unseen (item popularity/novelty measured at the end of the fit window)
Protocol identical to ltr_session.py (ranker trained on the validation week, test once).

    .venv/bin/python src/ltr_ev_time.py data/nov_u5.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evalkit import EVENT_WEIGHTS, bootstrap_ci, load_events, paired_bootstrap, three_way_split
from experiments import K, TEST_START, VAL_START, hit_rr, session_queries
from item2vec import CoVisitation, Item2Vec
from ltr_session import FEATURES, build, item_table, log, rerank, train_ranker

EV = ["last_w", "max_w", "n_cart", "cand_w"]
TIME = ["dt_last", "sess_age", "hour", "pop_7d", "cart_rate_7d", "trend", "item_age", "days_unseen"]


def rich_queries(df_eval, max_sessions, seed=0):
    """Same queries as experiments.session_queries, plus event weight and time of each step."""
    d = df_eval.sort_values(["user_session", "event_time"], kind="stable").copy()
    d["w"] = d["event_type"].map(EVENT_WEIGHTS).to_numpy()
    run = (d["product_id"] != d.groupby("user_session")["product_id"].shift()).cumsum()
    g = d.groupby(["user_session", run], sort=False)
    r = g.agg(p=("product_id", "first"), w=("w", "max"), t=("event_time", "first")).reset_index(level=1, drop=True)
    seq = r.groupby(level=0, sort=False).agg(items=("p", list), ws=("w", list), ts=("t", list))
    seq = seq[seq["items"].map(len) >= 2]
    if len(seq) > max_sessions:
        seq = seq.sample(max_sessions, random_state=seed)
    P, T, C, W, TS = [], [], [], [], []
    for sid, (items, ws, ts) in enumerate(zip(seq["items"], seq["ws"], seq["ts"])):
        for t in range(1, len(items)):
            P.append(items[:t]); T.append(items[t]); C.append(sid); W.append(ws[:t]); TS.append(ts[:t])
    return P, np.array(T), np.array(C), W, TS


def item_time_table(fit: pd.DataFrame) -> pd.DataFrame:
    end = fit["event_time"].max()
    first = fit.groupby("product_id")["event_time"].min()
    last = fit.groupby("product_id")["event_time"].max()
    rec = fit[fit["event_time"] > end - pd.Timedelta(days=7)]
    n7 = rec.groupby("product_id").size().reindex(first.index).fillna(0)
    pos7 = rec["event_type"].isin(["cart", "purchase"]).groupby(rec["product_id"]).sum().reindex(first.index).fillna(0)
    n_all = fit.groupby("product_id").size()
    days = max((end - fit["event_time"].min()).days, 1)
    return pd.DataFrame({
        "pop_7d": np.log1p(n7),
        "cart_rate_7d": (pos7 + 1) / (n7 + 20),
        "trend": (n7 + 1) / (n_all / days * 7 + 1),
        "item_age": (end - first).dt.total_seconds() / 86400,
        "days_unseen": (end - last).dt.total_seconds() / 86400,
    })


def add_extra(f, P, W, TS, tt):
    q = f["qid"].to_numpy()
    f["last_w"] = np.array([w[-1] for w in W])[q]
    f["max_w"] = np.array([max(w) for w in W])[q]
    f["n_cart"] = np.array([sum(x >= 3 for x in w) for w in W])[q]
    best = [dict() for _ in P]
    for i, (p, w) in enumerate(zip(P, W)):
        for a, b in zip(p, w):
            best[i][a] = max(best[i].get(a, 0), b)
    f["cand_w"] = [best[i].get(c, 0) for i, c in zip(q, f["cand"].to_numpy())]
    dt = np.array([(ts[-1] - ts[-2]).total_seconds() if len(ts) > 1 else 0.0 for ts in TS])
    age = np.array([(ts[-1] - ts[0]).total_seconds() for ts in TS])
    f["dt_last"] = np.log1p(dt)[q]
    f["sess_age"] = np.log1p(age)[q]
    f["hour"] = np.array([ts[-1].hour for ts in TS])[q]
    it = tt.reindex(f["cand"].to_numpy())
    for c in ["pop_7d", "cart_rate_7d", "trend", "item_age", "days_unseen"]:
        f[c] = it[c].to_numpy()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--chosen", default="results/experiments.json")
    ap.add_argument("--train-sessions", type=int, default=15000)
    ap.add_argument("--test-sessions", type=int, default=20000)
    ap.add_argument("--out", default="results/ltr_ev_time.json")
    a = ap.parse_args()
    cv_kw = json.loads(Path(a.chosen).read_text())["chosen"]["covisit"]
    df = load_events(a.parquet)
    fit_val, val, fit_test, test = three_way_split(df, VAL_START, TEST_START)

    def make(fit, ev, n, seed):
        cv, i2v = CoVisitation(**cv_kw).fit(fit), Item2Vec(side_info=True).fit(fit)
        P, T, C, W, TS = rich_queries(ev, n, seed)
        P0, T0, _ = session_queries(ev, n, seed)
        assert P == P0 and (T == T0).all(), "query mismatch"
        f = build(cv, i2v, item_table(fit), P, T)
        return add_extra(f, P, W, TS, item_time_table(fit)), P, T, C

    fv, Pv, Tv, Cv = make(fit_val, val, a.train_sessions, 1)
    ft, Pt, Tt, Ct = make(fit_test, test, a.test_sessions, 0)
    sets = {"base": FEATURES, "+event": FEATURES + EV, "+time": FEATURES + TIME, "+event+time": FEATURES + EV + TIME}
    hits, res = {}, {}
    for name, feats in sets.items():
        m = train_ranker(fv, Cv, features=feats)
        recs = rerank(m, ft, len(Pt), feats)
        h, rr = hit_rr(recs, Tt)
        hits[name] = h
        res[name] = {"hit": bootstrap_ci(h, Ct), "mrr": bootstrap_ci(rr, Ct)}
        imp = pd.Series(m.booster_.feature_importance("gain"), index=feats)
        log(f"{name:12s} hit@10 {res[name]['hit']}  mrr {res[name]['mrr']}")
        if name == "+event+time":
            log((imp / imp.sum()).sort_values(ascending=False).round(3).head(12).to_string())
    for name in list(sets)[1:]:
        log(f"{name} - base:", paired_bootstrap(hits[name], hits["base"], Ct))
    Path(a.out).write_text(json.dumps(res, default=float, indent=1))


if __name__ == "__main__":
    main()

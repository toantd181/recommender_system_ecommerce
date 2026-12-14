"""Session re-ranker: all signals together, session-intent features, more training queries.

Feature groups on top of the 14 base features (ltr_session.FEATURES):
    ALS     : ltr_als.ALS_F, and ALS candidates (top-10 of the user + top-10 neighbours of the last item)
    EV, TIME: ltr_ev_time.EV / TIME (event type and timeline)
    INTENT  : how the candidate fits the whole session, not only the last item:
              cat_share / brand_share (share of session items in the candidate's category / brand),
              cat_last2 (same category as the item before the last), price_vs_sess (price / session median)
Candidates are built in chunks and stored as float32 so that ~45k training sessions fit in memory.
The test queries are the 89,460 queries of experiments.py / ltr_session.py.

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python src/ltr_plus.py data/nov_u5.parquet
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from als import ALSRecommender
from evalkit import EVENT_WEIGHTS, bootstrap_ci, load_events, paired_bootstrap, three_way_split
from experiments import TEST_START, VAL_START, hit_rr, session_queries
from item2vec import CoVisitation, Item2Vec
from ltr_als import ALS_F, ALSSignals
from ltr_ev_time import EV, TIME, add_extra, item_time_table
from ltr_session import FEATURES, build, item_table, log, rerank, train_ranker

INTENT = ["cat_share", "brand_share", "cat_last2", "price_vs_sess"]


def full_queries(df_eval, max_sessions, seed=0):
    """session_queries + per-step event weight and time, and the user of each query."""
    d = df_eval.sort_values(["user_session", "event_time"], kind="stable").copy()
    d["w"] = d["event_type"].map(EVENT_WEIGHTS).to_numpy()
    run = (d["product_id"] != d.groupby("user_session")["product_id"].shift()).cumsum()
    r = d.groupby(["user_session", run], sort=False).agg(
        p=("product_id", "first"), w=("w", "max"), t=("event_time", "first"), u=("user_id", "first")
    ).reset_index(level=1, drop=True)
    seq = r.groupby(level=0, sort=False).agg(items=("p", list), ws=("w", list), ts=("t", list), u=("u", "first"))
    seq = seq[seq["items"].map(len) >= 2]
    seq = seq.sample(min(max_sessions, len(seq)), random_state=seed)  # always shuffled: sid order is random
    P, T, C, W, TS, U = [], [], [], [], [], []
    for sid, (items, ws, ts, u) in enumerate(zip(seq["items"], seq["ws"], seq["ts"], seq["u"])):
        for t in range(1, len(items)):
            P.append(items[:t]); T.append(items[t]); C.append(sid); W.append(ws[:t]); TS.append(ts[:t]); U.append(u)
    return P, np.array(T), np.array(C), W, TS, np.array(U)


def add_intent(f, P, items):
    q = f["qid"].to_numpy()
    lens = np.array([len(p) for p in P])
    flat = np.concatenate([np.asarray(p) for p in P])
    pq = np.repeat(np.arange(len(P)), lens)
    meta = items.reindex(flat)
    pc = pd.DataFrame({"qid": pq, "cat": meta["cat"].to_numpy(),
                       "brand": meta["brand"].astype(object).fillna("unknown").to_numpy(),
                       "price": meta["price"].to_numpy()})
    it = items.reindex(f["cand"].to_numpy())
    key_c = pd.MultiIndex.from_arrays([q, it["cat"].to_numpy()])
    f["cat_share"] = (pc.groupby(["qid", "cat"]).size().reindex(key_c).fillna(0).to_numpy() / lens[q]).astype(np.float32)
    pb = pc[pc["brand"] != "unknown"]
    key_b = pd.MultiIndex.from_arrays([q, it["brand"].astype(object).fillna("unknown").to_numpy()])
    f["brand_share"] = (pb.groupby(["qid", "brand"]).size().reindex(key_b).fillna(0).to_numpy() / lens[q]).astype(np.float32)
    second = items["cat"].reindex([p[-2] if len(p) > 1 else -1 for p in P]).to_numpy()
    f["cat_last2"] = (it["cat"].to_numpy() == second[q]).astype(np.int8)
    med = pc.groupby("qid")["price"].median().reindex(range(len(P))).to_numpy()
    f["price_vs_sess"] = (it["price"].to_numpy() / np.maximum(med[q], 0.01)).astype(np.float32)
    return f


def stage(df_fit, df_eval, cv_kw, als_kw, n_sessions, seed, chunk=25_000, pos_only=False):
    """pos_only: keep only queries whose target is a candidate (the only ones a ranker learns from)."""
    t0 = time.time()
    cv, i2v = CoVisitation(**cv_kw).fit(df_fit), Item2Vec(side_info=True).fit(df_fit)
    als = ALSRecommender(**als_kw)
    als.fit(df_fit)
    sig = ALSSignals(als, df_fit)
    items, tt = item_table(df_fit), item_time_table(df_fit)
    P, T, C, W, TS, U = full_queries(df_eval, n_sessions, seed)
    log(f"{len(P):,} queries from {C.max() + 1:,} sessions; models fit in {time.time() - t0:.0f}s")
    extra = sig.extra(P, U)
    parts, n_pos = [], 0
    for s in range(0, len(P), chunk):
        e = min(s + chunk, len(P))
        f = build(cv, i2v, items, P[s:e], T[s:e], extra=extra[s:e])
        f = sig.features(f, P[s:e], U[s:e])
        f = add_extra(f, P[s:e], W[s:e], TS[s:e], tt)
        f = add_intent(f, P[s:e], items)
        f["qid"] += s
        has_pos = f.groupby("qid")["label"].transform("max") > 0
        n_pos += f.loc[has_pos, "qid"].nunique()
        if pos_only:
            f = f[has_pos]
        for c in f.columns:
            if f[c].dtype == np.float64:
                f[c] = f[c].astype(np.float32)
        parts.append(f)
    f = pd.concat(parts, ignore_index=True)
    rec = n_pos / len(P)
    log(f"{len(f):,} rows, candidate recall {rec:.3f}, {f.memory_usage().sum() / 2**30:.1f} GiB ({time.time() - t0:.0f}s)")
    return f, P, T, C, U, sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--chosen", default="results/experiments.json")
    ap.add_argument("--router", default="results/router.json")
    ap.add_argument("--train-sessions", type=int, default=45000)
    ap.add_argument("--test-sessions", type=int, default=20000)
    ap.add_argument("--out", default="results/ltr_plus.json")
    ap.add_argument("--cache-dir", default="data/ltr_plus_cache")
    ap.add_argument("--pos-only", action="store_true", help="cache only training queries with a positive candidate")
    ap.add_argument("--configs", default="", help="semicolon-separated config names to run (default: all); base always runs")
    a = ap.parse_args()
    cv_kw = json.loads(Path(a.chosen).read_text())["chosen"]["covisit"]
    als_kw = json.loads(Path(a.router).read_text())["als"]
    df = load_events(a.parquet)
    fit_val, val, fit_test, test = three_way_split(df, VAL_START, TEST_START)

    cache = Path(a.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    def cached(name, fit, ev, n, seed, pos_only=False):
        """Candidate table of one week; kept on disk so an interrupted run restarts from here."""
        tag = f"{name}{'_pos' if pos_only else ''}_{n}"
        fp, meta = cache / f"{tag}.parquet", cache / f"{tag}.npz"
        if fp.exists() and meta.exists():
            log(f"-- {name}: cached {fp}")
            return pd.read_parquet(fp), dict(np.load(meta))
        log(f"-- {name}")
        f, P, T, C, U, sig = stage(fit, ev, cv_kw, als_kw, n, seed, pos_only=pos_only)
        if name == "test":
            P0, T0, _ = session_queries(ev, n, seed)
            assert P == P0 and (T == T0).all(), "test queries differ from experiments.session_queries"
        m = dict(T=T, C=C, n=np.array(len(P)), known=sig.urows(U) >= 0)
        f.to_parquet(fp)
        np.savez(meta, **m)
        return f, m

    fv, mv = cached("val", fit_val, val, a.train_sessions, 1, a.pos_only)
    Cv = mv["C"]
    ft, mt = cached("test", fit_test, test, a.test_sessions, 0)
    Tt, Ct, known, n_test = mt["T"], mt["C"], mt["known"], int(mt["n"])
    del df, fit_val, val, fit_test, test

    ALL = FEATURES + ALS_F + EV + TIME + INTENT
    big = dict(num_leaves=127, min_child_samples=100, n_estimators=2000, learning_rate=0.03, patience=60)
    n_all = int(Cv.max()) + 1
    configs = {  # name: (training sessions, ALS candidates, features, ranker params)
        "base, 15k": (15000, False, FEATURES, None),
        "all signals, 15k": (15000, True, ALL, None),
        "all but intent, 15k": (15000, True, FEATURES + ALS_F + EV + TIME, None),
        "all signals, 45k": (45000, True, ALL, None),
        "all signals, 45k, bigger trees": (45000, True, ALL, big),
        f"all signals, {n_all // 1000}k": (n_all, True, ALL, None),
        f"all signals, {n_all // 1000}k, 1500 trees": (n_all, True, ALL, dict(n_estimators=1500, patience=50)),
    }
    if a.configs:
        keep = {"base, 15k"} | {c.strip() for c in a.configs.split(";")}
        configs = {k: v for k, v in configs.items() if k in keep}
    hits, res = {}, {}
    for name, (n_tr, use_x, feats, params) in configs.items():
        t0 = time.time()
        m_rows = Cv[fv["qid"].to_numpy()] < n_tr
        if not use_x:
            m_rows &= fv["extra_only"].to_numpy() == 0
        m = train_ranker(fv, Cv, features=feats, params=params, rows=m_rows)
        te = ft if use_x else ft.loc[ft["extra_only"] == 0, feats + ["qid", "cand"]]
        h, rr = hit_rr(rerank(m, te, n_test, feats), Tt)
        hits[name] = h
        ci = bootstrap_ci(h, Ct)
        res[name] = {"hit@10": ci, "mrr@10": bootstrap_ci(rr, Ct), "best_iteration": m.best_iteration_,
                     "hit@10 known users": float(h[known].mean()), "hit@10 unknown users": float(h[~known].mean())}
        log(f"{name:32s} hit@10 {ci[0]:.4f} [{ci[1]:.4f}, {ci[2]:.4f}]  mrr@10 {res[name]['mrr@10'][0]:.4f}"
            f"  | known {h[known].mean():.4f}, unknown {h[~known].mean():.4f}  ({time.time() - t0:.0f}s)")
        if feats is ALL and params is None and n_tr == max(v[0] for v in configs.values()):
            imp = pd.Series(m.booster_.feature_importance("gain"), index=feats)
            log("feature importance (gain share):\n" + (imp / imp.sum()).sort_values(ascending=False).round(3).head(15).to_string())
        Path(a.out).write_text(json.dumps(res, default=float, indent=1))
        del m, te
        gc.collect()
    for name in list(configs)[1:]:
        d = paired_bootstrap(hits[name], hits["base, 15k"], Ct)
        res[name]["vs base"] = d
        log(f"{name} - base: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}], p={d[3]:.3f}")
    names = [n for n in configs if n.startswith("all signals") and "15k" not in n]
    for x, y in zip(names[1:], names[:-1]):
        d = paired_bootstrap(hits[x], hits[y], Ct)
        log(f"{x} - {y}: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}], p={d[3]:.3f}")
    if "all but intent, 15k" in hits:
        d = paired_bootstrap(hits["all signals, 15k"], hits["all but intent, 15k"], Ct)
        log(f"intent features (all - all but intent, 15k): {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}], p={d[3]:.3f}")
    Path(a.out).write_text(json.dumps(res, default=float, indent=1))


if __name__ == "__main__":
    main()

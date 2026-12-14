"""Session re-ranker: do type-aware co-visitation and an event-aware Item2Vec add anything on top of the
35 features of ltr_plus.py (hit@10 0.356, results/ltr_plus_all.txt)?

New features of a (session prefix, candidate) pair, all computed from the training weeks only:
    tc_c2b   click->cart/purchase co-visitation of the same user within 24 h (typed_covis.TypedCoVisit),
             summed over the last 5 session products with decay 0.7 per step
    tc_b2b   cart/purchase->cart/purchase co-visitation within 14 days, queried only with the session
             products the user carted or bought
    i2v_ev   cosine to the last 5 session products in an Item2Vec trained on sessions where every carted /
             bought product is followed by an event token (e:cart, e:purchase), so items that get carted
             together share context
The candidate tables are the cached ones of ltr_plus.py (data/ltr_plus_cache, val_pos_100000 and test_20000);
the session prefixes are rebuilt with the same sampling seeds and checked against the cache sizes.

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python src/ltr_typed.py data/nov_u5.parquet
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evalkit import bootstrap_ci, load_events, paired_bootstrap, three_way_split
from experiments import TEST_START, VAL_START, hit_rr
from item2vec import weighted_session_runs
from ltr_als import ALS_F
from ltr_ev_time import EV, TIME
from ltr_plus import INTENT, full_queries
from ltr_session import FEATURES, log, rerank, train_ranker
from typed_covis import TypedCoVisit

TYPED = ["tc_c2b", "tc_b2b", "i2v_ev"]
LAST, DECAY = 5, 0.7


def table_frame(tab):
    keys, start, nb, wt = tab
    return pd.DataFrame({"a": np.repeat(keys, np.diff(start)), "b": nb, "w": wt})


def query_items(P, W, buy_only=False):
    """(qid, item, weight) for the last LAST products of every prefix, decay DECAY per step back."""
    q, it, w = [], [], []
    for qid, (p, ws) in enumerate(zip(P, W)):
        tail, tw = p[-LAST:], ws[-LAST:]
        n = len(tail)
        for j, (x, ew) in enumerate(zip(tail, tw)):
            if buy_only and ew < 3:
                continue
            q.append(qid); it.append(x); w.append(DECAY ** (n - 1 - j))
    return pd.DataFrame({"qid": np.array(q, dtype=np.int64), "a": np.array(it), "qw": np.array(w, dtype=np.float32)})


def covis_feature(f, qi, tab, chunk=40_000):
    """sum_q qw * w(q -> cand) for every row of f, chunked over qid ranges to bound the merge size."""
    out = np.zeros(len(f), dtype=np.float32)
    qid = f["qid"].to_numpy()
    nq = int(qid.max()) + 1
    t = table_frame(tab)
    for s in range(0, nq, chunk):
        e = s + chunk
        part = qi[(qi["qid"] >= s) & (qi["qid"] < e)].merge(t, on="a")
        if part.empty:
            continue
        part["v"] = part["qw"] * part["w"]
        sc = part.groupby(["qid", "b"])["v"].sum()
        rows = np.flatnonzero((qid >= s) & (qid < e))
        key = pd.MultiIndex.from_arrays([qid[rows], f["cand"].to_numpy()[rows]])
        out[rows] = sc.reindex(key).fillna(0).to_numpy(dtype=np.float32)
    return out


class EventItem2Vec:
    """Word2Vec over session runs with an event token after each carted / bought product."""

    def fit(self, train):
        runs = weighted_session_runs(train)
        corpus = []
        for items, ws in zip(runs["items"], runs["w"]):
            if len(items) < 2:
                continue
            toks = []
            for p, w in zip(items, ws):
                toks.append(str(p))
                if w >= 5:
                    toks.append("e:purchase")
                elif w >= 3:
                    toks.append("e:cart")
            corpus.append(toks)
        from gensim.models import Word2Vec
        m = Word2Vec(corpus, vector_size=64, window=8, min_count=3, epochs=10, negative=10, sg=1, workers=8, seed=42)
        keys = [k for k in m.wv.index_to_key if not k.startswith("e:")]
        self.row = {int(k): i for i, k in enumerate(keys)}
        v = np.stack([m.wv[k] for k in keys])
        self.vecs = (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)
        return self

    def feature(self, f, P):
        q = np.zeros((len(P), self.vecs.shape[1]), dtype=np.float32)
        for i, p in enumerate(P):
            known = [self.row[x] for x in p[-LAST:] if x in self.row]
            if known:
                w = DECAY ** np.arange(len(known))[::-1]
                v = (w[:, None] * self.vecs[known]).sum(0)
                q[i] = v / max(np.linalg.norm(v), 1e-9)
        cr = np.array([self.row.get(c, -1) for c in f["cand"].to_numpy().tolist()])
        out = np.zeros(len(f), dtype=np.float32)
        ok = cr >= 0
        qid = f["qid"].to_numpy()
        out[ok] = np.einsum("ij,ij->i", self.vecs[cr[ok]], q[qid[ok]])
        return out


def add_typed(f, fit_df, ev_df, n, seed, n_cache):
    t0 = time.time()
    P, T, C, W, TS, U = full_queries(ev_df, n, seed)
    assert len(P) == n_cache, f"prefixes {len(P)} != cache {n_cache}"
    tc = TypedCoVisit(exclude_seen=False).fit(fit_df)
    f["tc_c2b"] = covis_feature(f, query_items(P, W), tc.c2b)
    f["tc_b2b"] = covis_feature(f, query_items(P, W, buy_only=True), tc.b2b)
    del tc
    gc.collect()
    f["i2v_ev"] = EventItem2Vec().fit(fit_df).feature(f, P)
    log(f"typed features for {len(P):,} queries in {time.time() - t0:.0f}s; non-zero share: " +
        ", ".join(f"{c} {(f[c] != 0).mean():.3f}" for c in TYPED))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--cache-dir", default="data/ltr_plus_cache")
    ap.add_argument("--out", default="results/ltr_typed")
    a = ap.parse_args()
    cache = Path(a.cache_dir)
    df = load_events(a.parquet)
    fit_val, val, fit_test, test = three_way_split(df, VAL_START, TEST_START)
    fv, mv = pd.read_parquet(cache / "val_pos_100000.parquet"), dict(np.load(cache / "val_pos_100000.npz"))
    ft, mt = pd.read_parquet(cache / "test_20000.parquet"), dict(np.load(cache / "test_20000.npz"))
    log(f"cached tables: val {len(fv):,} rows, test {len(ft):,} rows")
    fv = add_typed(fv, fit_val, val, 100000, 1, int(len(mv["T"])))
    ft = add_typed(ft, fit_test, test, 20000, 0, int(mt["n"]))
    del df, fit_val, val, fit_test, test
    gc.collect()

    Cv, Tt, Ct, n_test = mv["C"], mt["T"], mt["C"], int(mt["n"])
    ALL = FEATURES + ALS_F + EV + TIME + INTENT
    configs = {"all signals (35)": ALL, "all signals + typed (38)": ALL + TYPED,
               "all signals + typed co-vis only (37)": ALL + TYPED[:2]}
    hits, res = {}, {}
    for name, feats in configs.items():
        t0 = time.time()
        m = train_ranker(fv, Cv, features=feats, rows=np.ones(len(fv), dtype=bool))
        h, rr = hit_rr(rerank(m, ft, n_test, feats), Tt)
        hits[name] = h
        ci = bootstrap_ci(h, Ct)
        res[name] = {"hit@10": ci, "mrr@10": bootstrap_ci(rr, Ct), "best_iteration": m.best_iteration_}
        log(f"{name:38s} hit@10 {ci[0]:.4f} [{ci[1]:.4f}, {ci[2]:.4f}]  mrr@10 {res[name]['mrr@10'][0]:.4f}  ({time.time() - t0:.0f}s)")
        if feats is not ALL and len(feats) == len(ALL) + 3:
            imp = pd.Series(m.booster_.feature_importance("gain"), index=feats)
            imp = (imp / imp.sum()).sort_values(ascending=False)
            log("gain share of the new features: " + ", ".join(f"{c} {imp[c]:.3f} (rank {list(imp.index).index(c) + 1})" for c in TYPED))
        del m
        gc.collect()
    base = "all signals (35)"
    for name in list(configs)[1:]:
        d = paired_bootstrap(hits[name], hits[base], Ct)
        res[name]["vs all signals"] = d
        log(f"{name} - {base}: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}], p={d[3]:.3f}")
    Path(a.out + ".json").write_text(json.dumps(res, default=float, indent=1))


if __name__ == "__main__":
    main()

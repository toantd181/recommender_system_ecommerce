"""ALS as a feature and as a candidate source for the session (guest) re-ranker.

The session models (co-visitation, Item2Vec) only look inside sessions. ALS adds the user's
long-term taste (for returning users, ~84% of sessions) and item-item similarity learned from
whole user histories.

    features : als_u (user . item score), als_u_rank (rank of that score inside the query),
               als_i (cosine of the ALS item vectors of the last item and the candidate),
               user_known, log_hist (events of the user before the evaluation week)
    candidates: top-n ALS items of the user + top-n ALS neighbours of the last item

Candidates are built once with the ALS extras; "base" and "+ALS features" are scored on the rows
that the base sources produce (extra_only == 0), so every configuration sees the same queries.
Protocol as in ltr_session.py: models fit before VAL_START, ranker trained on validation-week
queries; models refit before TEST_START, ranker applied once to the test week.

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python src/ltr_als.py data/nov_u5.parquet
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from als import ALSRecommender
from evalkit import bootstrap_ci, load_events, paired_bootstrap, three_way_split
from experiments import TEST_START, VAL_START, hit_rr, session_queries
from item2vec import CoVisitation, Item2Vec, session_sequences
from ltr_session import FEATURES, build, item_table, log, rerank, train_ranker

ALS_F = ["als_u", "als_u_rank", "als_i", "user_known", "log_hist"]


def queries_with_users(df_eval: pd.DataFrame, max_sessions: int, seed: int = 0):
    """experiments.session_queries plus the user of each query."""
    seq = session_sequences(df_eval)["items"]
    if len(seq) > max_sessions:
        seq = seq.sample(max_sessions, random_state=seed)
    user = df_eval.drop_duplicates("user_session").set_index("user_session")["user_id"]
    users = user.reindex(seq.index).to_numpy()
    P, T, C, U = [], [], [], []
    for sid, (items, u) in enumerate(zip(seq, users)):
        for t in range(1, len(items)):
            P.append(items[:t]); T.append(items[t]); C.append(sid); U.append(u)
    return P, np.array(T), np.array(C), np.array(U)


class ALSSignals:
    def __init__(self, als: ALSRecommender, fit: pd.DataFrame):
        self.Uf = np.asarray(als.model.user_factors, dtype=np.float32)
        self.V = np.asarray(als.model.item_factors, dtype=np.float32)
        self.Vn = self.V / np.maximum(np.linalg.norm(self.V, axis=1, keepdims=True), 1e-9)
        self.item_row = pd.Series(np.arange(len(als.items)), index=als.items)
        self.user_row = pd.Series(als.user_index)
        self.items = als.items
        self.hist = fit.groupby("user_id").size()

    def urows(self, users) -> np.ndarray:
        return self.user_row.reindex(users).fillna(-1).astype(int).to_numpy()

    def irows(self, items) -> np.ndarray:
        return self.item_row.reindex(items).fillna(-1).astype(int).to_numpy()

    def _top(self, M, n, exclude_self=None):
        out = []
        for s in range(0, len(M), 2048):
            sc = M[s:s + 2048] @ self.V.T if exclude_self is None else M[s:s + 2048] @ self.Vn.T
            if exclude_self is not None:
                sc[np.arange(len(sc)), exclude_self[s:s + 2048]] = -np.inf
            top = np.argpartition(-sc, n, axis=1)[:, :n]
            order = np.take_along_axis(sc, top, 1).argsort(1)[:, ::-1]
            out += [self.items[t[o]].tolist() for t, o in zip(top, order)]
        return out

    def extra(self, P, U, n_user=10, n_item=10) -> list[list[int]]:
        uniq_u = pd.unique(U)
        ur = self.urows(uniq_u)
        known = ur >= 0
        user_top = dict(zip(uniq_u[known], self._top(self.Uf[ur[known]], n_user))) if n_user else {}
        last = np.array([p[-1] for p in P])
        uniq_i = pd.unique(last)
        ir = self.irows(uniq_i)
        ok = ir >= 0
        item_nb = dict(zip(uniq_i[ok], self._top(self.Vn[ir[ok]], n_item, exclude_self=ir[ok]))) if n_item else {}
        return [user_top.get(u, []) + item_nb.get(l, []) for u, l in zip(U, last)]

    def features(self, f: pd.DataFrame, P, U) -> pd.DataFrame:
        q = f["qid"].to_numpy()
        ur = self.urows(U)[q]
        lr = self.irows([p[-1] for p in P])[q]
        cr = self.irows(f["cand"].to_numpy())
        als_u = np.full(len(f), np.nan, dtype=np.float32)
        als_i = np.full(len(f), np.nan, dtype=np.float32)
        for s in range(0, len(f), 1_000_000):
            sl = slice(s, s + 1_000_000)
            a, b, c = ur[sl], cr[sl], lr[sl]
            m = (a >= 0) & (b >= 0)
            als_u[sl][m] = np.einsum("ij,ij->i", self.Uf[a[m]], self.V[b[m]])
            m = (c >= 0) & (b >= 0)
            als_i[sl][m] = np.einsum("ij,ij->i", self.Vn[c[m]], self.Vn[b[m]])
        f["als_u"] = als_u
        f["als_u_rank"] = f.groupby("qid")["als_u"].rank(ascending=False, method="first").fillna(999)
        f["als_i"] = als_i
        f["user_known"] = (ur >= 0).astype(np.int8)
        f["log_hist"] = np.log1p(self.hist.reindex(U).fillna(0).to_numpy())[q]
        return f


def stage(df_fit, df_eval, cv_kw, als_kw, n_sessions, seed, n_user, n_item):
    t0 = time.time()
    cv, i2v = CoVisitation(**cv_kw).fit(df_fit), Item2Vec(side_info=True).fit(df_fit)
    als = ALSRecommender(**als_kw)
    als.fit(df_fit)
    sig = ALSSignals(als, df_fit)
    P, T, C, U = queries_with_users(df_eval, n_sessions, seed)
    P0, T0, _ = session_queries(df_eval, n_sessions, seed)
    assert P == P0 and (T == T0).all(), "queries differ from experiments.session_queries"
    f = build(cv, i2v, item_table(df_fit), P, T, extra=sig.extra(P, U, n_user, n_item))
    f = sig.features(f, P, U)
    rec_all = f.groupby("qid")["label"].max().reindex(range(len(P)), fill_value=0).mean()
    rec_base = f[f["extra_only"] == 0].groupby("qid")["label"].max().reindex(range(len(P)), fill_value=0).mean()
    known = pd.Series(sig.urows(U) >= 0).groupby(C).first().mean()
    log(f"{len(P):,} queries, {len(f):,} rows ({(f['extra_only'] == 1).mean():.0%} from ALS only), "
        f"candidate recall {rec_base:.3f} -> {rec_all:.3f}, sessions of users known to ALS {known:.1%} "
        f"({time.time() - t0:.0f}s)")
    return f, P, T, C, U, sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--chosen", default="results/experiments.json")
    ap.add_argument("--router", default="results/router.json")
    ap.add_argument("--train-sessions", type=int, default=15000)
    ap.add_argument("--test-sessions", type=int, default=20000)
    ap.add_argument("--n-user", type=int, default=10)
    ap.add_argument("--n-item", type=int, default=10)
    ap.add_argument("--out", default="results/ltr_als.json")
    a = ap.parse_args()
    cv_kw = json.loads(Path(a.chosen).read_text())["chosen"]["covisit"]
    als_kw = json.loads(Path(a.router).read_text())["als"]
    log("co-visitation:", cv_kw, "| ALS:", als_kw)
    df = load_events(a.parquet)
    fit_val, val, fit_test, test = three_way_split(df, VAL_START, TEST_START)

    log("-- validation week (ranker training)")
    fv, _, _, Cv, _, _ = stage(fit_val, val, cv_kw, als_kw, a.train_sessions, 1, a.n_user, a.n_item)
    log("-- test week")
    ft, Pt, Tt, Ct, Ut, sig = stage(fit_test, test, cv_kw, als_kw, a.test_sessions, 0, a.n_user, a.n_item)
    known_q = sig.urows(Ut) >= 0

    configs = {
        "base (14)": (False, FEATURES),
        "+ ALS features": (False, FEATURES + ALS_F),
        "+ ALS features + candidates": (True, FEATURES + ALS_F),
    }
    hits, res = {}, {}
    for name, (use_extra, feats) in configs.items():
        tr = fv if use_extra else fv[fv["extra_only"] == 0]
        te = ft if use_extra else ft[ft["extra_only"] == 0]
        m = train_ranker(tr, Cv, features=feats)
        h, rr = hit_rr(rerank(m, te, len(Pt), feats), Tt)
        hits[name] = h
        res[name] = {"hit@10": bootstrap_ci(h, Ct), "mrr@10": bootstrap_ci(rr, Ct),
                     "hit@10 known users": float(h[known_q].mean()), "hit@10 unknown users": float(h[~known_q].mean())}
        log(f"{name:30s} hit@10 {res[name]['hit@10'][0]:.4f} [{res[name]['hit@10'][1]:.4f}, {res[name]['hit@10'][2]:.4f}]"
            f"  mrr@10 {res[name]['mrr@10'][0]:.4f}  | known users {h[known_q].mean():.4f}, unknown {h[~known_q].mean():.4f}")
        if name.endswith("candidates"):
            imp = pd.Series(m.booster_.feature_importance("gain"), index=feats)
            log("feature importance (gain share):\n" + (imp / imp.sum()).sort_values(ascending=False).round(3).head(10).to_string())
        del tr, te
    log(f"test queries from users known to ALS: {known_q.mean():.1%}")
    for name in list(configs)[1:]:
        d = paired_bootstrap(hits[name], hits["base (14)"], Ct)
        res[name]["vs base"] = d
        log(f"{name} - base: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}], p={d[3]:.3f}")
    Path(a.out).write_text(json.dumps(res, default=float, indent=1))


if __name__ == "__main__":
    main()

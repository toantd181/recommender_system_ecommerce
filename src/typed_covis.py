"""Type- and time-aware co-visitation for logged-in users (the OTTO Kaggle recipe, adapted to REES46).

The plain CoVisitation of item2vec.py counts any two products seen close together in a session. Here the
event type and the time gap decide what is counted, and the query is the user's recent history:

  click2buy  any event on A and a cart/purchase of B by the same user within `click_hours` (either order):
             "people who looked at A put B in the cart". Pairs are scaled up for recent events (1 -> 1 + boost).
  buy2buy    a cart/purchase of A and a cart/purchase of B by the same user within `buy_days`:
             "people who carted A also carted B", across sessions.

Query = the user's products of the last `query_days` days (at most `last_n`), each weighted by its strongest
event type (view 1 / cart 3 / purchase 5) and halved every `half_life_days`. A candidate's score is
sum_q w_q * (click2buy_q(b) + w_b2b * buy2buy_q(b)), each neighbour list normalised to sum 1, so a very
popular query product does not drown the others. Products the user already touched are left out: this
module is meant to find NEW products and is used as one more member of a RankFusion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evalkit import EVENT_WEIGHTS

BUY = ("cart", "purchase")


def _runs(train: pd.DataFrame):
    """Events sorted by (user, time), consecutive repeats of the same product by the same user collapsed
    (keeping the strongest type and the last time). Plain numpy arrays u, i, w, t: no pandas sort or
    groupby on the full table, so a whole month (55M events) fits in memory."""
    et = train["event_type"]
    w = np.where(et.eq("purchase").to_numpy(bool), EVENT_WEIGHTS["purchase"],
                 np.where(et.eq("cart").to_numpy(bool), EVENT_WEIGHTS["cart"], EVENT_WEIGHTS["view"])).astype(np.float32)
    t = train["event_time"].to_numpy().astype("datetime64[s]").astype(np.int64)
    u = train["user_id"].to_numpy()
    order = np.lexsort((t, u))  # by user, then time
    u, t, w = u[order], t[order], w[order]
    i = train["product_id"].to_numpy()[order]
    del order
    new = np.ones(len(u), dtype=bool)
    new[1:] = (u[1:] != u[:-1]) | (i[1:] != i[:-1])
    start = np.flatnonzero(new)
    return u[start], i[start], np.maximum.reduceat(w, start), np.maximum.reduceat(t, start)


def _pairs(u, i, t, max_gap, max_shift, keep_a, keep_b, weight, block: int = 4_000_000):
    """(a, b, w) for every two rows of the same user at most `max_shift` rows and `max_gap` seconds apart,
    in both orders, where keep_a(a-row) and keep_b(b-row) hold. Rows are processed in blocks."""
    out_a, out_b, out_w = [], [], []
    n = len(u)
    for s in range(1, max_shift + 1):
        found = False
        for lo in range(0, max(n - s, 0), block):
            x = np.arange(lo, min(lo + block, n - s))
            y = x + s
            ok = (u[x] == u[y]) & (t[y] - t[x] <= max_gap) & (i[x] != i[y])
            if not ok.any():
                continue
            found = True
            x, y = x[ok], y[ok]
            for a, b in ((x, y), (y, x)):
                m = keep_a[a] & keep_b[b]
                out_a.append(i[a[m]])
                out_b.append(i[b[m]])
                out_w.append(np.maximum(weight[a[m]], weight[b[m]]))
        if not found:
            break
    if not out_a:
        return pd.DataFrame({"a": [], "b": [], "w": []})
    return pd.DataFrame({"a": np.concatenate(out_a), "b": np.concatenate(out_b), "w": np.concatenate(out_w)})


def _top(pairs: pd.DataFrame, top_n: int):
    """Neighbour lists as sorted arrays: keys, start offsets, neighbours, weights normalised to sum 1."""
    if pairs.empty:
        return np.array([], dtype=np.int64), np.array([0]), np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    g = pairs.groupby(["a", "b"], sort=False)["w"].sum().reset_index()
    g = g.sort_values(["a", "w"], ascending=[True, False])
    g = g[g.groupby("a").cumcount() < top_n]
    g["w"] = g["w"] / g.groupby("a")["w"].transform("sum")
    keys, start = np.unique(g["a"].to_numpy(), return_index=True)
    return keys, np.append(start, len(g)), g["b"].to_numpy(), g["w"].to_numpy(dtype=np.float32)


class TypedCoVisit:
    def __init__(self, click_hours: float = 24, buy_days: float = 14, max_shift: int = 20, top_n: int = 40,
                 time_boost: float = 3.0, query_days: float = 14, last_n: int = 20, half_life_days: float = 3.0,
                 w_b2b: float = 1.0, exclude_seen: bool = True):
        self.click_hours, self.buy_days, self.max_shift, self.top_n = click_hours, buy_days, max_shift, top_n
        self.time_boost, self.query_days, self.last_n, self.half_life_days = time_boost, query_days, last_n, half_life_days
        self.w_b2b, self.exclude_seen = w_b2b, exclude_seen

    def fit(self, train: pd.DataFrame) -> "TypedCoVisit":
        u, i, w, t = _runs(train)
        buy = w >= EVENT_WEIGHTS["cart"]
        t_end = int(t.max()) + 1
        span = max(t_end - int(t.min()), 1)
        tw = (1.0 + self.time_boost * (t - t.min()) / span).astype(np.float32)
        c2b = _pairs(u, i, t, int(self.click_hours * 3600), self.max_shift, np.ones(len(u), bool), buy, tw)
        self.c2b = _top(c2b, self.top_n)
        del c2b
        bu, bi, bt, btw = u[buy], i[buy], t[buy], tw[buy]
        one = np.ones(len(bu), bool)
        b2b = _pairs(bu, bi, bt, int(self.buy_days * 86400), self.max_shift, one, one, btw)
        self.b2b = _top(b2b, self.top_n)
        del b2b, bu, bi, bt, btw, tw
        # query: last `last_n` products of the last `query_days` days, weight = type x recency
        m = t >= t_end - int(self.query_days * 86400)
        qu, qi, qt = u[m], i[m], t[m]
        qw = w[m] * np.power(0.5, (t_end - qt) / 86400.0 / self.half_life_days)
        o = np.lexsort((qi, qu))  # aggregate per (user, item): sum of weights, last time
        qu, qi, qt, qw = qu[o], qi[o], qt[o], qw[o]
        st = np.flatnonzero(np.r_[True, (qu[1:] != qu[:-1]) | (qi[1:] != qi[:-1])])
        qu, qi, qt, qw = qu[st], qi[st], np.maximum.reduceat(qt, st), np.add.reduceat(qw, st)
        o = np.lexsort((-qt, qu))  # per user, most recent first; keep last_n
        qu, qi, qw = qu[o], qi[o], qw[o]
        first = np.r_[True, qu[1:] != qu[:-1]]
        grp_start = np.maximum.accumulate(np.where(first, np.arange(len(qu)), 0))
        keep = (np.arange(len(qu)) - grp_start) < self.last_n
        self._qu, self._qi, self._qw = qu[keep], qi[keep], qw[keep]
        self._qusers, self._qstart = np.unique(self._qu, return_index=True)
        self._qstart = np.append(self._qstart, len(self._qu))
        if self.exclude_seen:  # every (user, item) of training, sorted
            o = np.lexsort((i, u))
            su, si = u[o], i[o]
            keep = np.r_[True, (su[1:] != su[:-1]) | (si[1:] != si[:-1])]
            self._su, self._si = su[keep], si[keep]
            self._susers, self._sstart = np.unique(self._su, return_index=True)
            self._sstart = np.append(self._sstart, len(self._su))
        return self

    @staticmethod
    def _nbrs(tab, item):
        keys, start, nb, wt = tab
        p = np.searchsorted(keys, item)
        if p < len(keys) and keys[p] == item:
            return nb[start[p]:start[p + 1]], wt[start[p]:start[p + 1]]
        return None, None

    def _seen(self, user) -> set:
        if not self.exclude_seen:
            return set()
        p = np.searchsorted(self._susers, user)
        if p < len(self._susers) and self._susers[p] == user:
            return set(self._si[self._sstart[p]:self._sstart[p + 1]].tolist())
        return set()

    def recommend(self, user_ids, k: int) -> dict[int, list[int]]:
        out = {}
        for user in user_ids:
            p = np.searchsorted(self._qusers, user)
            if not (p < len(self._qusers) and self._qusers[p] == user):
                out[user] = []
                continue
            score: dict[int, float] = {}
            for item, qw in zip(self._qi[self._qstart[p]:self._qstart[p + 1]].tolist(),
                                self._qw[self._qstart[p]:self._qstart[p + 1]].tolist()):
                for tab, f in ((self.c2b, 1.0), (self.b2b, self.w_b2b)):
                    if f == 0:
                        continue
                    nb, wt = self._nbrs(tab, item)
                    if nb is None:
                        continue
                    for b, c in zip(nb.tolist(), wt.tolist()):
                        score[b] = score.get(b, 0.0) + qw * f * c
            seen = self._seen(user)
            ranked = sorted(score, key=score.get, reverse=True)
            out[user] = [b for b in ranked if b not in seen][:k]
        return out

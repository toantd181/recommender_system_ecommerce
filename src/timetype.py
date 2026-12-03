"""Two modules that use event_type and event_time directly, for users who already have history.

RepeatModel   - 'will this user come back to an item they already touched?'
    Rank the user's own items by P(cart/purchase again within the next week | strongest earlier event on
    the item, how long ago the last event was). The probability table is learnt from the training history
    itself: pairs as of (T - 7 days) against what happened in the last 7 days, so nothing from the
    evaluation window is used. On the 5% sample the rate is 0.12% after a view only, 1.4% after a cart and
    2.6% after a purchase, and it falls from 5-9% (last event < 3 days ago) to < 0.7% (> 14 days ago).

RecentIntent  - 'what is this user shopping for right now?'
    Use the user's last few events (any session, last `days` days) as a query to the co-visitation
    neighbours. Each event is weighted by its type (view 1 / cart 3 / purchase 5, as everywhere) and
    decays with age in days, so a cart this morning counts far more than a view last week.
Both return a ranked list and are meant to be one more member of a RankFusion.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from evalkit import EVENT_WEIGHTS
from item2vec import CoVisitation

TYPE_CODE = {"view": 1, "cart": 2, "purchase": 3}
AGE_EDGES = [0, 1, 3, 7, 14, 31]  # days since the last event on the item


def _time_slice(df: pd.DataFrame, lo, hi) -> pd.DataFrame:
    """Rows with lo <= event_time < hi; by position when the table is time-sorted (no full-size mask)."""
    t = df["event_time"]
    if t.is_monotonic_increasing:
        a, b = np.searchsorted(t.to_numpy(), [np.datetime64(lo), np.datetime64(hi)])
        return df.iloc[a:b]
    return df[(t >= lo) & (t < hi)]


def _pairs(df: pd.DataFrame, t_end: pd.Timestamp, window_days: int, chunk: int = 5_000_000) -> pd.DataFrame:
    """One row per (user, item) touched in the `window_days` before t_end: strongest event type and age in days.
    Aggregated chunk by chunk so a full month fits in memory."""
    d = _time_slice(df, t_end - pd.Timedelta(days=window_days), t_end)
    parts = []
    for s in range(0, len(d), chunk):
        c = d.iloc[s:s + chunk]
        et = c["event_type"].astype(str).map(TYPE_CODE).to_numpy()
        parts.append(pd.DataFrame({"u": c["user_id"].to_numpy(), "i": c["product_id"].to_numpy(), "t": et,
                                   "last": c["event_time"].to_numpy()}).groupby(["u", "i"]).agg(t=("t", "max"), last=("last", "max")))
    g = pd.concat(parts).groupby(level=["u", "i"]).agg(t=("t", "max"), last=("last", "max")).reset_index()
    g["age"] = ((t_end - pd.to_datetime(g["last"])).dt.total_seconds() / 86400.0).astype("float32")
    g["bucket"] = np.digitize(g["age"], AGE_EDGES[1:-1]).astype("int8")  # 0..4
    g["t"] = g["t"].astype("int8")
    return g.drop(columns="last")


class RepeatModel:
    def __init__(self, horizon_days: int = 7, window_days: int = 31, per_user: int = 30, prior: float = 100.0):
        self.horizon_days, self.window_days, self.per_user, self.prior = horizon_days, window_days, per_user, prior
        self.table: dict[tuple[int, int], float] = {}

    def fit(self, train: pd.DataFrame) -> None:
        t_end = train["event_time"].max() + pd.Timedelta(seconds=1)
        t_split = t_end - pd.Timedelta(days=self.horizon_days)
        # probability table: pairs as of t_split, outcome in the following horizon (inside the training data)
        past = _pairs(train, t_split, self.window_days)
        recent = _time_slice(train, t_split, t_end)
        recent = recent[recent["event_type"].isin(["cart", "purchase"])]
        hit = pd.MultiIndex.from_frame(recent[["user_id", "product_id"]].drop_duplicates())
        past["y"] = pd.MultiIndex.from_frame(past[["u", "i"]]).isin(hit).astype(float)
        del hit, recent
        base = past["y"].mean()
        agg = past.groupby(["t", "bucket"])["y"].agg(["sum", "size"])
        self.table = {k: float((r["sum"] + self.prior * base) / (r["size"] + self.prior)) for k, r in agg.iterrows()}
        del past
        # serving: every (user, item) of the last window as of the end of training, kept as sorted arrays
        now = _pairs(train, t_end, self.window_days)
        now["score"] = pd.Series(list(zip(now["t"], now["bucket"]))).map(self.table).fillna(base).to_numpy()
        now = now.sort_values(["u", "score", "age"], ascending=[True, False, True])
        now = now[now.groupby("u").cumcount() < self.per_user]
        self._u = now["u"].to_numpy()
        self._i = now["i"].to_numpy()
        self._users, self._start = np.unique(self._u, return_index=True)

    def recommend(self, user_ids, k: int) -> dict[int, list[int]]:
        ids = np.asarray(list(user_ids))
        pos = np.searchsorted(self._users, ids)
        out = {}
        for u, p in zip(ids.tolist(), pos.tolist()):
            if p < len(self._users) and self._users[p] == u:
                s = self._start[p]
                e = self._start[p + 1] if p + 1 < len(self._start) else len(self._u)
                out[u] = self._i[s:min(e, s + k)].tolist()
            else:
                out[u] = []
        return out


class RecentIntent:
    def __init__(self, days: int = 14, last_n: int = 8, half_life_days: float = 3.0, covisit: CoVisitation | None = None):
        self.days, self.last_n, self.half_life_days = days, last_n, half_life_days
        self.cv = covisit if covisit is not None else CoVisitation(time_weighted=True)
        self._own_cv = covisit is None

    def fit(self, train: pd.DataFrame) -> None:
        if self._own_cv:
            self.cv.fit(train)
        t_end = train["event_time"].max() + pd.Timedelta(seconds=1)
        d = train[train["event_time"] >= t_end - pd.Timedelta(days=self.days)]
        d = d.sort_values("event_time", kind="stable").groupby("user_id").tail(self.last_n)
        age = (t_end - d["event_time"]).dt.total_seconds().to_numpy() / 86400.0
        w = d["event_type"].astype(str).map(EVENT_WEIGHTS).to_numpy(dtype=float) * np.power(0.5, age / self.half_life_days)
        q: dict[int, Counter] = {}
        for u, i, wt in zip(d["user_id"].to_numpy(), d["product_id"].to_numpy(), w):
            q.setdefault(int(u), Counter())[int(i)] += float(wt)
        self.query = q

    def recommend(self, user_ids, k: int) -> dict[int, list[int]]:
        out = {}
        for u in user_ids:
            score: Counter = Counter()
            for item, wt in self.query.get(u, {}).items():
                for b, c in self.cv.nbrs.get(item, []):
                    score[b] += wt * c
            out[u] = [p for p, _ in score.most_common(k)]
        return out

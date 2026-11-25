"""A derived 'visitor_type' field: REES46 has no login flag, so guests cannot be read from the data.

Every event carries a user_id, so the closest thing to a guest ("khách vãng lai") that the data can
identify is a visit by someone the store has never seen before. For each session (user_session):

    first_visit  - no earlier event of this user_id anywhere in the history (Oct + Nov when given):
                   the system knows nothing about the person = our guest proxy
    returning    - the user_id has earlier events (a returning visitor, logged in or recognised by cookie)

The field is a proxy: a first visit may still be a newly registered member, and a returning visitor may
not be logged in. It says what the system could know, not whether the person was logged in.
"""
from __future__ import annotations

import pandas as pd

FIRST, RETURNING = "first_visit", "returning"
LABEL = {FIRST: "Lần đầu ghé (khách vãng lai)", RETURNING: "Quay lại"}


def session_visitor_type(df: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.Series:
    """visitor_type per user_session of `df`. `history` (e.g. Oct+Nov) sets when each user was first seen;
    defaults to `df` itself."""
    h = df if history is None else history
    first_seen = h.groupby("user_id")["event_time"].min()
    sess = df.groupby("user_session").agg(user_id=("user_id", "first"), start=("event_time", "min"))
    first = sess["start"] <= sess["user_id"].map(first_seen)
    return first.map({True: FIRST, False: RETURNING}).rename("visitor_type")


def add_visitor_type(df: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Copy of `df` with a 'visitor_type' column (the type of the session each event belongs to)."""
    return df.assign(visitor_type=df["user_session"].map(session_visitor_type(df, history)))

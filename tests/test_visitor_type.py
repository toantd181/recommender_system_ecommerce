import pandas as pd

from visitor_type import FIRST, RETURNING, add_visitor_type, session_visitor_type


def ev(day, user, sess):
    return {"event_time": pd.Timestamp("2019-11-01") + pd.Timedelta(days=day), "user_id": user, "user_session": sess}


def test_first_visit_uses_history():
    hist = pd.DataFrame([ev(-20, 2, "old")])                     # user 2 was seen in October
    df = pd.DataFrame([ev(0, 1, "a"), ev(0.1, 1, "a"), ev(3, 1, "b"), ev(1, 2, "c")])
    vt = session_visitor_type(df, pd.concat([hist, df]))
    assert vt["a"] == FIRST and vt["b"] == RETURNING and vt["c"] == RETURNING
    assert session_visitor_type(df)["c"] == FIRST                 # without the October history it looks new
    assert add_visitor_type(df)["visitor_type"].tolist() == [FIRST, FIRST, RETURNING, FIRST]

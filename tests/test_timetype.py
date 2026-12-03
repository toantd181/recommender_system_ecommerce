import pandas as pd

from item2vec import CoVisitation
from timetype import RecentIntent, RepeatModel


def ev(day, etype, item, user, sess="s"):
    return {"event_time": pd.Timestamp("2019-11-01") + pd.Timedelta(days=day), "event_type": etype,
            "product_id": item, "user_id": user, "user_session": f"{sess}{user}"}


def test_repeat_model_prefers_recent_cart_over_old_view():
    rows = []
    # many users: those who carted recently come back, those who only viewed long ago do not
    for u in range(200):
        rows += [ev(20.0, "cart", 1, u), ev(2.0, "view", 2, u)]
        if u < 100:
            rows.append(ev(25.0, "purchase", 1, u))  # in the last week: the outcome the table learns from
    rows += [ev(29.5, "cart", 1, 1000), ev(5.0, "view", 2, 1000)]
    m = RepeatModel(horizon_days=7, window_days=31)
    m.fit(pd.DataFrame(rows).sort_values("event_time"))
    assert m.recommend([1000], 2)[1000] == [1, 2]  # recent cart first, old view second
    assert m.recommend([999999], 5) == {999999: []}


def test_recent_intent_weights_by_type_and_age():
    rows = []
    for s in range(30):  # co-visitation: item 1 -> item 10, item 2 -> item 20
        rows += [ev(1, "view", 1, 100 + s, f"a{s}"), ev(1.001, "view", 10, 100 + s, f"a{s}"),
                 ev(1, "view", 2, 200 + s, f"b{s}"), ev(1.001, "view", 20, 200 + s, f"b{s}")]
    rows += [ev(29.0, "view", 2, 7), ev(29.9, "cart", 1, 7)]  # user 7: a view of 2 yesterday, a cart of 1 today
    df = pd.DataFrame(rows).sort_values("event_time")
    cv = CoVisitation().fit(df)
    ri = RecentIntent(covisit=cv)
    ri.fit(df)
    assert ri.recommend([7], 2)[7][0] == 10  # the fresher, heavier cart on item 1 wins

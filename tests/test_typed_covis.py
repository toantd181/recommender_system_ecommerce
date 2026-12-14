import pandas as pd

from typed_covis import TypedCoVisit


def _events(rows):
    return pd.DataFrame(rows, columns=["user_id", "product_id", "event_type", "event_time"]).assign(
        event_time=lambda d: pd.to_datetime(d["event_time"]))


def test_click2buy_pairs_and_seen_exclusion():
    df = _events([
        # users 1 and 2 view A then cart B within an hour -> A -> B is a click2buy pair
        (1, 10, "view", "2019-11-01 10:00"), (1, 20, "cart", "2019-11-01 10:05"),
        (2, 10, "view", "2019-11-02 10:00"), (2, 20, "cart", "2019-11-02 10:30"),
        # user 3 views C, then carts D two days later: outside the 24 h window, no pair
        (3, 30, "view", "2019-11-03 10:00"), (3, 40, "cart", "2019-11-05 11:00"),
        # user 4 only viewed A recently -> should get B; user 5 already carted B -> B is excluded
        (4, 10, "view", "2019-11-06 09:00"),
        (5, 10, "view", "2019-11-06 09:00"), (5, 20, "cart", "2019-11-06 09:10"),
    ])
    m = TypedCoVisit(w_b2b=0).fit(df)
    keys = m.c2b[0].tolist()
    assert 10 in keys and 30 not in keys
    recs = m.recommend([4, 5, 99], k=5)
    assert recs[4] == [20]
    assert 20 not in recs[5]
    assert recs[99] == []

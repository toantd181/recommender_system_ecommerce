import pandas as pd

from run_unseen import unseen_queries, with_revisits


def ev(t, e, p, u):
    return {"event_time": pd.Timestamp("2019-11-24") + pd.Timedelta(minutes=t), "event_type": e, "product_id": p,
            "user_id": u}


def test_unseen_queries_cut_at_first_cart():
    fit = pd.DataFrame([ev(-100, "view", 1, 7)])  # user 7 has history -> not unseen
    win = pd.DataFrame([
        ev(0, "view", 10, 1), ev(1, "view", 10, 1), ev(2, "view", 11, 1), ev(3, "cart", 11, 1),
        ev(4, "view", 12, 1), ev(5, "purchase", 13, 1),  # after the cut: targets only
        ev(0, "cart", 20, 2),                              # carts first: empty query
        ev(0, "view", 30, 3),                              # never carts: no target
        ev(0, "view", 40, 7), ev(1, "cart", 40, 7),
    ])
    users, P, T = unseen_queries(fit, win)
    got = dict(zip(users, zip(P, T)))
    assert set(got) == {1, 2}
    assert got[1] == ([10, 11], {11, 13})  # consecutive repeat collapsed, view after the cut ignored
    assert got[2] == ([], {20})


def test_with_revisits():
    assert with_revisits([1, 2, 3, 2], [9, 3, 8], 2) == [2, 3, 9, 8]

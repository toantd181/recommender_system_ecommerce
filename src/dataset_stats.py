"""Descriptive statistics of the November event log for the report's dataset section.

    PYTHONPATH=src python src/dataset_stats.py data/nov_full.parquet > results/dataset_stats.txt

Reads one column at a time and works on compact integer codes (bincount / unique on int64 keys), so the full
month (67.5M events) fits in a few GB.
"""
from __future__ import annotations

import gc
import sys

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq


def q(x: np.ndarray, ps=(25, 50, 75, 90, 99)) -> str:
    v = np.percentile(x, ps)
    return ", ".join(f"p{p} {a:g}" for p, a in zip(ps, v)) + f", mean {x.mean():.2f}, max {x.max():g}"


def col(path, name):
    return pq.read_table(path, columns=[name])[name].combine_chunks()


def codes(path, name):
    """Column as dense int32 codes 0..k-1, and k."""
    c, u = pd.factorize(col(path, name).to_numpy(zero_copy_only=False), sort=False)
    return c.astype(np.int32), len(u)


def n_pairs_per(a: np.ndarray, b: np.ndarray, nb: int, na: int) -> np.ndarray:
    """For each value of a: number of distinct b seen with it."""
    key = np.unique(a.astype(np.int64) * nb + b)
    return np.bincount((key // nb).astype(np.int64), minlength=na)


def main(path: str) -> None:
    et = pq.read_table(path, columns=["event_type"], read_dictionary=["event_type"])["event_type"].combine_chunks()
    names = et.dictionary.to_pylist()
    e = np.asarray(et.indices).astype(np.int8)
    n = len(e)
    cnt = {names[k]: int(v) for k, v in enumerate(np.bincount(e, minlength=len(names)))}
    print(f"events {n:,}")
    for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
        print(f"  {k:9s} {v:>12,} ({v / n:.2%})")
    print(f"cart / view {cnt['cart'] / cnt['view']:.4f}, purchase / view {cnt['purchase'] / cnt['view']:.4f}, "
          f"purchase / cart {cnt['purchase'] / cnt['cart']:.3f}")
    pos = np.isin(e, [names.index("cart"), names.index("purchase")])
    del e, et
    for c in ["category_code", "brand"]:
        print(f"missing {c}: {col(path, c).null_count / n:.1%}")
    price = col(path, "price")
    print(f"price <= 0: {pc.sum(pc.less_equal(price, 0)).as_py() / n:.2%}")

    u, nu = codes(path, "user_id")
    i, ni = codes(path, "product_id")
    s, ns = codes(path, "user_session")
    c, nc = codes(path, "category_id")
    print(f"users {nu:,}, items {ni:,}, sessions {ns:,}, categories {nc:,}")

    items_per_user = n_pairs_per(u, i, ni, nu)
    npairs = int(items_per_user.sum())
    print(f"distinct user-item pairs {npairs:,}, density {npairs / (nu * ni):.2e} "
          f"(sparsity {1 - npairs / (nu * ni):.6%})")
    eu = np.bincount(u, minlength=nu)
    print("events per user:", q(eu))
    print(f"  users with 1 event {(eu == 1).mean():.1%}, 1-4 {(eu <= 4).mean():.1%}, >=5 {(eu >= 5).mean():.1%}")
    print("distinct items per user:", q(items_per_user))
    print(f"  users with any cart/purchase {(np.bincount(u, weights=pos, minlength=nu) > 0).mean():.1%}")

    ei = np.sort(np.bincount(i, minlength=ni))[::-1]
    print("events per item:", q(ei))
    cum = np.cumsum(ei) / n
    for f in (0.01, 0.1, 0.2):
        print(f"  top {f:.0%} items hold {cum[int(ni * f) - 1]:.1%} of events")
    print(f"  items with <3 events {(ei < 3).mean():.1%}")

    es = np.bincount(s, minlength=ns)
    print("events per session:", q(es))
    print(f"  sessions with 1 event {(es == 1).mean():.1%}")
    ds = n_pairs_per(s, i, ni, ns)
    print("distinct items per session:", q(ds))
    print(f"  sessions with >=2 distinct items {(ds >= 2).mean():.1%}")
    spu = n_pairs_per(u, s, ns, nu)
    print("sessions per user:", q(spu))
    print(f"  users with 1 session {(spu == 1).mean():.1%}")
    cs = n_pairs_per(s, c, nc, ns)
    print(f"sessions within one category: {(cs[ds >= 2] == 1).mean():.1%} (of sessions with >=2 distinct items)")
    del u, s, c
    gc.collect()

    _, first = np.unique(i, return_index=True)
    print("price per item (first seen):", q(price.to_numpy()[first]))
    del i, price
    day = pd.Series(pd.to_datetime(col(path, "event_time").to_numpy()).day).value_counts().sort_index()
    print("events per day: median {:,.0f}, max {:,} on {}/11, min {:,} on {}/11".format(
        day.median(), day.max(), day.idxmax(), day.min(), day.idxmin()))
    print("  " + " ".join(f"{d}:{v / 1e6:.2f}M" for d, v in day.items()))


if __name__ == "__main__":
    main(sys.argv[1])

import numpy as np
import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from semrec.data.splits import global_temporal, leave_last_out

rows = st.lists(
    st.tuples(st.integers(0, 15), st.integers(0, 30), st.integers(0, 1000)),
    min_size=20,
    max_size=200,
)


def _df(rs: list[tuple[int, int, int]]) -> pl.DataFrame:
    df = pl.DataFrame(rs, schema={"user_id": pl.Int64, "item_id": pl.Int64, "timestamp": pl.Int64}, orient="row")
    return df.unique(["user_id", "item_id"], keep="first").with_columns(rating=pl.lit(1.0))


def _seq(df: pl.DataFrame, u: int) -> list[tuple[int, int]]:
    s = df.filter(pl.col("user_id") == u).sort(["timestamp", "item_id"])
    return list(zip(s["timestamp"], s["item_id"], strict=True))


@given(rows)
@settings(max_examples=60, deadline=None)
def test_loo_no_leakage(rs: list[tuple[int, int, int]]) -> None:
    df = _df(rs)
    sp = leave_last_out(df, max_history=5)
    for u, hist, tgt in sp.test.iter_rows():
        items = [i for _, i in _seq(df, u)]
        assert tgt == items[-1] and hist == items[:-1][-5:]
        assert tgt not in items[:-1]
    for u, hist, tgt in sp.val.iter_rows():
        items = [i for _, i in _seq(df, u)]
        assert tgt == items[-2] and items[-1] not in hist
    train_by_user = sp.train.group_by("user_id").agg(pl.col("item_id").count().alias("n"))
    for u, n in train_by_user.iter_rows():
        assert n == len(_seq(df, u)) - 2  # train never contains val/test targets


@given(rows)
@settings(max_examples=60, deadline=None)
def test_temporal_no_leakage(rs: list[tuple[int, int, int]]) -> None:
    df = _df(rs)
    sp = global_temporal(df, max_history=1000)
    t_val = float(np.quantile(df["timestamp"].to_numpy(), 0.8))
    t_test = float(np.quantile(df["timestamp"].to_numpy(), 0.9))
    assert (sp.train["timestamp"] < t_val).all() if sp.train.height else True
    for split, cutoff in ((sp.val, t_val), (sp.test, t_test)):
        for u, hist, tgt in split.iter_rows():
            seq = _seq(df, u)
            idx = next(k for k, (t, _) in enumerate(seq) if t >= cutoff)
            assert seq[idx][1] == tgt
            assert hist == [i for _, i in seq[:idx]][-1000:]
            assert all(t < cutoff for t, _ in seq[:idx])


def test_splits_deterministic(smoke_cfg) -> None:  # type: ignore[no-untyped-def]
    from semrec.data.adapters import make_adapter

    df = make_adapter(smoke_cfg.data, 0).load_interactions()
    a, b = leave_last_out(df, 20), leave_last_out(df, 20)
    assert a.test.equals(b.test) and a.train.equals(b.train)
    c, d = global_temporal(df, 20), global_temporal(df, 20)
    assert c.test.equals(d.test)

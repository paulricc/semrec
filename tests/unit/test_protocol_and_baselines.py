import numpy as np
import polars as pl
import pytest
import torch

from semrec.config.schema import SASRecConfig
from semrec.eval.protocol import build_eval_set, evaluate, validate_ranked
from semrec.eval.slices import slice_masks
from semrec.models.baselines.ease import EASE, tune_ease
from semrec.models.baselines.popularity import Popularity
from semrec.models.baselines.sasrec import SASRec


def _toy():  # type: ignore[no-untyped-def]
    # Two blocks of users: block A likes items 0-3, block B likes 4-7.
    rows = []
    for u in range(40):
        base = 0 if u < 20 else 4
        for t, i in enumerate([base, base + 1, base + 2]):
            rows.append((u, i, t, 1.0))
    train = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.Int64,
            "item_id": pl.Int64,
            "timestamp": pl.Int64,
            "rating": pl.Float64,
        },
        orient="row",
    )
    ex = pl.DataFrame({"user_id": list(range(40)), "history": [[0, 1, 2] if u < 20 else [4, 5, 6] for u in range(40)],
                       "target": [3 if u < 20 else 7 for u in range(40)]}, schema={"user_id": pl.Int64, "history": pl.List(pl.Int64), "target": pl.Int64})  # fmt: skip
    pop = np.bincount(train["item_id"].to_numpy(), minlength=8)
    return train, ex, pop


def test_eval_set_is_seeded_and_capped() -> None:
    _, ex, pop = _toy()
    a = build_eval_set(ex, 8, pop, [10], 15, 0)
    b = build_eval_set(ex, 8, pop, [10], 15, 0)
    assert len(a.targets) == 15 and np.array_equal(a.user_ids, b.user_ids)


def test_protocol_rejects_history_leak_and_reports_invalid() -> None:
    with pytest.raises(ValueError, match="history"):
        validate_ranked(np.array([[1, 2]]), [[2]], 5)
    assert validate_ranked(np.array([[1, 9, 1]]), [[]], 5) > 0  # out-of-catalog + repeat


def test_popularity_ease_sasrec_learn_toy_structure() -> None:
    train, ex, pop = _toy()
    es = build_eval_set(ex, 8, pop, [10], None, 0)
    p = evaluate(Popularity(pop), es).per_user["recall@10"].mean()
    ease = EASE(8, 1.0).fit(train)
    e = evaluate(ease, es).per_user["ndcg@10"].mean()
    assert e > 0.3
    best, grid = tune_ease(train, 8, es, [1.0, 100.0], 100)
    assert best.lam in grid and len(grid) == 2
    s = SASRec(
        8,
        SASRecConfig(hidden=16, layers=1, heads=1, epochs=40, batch_size=16, max_len=5, lr=0.01, patience=40),
        seed=0,
        device="cpu",
    )
    fit = s.fit(train, es)
    assert fit["val_ndcg@10"] > 0.2 and p <= 1.0
    out = s.recommend([[0, 1, 2]], 5)
    assert not set(out[0].tolist()) & {0, 1, 2}


def test_ease_restricts_to_top_n_items() -> None:
    train, _, _ = _toy()
    m = EASE(8, 1.0, max_items=4).fit(train)
    s = m.scores([[0]])
    assert np.isneginf(s[0]).sum() >= 4  # dropped items score -inf


def test_slice_masks() -> None:
    pop = np.array([100, 50, 1, 0, 0])
    m = slice_masks(np.array([0, 2, 3]), np.array([3, 9, 5]), pop, cold_threshold=5, head_fraction=0.2)
    assert m["head_target"].tolist() == [True, False, False] and m["cold_target"].tolist() == [
        False,
        True,
        True,
    ]
    assert m["short_history"].tolist() == [True, False, True]


def test_sasrec_left_padding_does_not_change_scores() -> None:
    """A short history must score the same however much left padding precedes it."""
    short = SASRec(30, SASRecConfig(hidden=16, max_len=3), seed=0, device="cpu")
    long = SASRec(30, SASRecConfig(hidden=16, max_len=8), seed=0, device="cpu")
    state = short.net.state_dict()
    # Positions align from the right.
    state["pos_emb.weight"] = torch.cat([torch.zeros(5, 16), state["pos_emb.weight"]])
    long.net.load_state_dict(state)
    a, b = short.scores([[1, 2, 3]]), long.scores([[1, 2, 3]])

    seen = np.isneginf(a)
    assert np.abs(a[~seen]).max() > 0
    np.testing.assert_allclose(a[~seen], b[~seen], rtol=1e-5, atol=1e-6)


def test_sasrec_embeddings_start_at_configured_scale() -> None:
    net = SASRec(500, SASRecConfig(hidden=32, init_std=0.02), seed=0, device="cpu").net

    assert net.item_emb.weight[1:].std().item() == pytest.approx(0.02, rel=0.1)
    assert net.pos_emb.weight.std().item() == pytest.approx(0.02, rel=0.1)
    assert not net.item_emb.weight[0].any()

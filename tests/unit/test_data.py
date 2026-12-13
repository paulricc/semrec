import polars as pl
import pytest

from semrec.config.schema import DataConfig
from semrec.data import filtering, schemas
from semrec.data.adapters.movielens import parse_title_year, top_tags
from semrec.data.adapters.synthetic import SyntheticAdapter
from semrec.data.stats import compute_stats, gini, render_data_card


def test_kcore_converges_and_satisfies_core() -> None:
    syn = SyntheticAdapter(DataConfig(syn_users=120, syn_items=60), seed=1)
    df = filtering.dedup_earliest(syn.load_interactions())
    core = filtering.kcore(df, 8)
    assert core.group_by("user_id").len()["len"].min() >= 8
    assert core.group_by("item_id").len()["len"].min() >= 8
    assert filtering.kcore(core, 8).height == core.height  # fixed point


def test_dedup_keeps_earliest() -> None:
    df = pl.DataFrame({"user_id": [1, 1], "item_id": [2, 2], "timestamp": [9, 3], "rating": [1.0, 5.0]})
    out = filtering.dedup_earliest(df)
    assert out.height == 1 and out["timestamp"][0] == 3


def test_filter_pipeline_contiguous_ids() -> None:
    syn = SyntheticAdapter(DataConfig(syn_users=100, syn_items=50), seed=0)
    f = filtering.filter_interactions(syn.load_interactions(), syn.load_items(), None, 3, 60, 0)
    assert f.interactions["user_id"].max() == f.interactions["user_id"].n_unique() - 1
    assert f.interactions["item_id"].max() == f.items.height - 1
    assert f.user_map.height == f.interactions["user_id"].n_unique()


def test_subsample_is_seeded() -> None:
    df = SyntheticAdapter(DataConfig(), seed=0).load_interactions()
    a = filtering.subsample_users(df, 50, 3)["user_id"].unique().sort()
    b = filtering.subsample_users(df, 50, 3)["user_id"].unique().sort()
    assert a.equals(b) and a.len() == 50


def test_synthetic_deterministic_and_validates() -> None:
    a = SyntheticAdapter(DataConfig(), seed=5)
    b = SyntheticAdapter(DataConfig(), seed=5)
    assert a.load_interactions().equals(b.load_interactions())
    schemas.validate_interactions(a.load_interactions())
    schemas.validate_items(a.load_items())


def test_schema_rejects_bad_frames() -> None:
    bad = pl.DataFrame(
        {"user_id": [1], "item_id": [1], "timestamp": [None], "rating": [1.0]},
        schema_overrides={"timestamp": pl.Int64},
    )
    with pytest.raises(Exception):  # noqa: B017 - pandera raises SchemaError subclasses
        schemas.validate_interactions(bad)


def test_movielens_parsing_helpers() -> None:
    assert parse_title_year("Toy Story (1995)") == ("Toy Story", 1995)
    assert parse_title_year("No Year") == ("No Year", None)
    assert top_tags(["Funny", "funny", "dark", "Dark", "dark", "x"], 2) == ["dark", "funny"]


def test_stats_and_card() -> None:
    syn = SyntheticAdapter(DataConfig(), seed=0)
    st = compute_stats(syn.load_interactions(), 240)
    assert st["n_users"] == 400 and 0 < st["sparsity"] < 1 and 0 <= st["pop_gini"] <= 1
    card = render_data_card(st, {"name": "x", "adapter": "synthetic", "min_rating": None, "k": 5, "n_users_cfg": "all", "seed": 0,
                                 "max_history": 50, "license": "none", "source_note": "n"})  # fmt: skip
    assert "# Data card" in card and "400" in card
    assert gini(pl.Series([1, 1, 1]).to_numpy()) < 1e-9

"""Stages on synthetic data with the tiny randomly-initialised LM (no downloads)."""

import json

import numpy as np
import polars as pl
import torch

from semrec import stages
from semrec.models.generative.decode import GenerativeRecommender
from semrec.models.generative.tokenizer_ext import make_vocab
from semrec.models.generative.train import load_base
from semrec.utils.device import pick_device


def test_data_stage_outputs(smoke_run, smoke_bundle) -> None:  # type: ignore[no-untyped-def]
    p, _ = smoke_run
    d = p.runs["data"].path
    for f in (
        "interactions.parquet",
        "items.parquet",
        "data_stats.json",
        "data_card.md",
        "loo_test.parquet",
        "temporal_test.parquet",
    ):
        assert (d / f).exists()
    st = json.loads((d / "data_stats.json").read_text())
    assert st["n_users"] > 100 and "# Data card" in (d / "data_card.md").read_text()
    # leakage: no val/test target appears in its own history
    for df in (smoke_bundle.val, smoke_bundle.test):
        assert all(t not in h for h, t in zip(df["history"].to_list(), df["target"].to_list(), strict=True))


def test_sid_stage_unique_and_coherent(smoke_run) -> None:  # type: ignore[no-untyped-def]
    p, _ = smoke_run
    sid = p.runs["sid_rqvae"].path
    q = json.loads((sid / "sid_metrics.json").read_text())
    assert q["unique_sid_fraction"] == 1.0 and q["utilization_l1"] > 0.5
    assert q["coherence_same_prefix1"] > q["coherence_random_pairs"]
    sm = pl.read_parquet(sid / "sid_map.parquet")
    assert sm["sid"].list.len().unique().to_list() == [4]


def test_constrained_decoding_returns_k_valid_unseen_distinct(smoke_run, smoke_bundle) -> None:  # type: ignore[no-untyped-def]
    p, _ = smoke_run
    cfg = p.cfg
    gen_dir = p.runs["gen_rqvae_s0"].path
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(gen_dir / "hf")
    model = AutoModelForCausalLM.from_pretrained(gen_dir / "hf").eval()
    cat = stages.make_catalog(p.runs["data"].path, p.runs["embed"].path, p.runs["sid_rqvae"].path)
    vocab = make_vocab(tok, 3, cfg.sid.codebook_size, int(cat.sids[:, -1].max()))
    rec = GenerativeRecommender(model, tok, vocab, cat, torch.device("cpu"), cfg.llm.max_prompt_items, False, 10, 8)
    hists = [list(h) for h in smoke_bundle.test["history"].to_list()[:6]]
    items, scores, invalid = rec.recommend_scored(hists, 5)
    assert invalid == 0.0 and items.shape == (6, 5)
    for row, h in zip(items, hists, strict=True):
        assert (row >= 0).all() and len(set(row.tolist())) == 5 and not set(row.tolist()) & set(h)
        assert (row < smoke_bundle.n_items).all()
    assert (np.diff(scores, axis=1) <= 1e-6).all()  # best first
    assert 0.0 <= rec.unconstrained_invalid_rate(hists[:3], beams=4) <= 1.0


def test_untrained_tiny_lm_unconstrained_is_mostly_invalid_but_constrained_is_not(smoke_run, smoke_bundle) -> None:  # type: ignore[no-untyped-def]
    from semrec.models.generative.tokenizer_ext import extend_tokenizer_and_model

    p, _ = smoke_run
    cfg = p.cfg
    model, tok = load_base(cfg.llm, 0)
    cat = stages.make_catalog(p.runs["data"].path, p.runs["embed"].path, p.runs["sid_rqvae"].path)
    vocab = extend_tokenizer_and_model(tok, model, 3, cfg.sid.codebook_size, int(cat.sids[:, -1].max()), 0)
    model.eval()
    rec = GenerativeRecommender(model, tok, vocab, cat, pick_device("cpu"), 10, False, 10, 4)
    hists = [list(h) for h in smoke_bundle.test["history"].to_list()[:4]]
    assert rec.unconstrained_invalid_rate(hists, beams=4) > 0.5
    _, _, inv = rec.recommend_scored(hists, 3)
    assert inv == 0.0


def test_stages_are_cached_on_rerun(smoke_run) -> None:  # type: ignore[no-untyped-def]
    p, _ = smoke_run
    from semrec.pipeline import Pipeline
    from semrec.tracking import NoopTracker

    p2 = Pipeline(p.cfg, NoopTracker())
    data = p2.data()
    assert data.cached and data.hash == p.runs["data"].hash


def test_report_contents(smoke_run) -> None:  # type: ignore[no-untyped-def]
    p, result = smoke_run
    md = (p.cfg.reports_dir and __import__("pathlib").Path(p.cfg.reports_dir) / "smoke" / "results.md").read_text()
    for needle in (
        "## Main results",
        "## Semantic ID quality",
        "## LLM-as-judge evaluation",
        "Paired bootstrap",
        "Environment",
    ):
        assert needle in md
    assert result["models"]["gen_rqvae"]["meta"]["invalid_rate_constrained"] == 0.0


def test_temporal_split_stage_runs(smoke_run) -> None:  # type: ignore[no-untyped-def]
    p, _ = smoke_run
    b = stages.load_data(p.runs["data"].path, "temporal")
    assert b.test.height > 0 and b.val.height > 0

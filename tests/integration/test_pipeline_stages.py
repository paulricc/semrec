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


def test_history_loss_run_end_to_end_and_before_after_table(smoke_run, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from semrec.eval.compare import before_after
    from semrec.package import package_model
    from semrec.pipeline import Pipeline, variant
    from semrec.serve.recommender import PackagedRecommender
    from semrec.tracking import NoopTracker

    base, result = smoke_run
    drive = tmp_path / "drive"
    sets = ["llm.loss_on_history=true", "llm.phase1_epochs=2", "llm.phase2_epochs=25", "llm.eval_every=200"]
    cfg = variant(base.cfg, [*sets, f"artifacts_mirror_dir={drive}"])
    p = Pipeline(cfg, NoopTracker())
    r = base.runs
    new = p.generative(cfg, r["data"], r["embed"], r["sid_rqvae"], "gen_rqvae_s0", 0)
    old = r["gen_rqvae_s0"]
    assert result["models"]["gen_rqvae"]["runs"] == {"0": old.hash} and new.hash != old.hash
    assert (drive / "run" / new.hash / "manifest.json").exists() and not list(drive.rglob("*.tar"))
    meta = json.loads((new.path / "meta.json").read_text())
    assert meta["invalid_rate_constrained"] == 0.0

    data = r["data"].path
    pop = stages.load_data(data, "loo").train_pop
    _, test = stages.eval_sets(cfg, stages.load_data(data, "loo"))
    lists = np.load(new.path / "ranked_test.npy")
    assert len(np.unique(lists[:, :5])) > 50, "lists must depend on the history"
    assert np.mean([t in row for t, row in zip(test.targets, lists[:, :10], strict=True)]) > np.mean(
        [t in np.argsort(-pop)[:10] for t in test.targets]
    )
    table = before_after([old.path], new.path, r["ease"].path, data, 50)
    assert "| ndcg@10 |" in table and f"on the {len(test.targets)} users" in table

    out = tmp_path / "pkg"
    out.mkdir()
    package_model(cfg, new.path, r["sid_rqvae"].path, r["embed"].path, data, out)
    rec = PackagedRecommender(out, device="cpu")
    served = [i for i, *_ in rec.recommend([rec.idx_to_raw[i] for i in test.histories[0]], 5, True)]
    assert served == [rec.idx_to_raw[int(i)] for i in lists[0][:5]]


def test_before_after_uses_only_shared_users(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from semrec.artifacts import Manifest
    from semrec.eval.compare import before_after

    n = 40
    pl.DataFrame({"item_id": list(range(n))}).write_parquet(tmp_path / "items.parquet")
    pl.DataFrame({"user_id": [0], "item_id": [0]}).write_parquet(tmp_path / "loo_train.parquet")
    pl.DataFrame({"user_id": list(range(n)), "history": [[0]] * n, "target": list(range(n))}).write_parquet(
        tmp_path / "loo_test.parquet"
    )

    def run(name: str, max_users: int, hit: bool) -> None:
        d = tmp_path / name
        d.mkdir()
        cfg = {"eval": {"ks": [10], "max_users": max_users}, "split": "loo", "seed": 0}
        Manifest(stage="run", hash=name, config=cfg).write(d)
        users = (
            np.arange(n) if max_users == n else np.sort(np.random.default_rng(0).choice(n, max_users, replace=False))
        )
        ranked = np.full((max_users, 10), -1)
        ranked[:, 0] = users if hit else (users + 1) % n
        np.save(d / "ranked_test.npy", ranked)
        (d / "meta.json").write_text(json.dumps({"best_val_ndcg@10": 0.05, "val_grid": {"1": 0.03, "2": 0.04}}))

    run("old", 8, hit=False)
    run("new", n, hit=True)
    table = before_after([tmp_path / "old"], tmp_path / "new", tmp_path / "old", tmp_path, 20)
    assert "| recall@10 | 0.0000 | 1.0000 | +1.0000 [+1.0000, +1.0000] |" in table
    assert "EASE 0.0400, new run 0.0500" in table and "8 users" in table

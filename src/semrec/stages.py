"""Pipeline stages. Each stage is a pure function of (config, upstream artifacts) -> a directory.

The functions here do the work; :mod:`semrec.pipeline` decides order, hashing and caching.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from semrec.artifacts.store import ResumeMirror
from semrec.config.schema import Config
from semrec.data import filtering, schemas, splits, stats
from semrec.data.adapters import make_adapter
from semrec.eval.metrics import PAD
from semrec.eval.protocol import EvalSet, Recommender, build_eval_set, evaluate
from semrec.items.embed import embed_items
from semrec.items.text import build_item_texts
from semrec.models.baselines.ease import tune_ease
from semrec.models.baselines.popularity import Popularity
from semrec.models.baselines.sasrec import SASRec
from semrec.models.generative.datasets import (
    Example,
    ItemCatalog,
    history_windows,
    phase1_examples,
    phase2_examples,
    user_sequences,
)
from semrec.models.generative.decode import GenerativeRecommender
from semrec.models.generative.train import train_generative
from semrec.sid.dedup import dedup_codes
from semrec.sid.metrics import sid_quality
from semrec.sid.random_ids import random_codes
from semrec.sid.rkmeans import fit_rkmeans
from semrec.sid.rqvae import train_rqvae
from semrec.tracking.base import Tracker
from semrec.utils.device import describe_hardware, pick_device
from semrec.utils.logging import get_logger
from semrec.utils.seed import seed_everything

log = get_logger(__name__)


# ----------------------------------------------------------------------------- data
def stage_data(cfg: Config, out: Path) -> dict[str, Any]:
    """Ingest -> validate -> filter -> remap -> both splits -> stats + data card."""
    d = cfg.data
    adapter = make_adapter(d, cfg.seed)
    inter = schemas.validate_interactions(adapter.load_interactions())
    items = schemas.validate_items(adapter.load_items())
    f = filtering.filter_interactions(inter, items, d.min_rating, d.k_core, d.n_users, cfg.seed)
    schemas.validate_interactions(f.interactions)
    f.interactions.write_parquet(out / "interactions.parquet")
    f.items.write_parquet(out / "items.parquet")
    (out / "id_maps").mkdir()
    f.user_map.write_parquet(out / "id_maps" / "users.parquet")
    f.item_map.write_parquet(out / "id_maps" / "items.parquet")
    for method in ("loo", "temporal"):
        sp = splits.make_split(f.interactions, method, d.max_history)
        sp.train.write_parquet(out / f"{method}_train.parquet")
        schemas.validate_eval_examples(sp.val).write_parquet(out / f"{method}_val.parquet")
        schemas.validate_eval_examples(sp.test).write_parquet(out / f"{method}_test.parquet")
    st = stats.compute_stats(f.interactions, items.height)
    (out / "data_stats.json").write_text(json.dumps(st, indent=2))
    summary = {
        "name": d.name, "adapter": d.adapter, "min_rating": d.min_rating, "k": d.k_core,
        "n_users_cfg": d.n_users or "all", "seed": cfg.seed, "max_history": d.max_history,
        "license": "GroupLens research license (research use, redistribution under the same terms)" if d.adapter == "movielens" else "synthetic, no license",
        "source_note": "Downloaded from GroupLens and verified by SHA256." if d.adapter == "movielens" else "Generated deterministically.",
    }  # fmt: skip
    (out / "data_card.md").write_text(stats.render_data_card(st, summary))
    return st


@dataclass
class DataBundle:
    """Loaded data artifact for one split method."""

    items: pl.DataFrame
    train: pl.DataFrame
    val: pl.DataFrame
    test: pl.DataFrame
    n_items: int
    train_pop: np.ndarray


def load_data(data_dir: Path, split: str) -> DataBundle:
    """Read the data stage output for ``split`` (``loo`` or ``temporal``)."""
    items = pl.read_parquet(data_dir / "items.parquet")
    train = pl.read_parquet(data_dir / f"{split}_train.parquet")
    n_items = items.height
    pop = np.bincount(train["item_id"].to_numpy(), minlength=n_items)
    return DataBundle(
        items, train, pl.read_parquet(data_dir / f"{split}_val.parquet"),
        pl.read_parquet(data_dir / f"{split}_test.parquet"), n_items, pop,
    )  # fmt: skip


def eval_sets(cfg: Config, data: DataBundle, max_users_val: int | None = None) -> tuple[EvalSet, EvalSet]:
    """(val, test) eval sets with the shared protocol and seeded user cap."""
    e, d = cfg.eval, cfg.data

    def build(examples: pl.DataFrame, max_users: int | None) -> EvalSet:
        return build_eval_set(
            examples, data.n_items, data.train_pop, e.ks, max_users, cfg.seed, d.cold_threshold, d.head_fraction
        )

    return build(data.val, max_users_val or e.max_users), build(data.test, e.max_users)


# ----------------------------------------------------------------------------- items / sid
def stage_embed(cfg: Config, data_dir: Path, out: Path) -> dict[str, Any]:
    """Item text -> embeddings (content only)."""
    items = pl.read_parquet(data_dir / "items.parquet")
    texts = build_item_texts(items, cfg.items.template)
    emb = embed_items(texts, cfg.items, cache_dir=Path(cfg.artifacts_dir) / "cache")
    np.save(out / "embeddings.npy", emb)
    (out / "item_texts.json").write_text(json.dumps(texts))
    return {"n_items": len(texts), "dim": int(emb.shape[1])}


def stage_sid(cfg: Config, data_dir: Path, embed_dir: Path, out: Path) -> dict[str, Any]:
    """Learn codes (rqvae / rkmeans / random), dedup, compute quality metrics."""
    s = cfg.sid
    emb = np.load(embed_dir / "embeddings.npy")
    items = pl.read_parquet(data_dir / "items.parquet")
    seed_everything(cfg.seed)
    if s.method == "rqvae":
        codes, recon = train_rqvae(emb, s, cfg.seed)
    elif s.method == "rkmeans":
        codes, recon = fit_rkmeans(emb, s.levels, s.codebook_size, s.kmeans_iters, cfg.seed)
    else:
        codes, recon = random_codes(len(emb), s.levels, s.codebook_size, cfg.seed), {}
    full, dd = dedup_codes(codes, s.codebook_size)
    q = sid_quality(codes, s.codebook_size, items, dd, recon, cfg.seed)
    q["unique_sid_fraction"] = len({tuple(r) for r in full.tolist()}) / len(full)
    assert q["unique_sid_fraction"] == 1.0, "SIDs must be 100% unique after dedup"
    pl.DataFrame({"item_id": np.arange(len(full)), "sid": full.tolist()}).write_parquet(out / "sid_map.parquet")
    np.save(out / "sid_codes.npy", full)
    (out / "sid_metrics.json").write_text(json.dumps(q, indent=2))
    return q


def load_sid(sid_dir: Path) -> np.ndarray:
    """(n_items, L+1) code matrix."""
    return np.asarray(np.load(sid_dir / "sid_codes.npy"))


def make_catalog(data_dir: Path, embed_dir: Path, sid_dir: Path) -> ItemCatalog:
    """Prompt-builder view of the catalog."""
    items = pl.read_parquet(data_dir / "items.parquet").sort("item_id")
    return ItemCatalog(
        load_sid(sid_dir), json.loads((embed_dir / "item_texts.json").read_text()),
        items["title"].to_list(), items["year"].to_list(),
    )  # fmt: skip


# ----------------------------------------------------------------------------- results io
def save_result(out: Path, ranked: np.ndarray, meta: dict[str, Any]) -> None:
    """Persist test-set ranked lists + model metadata for the report stage."""
    np.save(out / "ranked_test.npy", ranked)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))


def measure_latency(
    model: Recommender, histories: list[list[int]], batch_size: int, n: int, k: int = 10
) -> dict[str, Any]:
    """p50/p95 latency per request at batch size 1 and ``batch_size``, plus throughput."""
    hs = histories[: max(n, batch_size)]
    model.recommend(hs[:1], k)  # warmup
    out: dict[str, Any] = {"hardware": describe_hardware()}
    for bs in sorted({1, batch_size}):
        times = []
        for b in range(0, min(len(hs), max(n, bs)), bs):
            chunk = hs[b : b + bs]
            t0 = time.perf_counter()
            model.recommend(chunk, k)
            times.append((time.perf_counter() - t0, len(chunk)))
        per_req = np.array([t / c for t, c in times])
        out[f"bs{bs}"] = {
            "p50_ms": float(np.percentile(per_req, 50) * 1000), "p95_ms": float(np.percentile(per_req, 95) * 1000),
            "throughput_rps": float(sum(c for _, c in times) / sum(t for t, _ in times)),
        }  # fmt: skip
    return out


# ----------------------------------------------------------------------------- baselines
def stage_popularity(cfg: Config, data: DataBundle, out: Path) -> dict[str, Any]:
    """Popularity baseline results."""
    _, test = eval_sets(cfg, data)
    m = Popularity(data.train_pop)
    save_result(out, np.asarray(m.recommend(test.histories, test.max_k)), {"model": "popularity"})
    return {}


def stage_ease(cfg: Config, data: DataBundle, out: Path) -> dict[str, Any]:
    """EASE: tune lambda on validation, evaluate once on test."""
    val, test = eval_sets(cfg, data)
    model, grid = tune_ease(data.train, data.n_items, val, cfg.ease.lambdas, cfg.ease.max_items)
    res = evaluate(model, test)
    meta = {
        "model": "ease",
        "best_lambda": model.lam,
        "val_grid": {str(k): v for k, v in grid.items()},
    }
    save_result(out, res.ranked, meta)
    return meta


def stage_sasrec(cfg: Config, data: DataBundle, seed: int, out: Path) -> dict[str, Any]:
    """SASRec with early stopping on validation NDCG@10; latency recorded."""
    val, test = eval_sets(cfg, data)
    model = SASRec(data.n_items, cfg.sasrec, seed, cfg.sasrec.device)
    fit = model.fit(data.train, val)
    res = evaluate(model, test)
    meta = {"model": "sasrec", "seed": seed, **fit,
            "latency": measure_latency(model, test.histories, cfg.eval.eval_batch_size, cfg.eval.latency_requests)}  # fmt: skip
    save_result(out, res.ranked, meta)
    return meta


# ----------------------------------------------------------------------------- generative
def stage_generative(
    cfg: Config,
    data: DataBundle,
    embed_dir: Path,
    sid_dir: Path,
    data_dir: Path,
    tracker: Tracker,
    seed: int,
    out: Path,
) -> dict[str, Any]:
    """Two-phase training, constrained-decoding evaluation, latency, packaging inputs."""
    llm = cfg.llm
    catalog = make_catalog(data_dir, embed_dir, sid_dir)
    codes = load_sid(sid_dir)
    val_small, _ = eval_sets(
        cfg.model_copy(update={"eval": cfg.eval.model_copy(update={"ks": [10]})}),
        data,
        llm.val_users,
    )
    p1 = phase1_examples(catalog, llm.phase1_ratio_title2sid, llm.phase1_epochs, seed) if llm.phase1 else []
    seqs = user_sequences(data.train)
    n_p2 = max(1, int(np.ceil(llm.phase2_epochs)))
    p2: list[Example] = []
    for e in range(n_p2):
        if llm.loss_on_history:
            p2 += history_windows(catalog, seqs, llm.max_prompt_items, seed * 100 + e)
            continue
        p2 += phase2_examples(
            catalog,
            seqs,
            llm.max_examples_per_user,
            llm.max_prompt_items,
            llm.include_titles_in_history,
            seed * 100 + e,
        )
    if llm.phase2_epochs < n_p2:
        p2 = p2[: int(len(p2) * llm.phase2_epochs / n_p2)]
    mirror = ResumeMirror.for_output(Path(cfg.artifacts_mirror_dir), out) if cfg.artifacts_mirror_dir else None
    metrics, model, tok, vocab = train_generative(
        llm, seed, codes, cfg.sid.codebook_size, catalog, p1, p2, val_small, tracker, out, mirror
    )
    device = pick_device(llm.device)
    model.eval()
    rec = GenerativeRecommender(model, tok, vocab, catalog, device, llm.max_prompt_items,
                                llm.include_titles_in_history, llm.extra_beams, llm.infer_batch_size,
                                name=f"generative_{cfg.sid.method}", amp=llm.amp,
                                continue_history=llm.loss_on_history)  # fmt: skip
    _, test = eval_sets(cfg, data)
    t0 = time.perf_counter()
    ranked, _, invalid = rec.recommend_scored(test.histories, test.max_k, constrained=True)
    infer_s = time.perf_counter() - t0
    diag = test.histories[: min(len(test.histories), 60)]
    meta = {
        "model": "generative", "sid_method": cfg.sid.method, "seed": seed, **metrics,
        "invalid_rate_constrained": invalid,
        "invalid_rate_unconstrained": rec.unconstrained_invalid_rate(diag),
        "short_list_rate": float((ranked == PAD).any(axis=1).mean()),
        "eval_seconds": infer_s, "n_phase1": len(p1), "n_phase2": len(p2),
        "latency": measure_latency(rec, test.histories, llm.infer_batch_size, cfg.eval.latency_requests),
    }  # fmt: skip
    save_result(out, ranked, meta)
    return meta


def torch_cleanup() -> None:
    """Release accelerator memory between runs."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- judge
def make_judge(cfg: Config, cache_path: Path | None) -> Any:
    """Judge from config: heuristic (offline), Ollama (local), or Anthropic API."""
    from semrec.judge.backends import AnthropicBackend, OllamaBackend
    from semrec.judge.judges import HeuristicJudge, LLMJudge

    j = cfg.judge
    if j.backend == "heuristic":
        return HeuristicJudge()
    backend = (
        AnthropicBackend(j.model, j.temperature)
        if j.backend == "anthropic"
        else OllamaBackend(j.model, j.ollama_url, j.temperature)
    )
    return LLMJudge(backend, j.max_retries, cache_path)


def stage_judge(cfg: Config, data: DataBundle, runs: dict[str, Path], out: Path, cache_dir: Path) -> dict[str, Any]:
    """LLM-as-judge on a seeded user subsample: pointwise per system + pairwise generative vs rivals.

    A random-item control list checks the judge can tell good from junk at all.
    """
    from semrec.judge.evaluate import JudgeInputs, render_judge_markdown, run_judge
    from semrec.judge.rubric import ItemView

    _, test = eval_sets(cfg, data)
    jc = cfg.judge
    rng = np.random.default_rng(cfg.seed)
    pick = np.sort(rng.choice(len(test.targets), size=min(jc.n_users, len(test.targets)), replace=False))
    items = data.items.sort("item_id")
    views = [ItemView(t, y, tuple(g)) for t, y, g in zip(items["title"], items["year"], items["genres"], strict=True)]
    systems = {
        "popularity": "popularity",
        "ease": "ease",
        "sasrec": "sasrec_s0",
        "generative": "gen_rqvae_s0",
    }
    ranked = {s: np.load(runs[lbl] / "ranked_test.npy") for s, lbl in systems.items() if lbl in runs}
    ranked["random"] = np.stack([
        rng.choice(np.setdiff1d(np.arange(data.n_items), test.histories[i]), size=test.max_k, replace=False) for i in range(len(test.targets))
    ])  # fmt: skip
    from semrec.eval.metrics import per_user_metrics

    ndcg = {s: float(per_user_metrics(r, test.targets, test.ks)["ndcg@10"].mean()) for s, r in ranked.items()}
    inp = JudgeInputs(
        users=[int(i) for i in pick],
        histories={int(i): [views[j] for j in test.histories[i][-jc.history_len :]] for i in pick},
        lists={s: {int(i): [views[j] for j in r[i][: jc.list_len] if j >= 0] for i in pick} for s, r in ranked.items()},
        offline_ndcg=ndcg,
    )  # fmt: skip
    baselines = [s for s in ("ease", "sasrec") if s in ranked]
    best = max(baselines, key=lambda s: ndcg[s]) if baselines else "popularity"
    pairs = [("generative", best), ("generative", "popularity"), ("generative", "random")]
    judge = make_judge(cfg, cache_dir / "judge_cache.jsonl")
    res = run_judge(judge, inp, [p for p in pairs if p[0] in ranked], cfg.seed, cfg.eval.bootstrap_resamples)
    res["offline_ndcg@10_all_users"] = ndcg
    res["markdown"] = render_judge_markdown(res, note="Item content only; held-out target hidden from the judge.")
    (out / "judge.json").write_text(json.dumps(res, indent=2, default=float))
    return {"parse_failures": res["parse_failures"]}

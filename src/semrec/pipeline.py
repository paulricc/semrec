"""Pipeline orchestration: stage order, hashing, tracking, variants (ablations, seeds)."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from semrec import stages
from semrec.artifacts import ArtifactStore, StageResult
from semrec.config.loader import deep_merge, parse_overrides
from semrec.config.schema import Config
from semrec.tracking.base import Tracker
from semrec.utils.logging import get_logger

log = get_logger(__name__)


def variant(cfg: Config, overrides: list[str]) -> Config:
    """A validated copy of ``cfg`` with dotted-key overrides applied."""
    return Config.model_validate(deep_merge(cfg.model_dump(), parse_overrides(overrides)))


def _flat_numeric(d: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, int | float) and v == v:
            out[f"{prefix}{k}"] = float(v)
        elif isinstance(v, dict):
            out.update(_flat_numeric(v, f"{prefix}{k}."))
    return out


class Pipeline:
    """Runs and caches every stage; ``self.runs`` maps a label to its artifact."""

    def __init__(self, cfg: Config, tracker: Tracker, force: bool = False) -> None:
        self.cfg = cfg
        self.tracker = tracker
        self.force = force
        self.store = ArtifactStore(
            Path(cfg.artifacts_dir), Path(cfg.artifacts_mirror_dir) if cfg.artifacts_mirror_dir else None
        )
        self.runs: dict[str, StageResult] = {}

    def _stage(
        self,
        label: str,
        stage: str,
        config: dict[str, Any],
        upstream: dict[str, str],
        fn: Callable[[Path], dict[str, Any] | None],
    ) -> StageResult:
        def wrapped(out: Path) -> dict[str, Any] | None:
            with self.tracker.run(
                label,
                nested=True,
                tags={"stage": stage, "final": "true" if stage in ("run",) else "false"},
            ):
                self.tracker.log_params({f"cfg.{k}": json.dumps(v, default=str)[:400] for k, v in config.items()})
                res = fn(out) or {}
                self.tracker.log_metrics(_flat_numeric(res))
                return res

        r = self.store.run_stage(stage, config, upstream, wrapped, self.force)
        self.runs[label] = r
        return r

    # ---- upstream
    def data(self) -> StageResult:
        """Data stage."""
        cfg = self.cfg
        return self._stage(
            "data",
            "data",
            {"data": cfg.data.model_dump(), "seed": cfg.seed},
            {},
            lambda out: stages.stage_data(cfg, out),
        )

    def embed(self, data: StageResult) -> StageResult:
        """Embedding stage."""
        cfg = self.cfg
        return self._stage("embed", "embed", {"items": cfg.items.model_dump()}, {"data": data.hash},
                           lambda out: stages.stage_embed(cfg, data.path, out))  # fmt: skip

    def sid(self, cfg: Config, data: StageResult, embed: StageResult, label: str) -> StageResult:
        """SID stage for ``cfg.sid.method``."""
        return self._stage(label, "sid", {"sid": cfg.sid.model_dump(), "seed": cfg.seed},
                           {"data": data.hash, "embed": embed.hash},
                           lambda out: stages.stage_sid(cfg, data.path, embed.path, out))  # fmt: skip

    # ---- models
    def baselines(self, data: StageResult) -> None:
        """Popularity, EASE and SASRec (all seeds)."""
        cfg = self.cfg
        bundle = stages.load_data(data.path, cfg.eval.split)
        base = {
            "eval": cfg.eval.hash_view(),
            "split": cfg.eval.split,
            "seed": cfg.seed,
        }
        up = {"data": data.hash}
        self._stage("popularity", "run", {**base, "model": "popularity"}, up,
                    lambda out: stages.stage_popularity(cfg, bundle, out))  # fmt: skip
        self._stage("ease", "run", {**base, "model": "ease", "ease": cfg.ease.model_dump()}, up,
                    lambda out: stages.stage_ease(cfg, bundle, out))  # fmt: skip
        for s in cfg.eval.seeds:
            self._stage(f"sasrec_s{s}", "run", {**base, "model": "sasrec", "sasrec": cfg.sasrec.model_dump(), "run_seed": s}, up,
                        partial(self._sasrec_fn, bundle, s))  # fmt: skip

    def _sasrec_fn(self, bundle: stages.DataBundle, seed: int, out: Path) -> dict[str, Any]:
        return stages.stage_sasrec(self.cfg, bundle, seed, out)

    def generative(
        self,
        cfg: Config,
        data: StageResult,
        embed: StageResult,
        sid: StageResult,
        label: str,
        seed: int,
    ) -> StageResult:
        """One generative run (a seed of a variant)."""
        bundle = stages.load_data(data.path, cfg.eval.split)
        config = {"llm": cfg.llm.hash_view(), "sid": cfg.sid.model_dump(), "eval": cfg.eval.hash_view(),
                  "split": cfg.eval.split, "model": "generative", "run_seed": seed, "seed": cfg.seed}  # fmt: skip
        up = {"data": data.hash, "embed": embed.hash, "sid": sid.hash}
        r = self._stage(label, "run", config, up,
                        lambda out: stages.stage_generative(cfg, bundle, embed.path, sid.path, data.path, self.tracker, seed, out))  # fmt: skip
        stages.torch_cleanup()
        return r

    def run(self, ablations: bool = False, lora: bool = False) -> dict[str, StageResult]:
        """Run data -> embed -> sid -> baselines -> generative (+ ablations)."""
        cfg = self.cfg
        with self.tracker.run(f"pipeline-{cfg.profile}"):
            data = self.data()
            embed = self.embed(data)
            self.baselines(data)
            sid_main = self.sid(cfg, data, embed, "sid_rqvae")
            gen_seeds = cfg.eval.generative_seeds or cfg.eval.seeds
            for s in gen_seeds:
                self.generative(cfg, data, embed, sid_main, f"gen_rqvae_s{s}", s)
            if ablations:
                s0 = gen_seeds[0]
                for m in ("rkmeans", "random"):
                    c = variant(cfg, [f"sid.method={m}"])
                    sid_m = self.sid(c, data, embed, f"sid_{m}")
                    self.generative(c, data, embed, sid_m, f"gen_{m}_s{s0}", s0)
                self.generative(
                    variant(cfg, ["llm.phase1=false"]),
                    data,
                    embed,
                    sid_main,
                    f"gen_rqvae_nophase1_s{s0}",
                    s0,
                )
                self.generative(
                    variant(cfg, ["llm.include_titles_in_history=true"]),
                    data,
                    embed,
                    sid_main,
                    f"gen_rqvae_titles_s{s0}",
                    s0,
                )
                if lora:
                    self.generative(
                        variant(cfg, ["llm.lora=true", "llm.lr=2e-4"]),
                        data,
                        embed,
                        sid_main,
                        f"gen_rqvae_lora_s{s0}",
                        s0,
                    )
        return self.runs


def finish(p: Pipeline, group: str, judge: bool = True, package: bool = True) -> dict[str, Any]:
    """Judge -> report -> package, after :meth:`Pipeline.run` has populated ``p.runs``."""
    from semrec.eval.report import build_report
    from semrec.package import package_model

    cfg = p.cfg
    data = p.runs["data"]
    bundle = stages.load_data(data.path, cfg.eval.split)
    model_runs = {k: v.path for k, v in p.runs.items() if v.path.parent.name == "run"}
    judge_res: dict[str, Any] | None = None
    if judge:
        jr = p._stage(
            "judge", "judge", {"judge": cfg.judge.model_dump(), "eval": cfg.eval.hash_view(), "seed": cfg.seed},
            {k: v.hash for k, v in p.runs.items() if v.path.parent.name == "run" and not k.startswith(("gen_rk", "gen_ra"))} | {"data": data.hash},
            lambda out: stages.stage_judge(cfg, bundle, model_runs, out, Path(cfg.artifacts_dir) / "cache"),
        )  # fmt: skip
        judge_res = json.loads((jr.path / "judge.json").read_text())
    _, test = stages.eval_sets(cfg, bundle)
    sid_dirs = {k.removeprefix("sid_"): v.path for k, v in p.runs.items() if k.startswith("sid_")}
    result = build_report(
        cfg,
        test,
        model_runs,
        sid_dirs,
        judge_res,
        Path(cfg.reports_dir) / group,
        p.tracker.run_url(),
    )
    if package:
        s0 = (cfg.eval.generative_seeds or cfg.eval.seeds)[0]
        gen, sid, emb = p.runs[f"gen_rqvae_s{s0}"], p.runs["sid_rqvae"], p.runs["embed"]
        p._stage(
            "package", "model", {"cfg": cfg.model_dump() | {"eval": cfg.eval.hash_view(), "llm": cfg.llm.hash_view()}},
            {"gen": gen.hash, "sid": sid.hash, "embed": emb.hash, "data": data.hash},
            lambda out: package_model(cfg, gen.path, sid.path, emb.path, data.path, out),
        )  # fmt: skip
    return result

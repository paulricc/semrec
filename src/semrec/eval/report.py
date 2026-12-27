"""``semrec report``: results.md + results.json from the stored ranked lists.

Every number is recomputed from the saved ranked lists with the shared protocol, so the
report cannot drift from what models actually returned.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from semrec.artifacts.manifest import Manifest, git_sha, package_versions
from semrec.config.schema import Config
from semrec.eval.bootstrap import bootstrap_indices, mean_ci, paired_bootstrap
from semrec.eval.protocol import EvalSet, result_from_ranked
from semrec.utils.device import describe_hardware

_SEED = re.compile(r"_s(\d+)$")
_NAMES = {
    "popularity": "Popularity", "ease": "EASE", "sasrec": "SASRec",
    "gen_rqvae": "Generative (RQ-VAE SID)", "gen_rkmeans": "Generative (residual k-means SID)",
    "gen_random": "Generative (random SID)", "gen_rqvae_nophase1": "Generative (no Phase 1)",
    "gen_rqvae_titles": "Generative (titles in history)", "gen_rqvae_lora": "Generative (LoRA)",
}  # fmt: skip
_MAIN = ["popularity", "ease", "sasrec", "gen_rqvae"]
_ABL = [
    "gen_rqvae",
    "gen_rkmeans",
    "gen_random",
    "gen_rqvae_nophase1",
    "gen_rqvae_titles",
    "gen_rqvae_lora",
]
_ACC = ["recall@10", "recall@50", "ndcg@10", "ndcg@50", "mrr"]


def split_label(label: str) -> tuple[str, int | None]:
    """``gen_rqvae_s1`` -> (``gen_rqvae``, 1)."""
    m = _SEED.search(label)
    return (label[: m.start()], int(m.group(1))) if m else (label, None)


def group_runs(runs: dict[str, Path]) -> dict[str, dict[int, Path]]:
    """base model name -> {seed: dir}. Seedless models use seed 0."""
    out: dict[str, dict[int, Path]] = {}
    for label, p in runs.items():
        base, seed = split_label(label)
        if (p / "ranked_test.npy").exists():
            out.setdefault(base, {})[seed or 0] = p
    return out


def _fmt(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}"


def build_report(
    cfg: Config,
    es: EvalSet,
    runs: dict[str, Path],
    sid_dirs: dict[str, Path],
    judge: dict[str, Any] | None,
    out_dir: Path,
    mlflow_url: str | None = None,
) -> dict[str, Any]:
    """Compute everything, write ``results.json`` and ``results.md``, return the dict."""
    groups = group_runs(runs)
    idx = bootstrap_indices(len(es.targets), cfg.eval.bootstrap_resamples, cfg.seed)
    res: dict[str, Any] = {
        "n_eval_users": len(es.targets),
        "n_items": es.n_items,
        "split": cfg.eval.split,
        "models": {},
    }
    per_model: dict[str, Any] = {}
    for base, seeds in groups.items():
        first = seeds[min(seeds)]
        meta = json.loads((first / "meta.json").read_text())
        results = {
            s: result_from_ranked(
                base,
                np.load(p / "ranked_test.npy"),
                es,
                float(json.loads((p / "meta.json").read_text()).get("invalid_rate_constrained", 0.0)),
            )
            for s, p in seeds.items()
        }
        r0 = results[min(results)]
        ci = {m: mean_ci(r0.per_user[m], idx) for m in _ACC if m in r0.per_user}
        seed_means = {m: [float(r.per_user[m].mean()) for r in results.values()] for m in _ACC if m in r0.per_user}
        slices = {name: {"n": int(mask.sum()), "ndcg@10": mean_ci(r0.per_user["ndcg@10"][mask], bootstrap_indices(int(mask.sum()), 300, cfg.seed)).mean if mask.sum() else float("nan"),
                         "recall@10": float(r0.per_user["recall@10"][mask].mean()) if mask.sum() else float("nan")}
                  for name, mask in es.slices.items()}  # fmt: skip
        entry = {
            "n_seeds": len(results), "runs": {str(s): p.name for s, p in seeds.items()}, "ci_seed0": {m: [c.mean, c.lo, c.hi] for m, c in ci.items()},
            "seed_mean": {m: float(np.mean(v)) for m, v in seed_means.items()},
            "seed_std": {m: float(np.std(v, ddof=1)) if len(v) > 1 else None for m, v in seed_means.items()},
            "beyond": r0.beyond, "slices": slices, "meta": {k: v for k, v in meta.items() if k not in ("val_grid",)},
        }  # fmt: skip
        per_model[base] = entry
        res["models"][base] = entry
        res.setdefault("_per_user", {})[base] = r0.per_user
    pu = res.pop("_per_user")
    # --- paired test: main generative vs best baseline by NDCG@10 (seed 0)
    paired = None
    if "gen_rqvae" in per_model:
        baselines = [b for b in ("popularity", "ease", "sasrec") if b in per_model]
        best = max(baselines, key=lambda b: per_model[b]["seed_mean"]["ndcg@10"])
        pr = paired_bootstrap(pu["gen_rqvae"]["ndcg@10"], pu[best]["ndcg@10"], idx)
        paired = {"vs": best, "diff": pr.diff, "lo": pr.lo, "hi": pr.hi, "p_value": pr.p_value}
        res["paired_test_ndcg@10"] = paired
    res["sid_quality"] = {k: json.loads((p / "sid_metrics.json").read_text()) for k, p in sid_dirs.items()}
    res["env"] = {
        "git_sha": git_sha(),
        "config": cfg.model_dump(),
        "hardware": describe_hardware(),
        "packages": package_versions(),
    }
    if judge:
        res["judge"] = judge
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (out_dir / "results.md").write_text(render_markdown(cfg, res, mlflow_url))
    return res


def _row(name: str, e: dict[str, Any]) -> str:
    cells = [
        f"{_fmt(e['ci_seed0'][m][0])} [{_fmt(e['ci_seed0'][m][1])}, {_fmt(e['ci_seed0'][m][2])}]"
        for m in _ACC
        if m in e["ci_seed0"]
    ]
    return f"| {_NAMES.get(name, name)} | " + " | ".join(cells) + " |"


def _verdicts(res: dict[str, Any]) -> list[str]:
    """Plain-language comparison of the main generative model vs each baseline, per metric."""
    out: list[str] = []
    m = res["models"]
    if "gen_rqvae" not in m:
        return out
    g = m["gen_rqvae"]
    for b in ("popularity", "ease", "sasrec"):
        if b not in m:
            continue
        wins: list[str] = []
        losses: list[str] = []
        for met in _ACC:
            gv, bv = g["seed_mean"][met], m[b]["seed_mean"][met]
            (wins if gv > bv else losses).append(f"{met} ({gv:.4f} vs {bv:.4f})")
        out.append(
            f"- vs **{_NAMES[b]}**: generative is higher on {', '.join(wins) or 'no metric'}; lower on {', '.join(losses) or 'no metric'}."
        )
    p = res.get("paired_test_ndcg@10")
    if p:
        sig = "significant" if p["p_value"] < 0.05 else "not significant"
        out.append(
            f"- Paired bootstrap on NDCG@10 vs best baseline (**{_NAMES[p['vs']]}**): diff {p['diff']:+.4f} (95% CI [{p['lo']:+.4f}, {p['hi']:+.4f}]), p = {p['p_value']:.3f} -> {sig}."
        )
    return out


def render_markdown(cfg: Config, res: dict[str, Any], mlflow_url: str | None) -> str:
    """Human-readable report."""
    m = res["models"]
    L: list[str] = [f"# Results ({cfg.profile} profile, {cfg.data.name}, split={res['split']})", ""]
    L += [
        f"Evaluated on **{res['n_eval_users']:,}** users over a catalog of **{res['n_items']:,}** items. Full ranking, no sampled negatives; history items excluded for every model. "
        f"Cells show the mean and 95% user-level bootstrap CI ({cfg.eval.bootstrap_resamples} resamples).",
        "",
    ]
    if mlflow_url:
        L += [f"MLflow: `{mlflow_url}`", ""]
    L += [
        "## Main results",
        "",
        "| Model | Recall@10 | Recall@50 | NDCG@10 | NDCG@50 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    L += [_row(b, m[b]) for b in _MAIN if b in m]
    multi = [b for b in _MAIN if b in m and m[b]["n_seeds"] > 1]
    if multi:
        L += [
            "",
            "### Seed variability (mean ± std over seeds)",
            "",
            "| Model | seeds | Recall@10 | NDCG@10 | NDCG@50 |",
            "|---|---|---|---|---|",
        ]
        for b in multi:
            e = m[b]
            L.append(
                f"| {_NAMES[b]} | {e['n_seeds']} | "
                + " | ".join(
                    f"{e['seed_mean'][k]:.4f} ± {e['seed_std'][k]:.4f}" for k in ("recall@10", "ndcg@10", "ndcg@50")
                )
                + " |"
            )
    L += ["", "### How the generative model compares", ""] + _verdicts(res)
    L += [
        "",
        "## Beyond accuracy (top-10)",
        "",
        "| Model | Catalog coverage | Avg. popularity of recs | Gini of exposure |",
        "|---|---|---|---|",
    ]
    for b in _MAIN + _ABL[1:]:
        if b in m:
            be = m[b]["beyond"]
            L.append(f"| {_NAMES[b]} | {be['coverage@10']:.3f} | {be['avg_pop@10']:.1f} | {be['gini@10']:.3f} |")
    L += ["", "## Slices (NDCG@10)", ""]
    names = list(next(iter(m.values()))["slices"]) if m else []
    L += [
        "| Model | " + " | ".join(f"{s} (n={next(iter(m.values()))['slices'][s]['n']})" for s in names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for b in _MAIN:
        if b in m:
            L.append(f"| {_NAMES[b]} | " + " | ".join(_fmt(m[b]["slices"][s]["ndcg@10"]) for s in names) + " |")
    abl = [b for b in _ABL if b in m]
    if len(abl) > 1:
        L += [
            "",
            "## Ablations (generative model)",
            "",
            "| Variant | seeds | Recall@10 | NDCG@10 | NDCG@50 | Coverage@10 | Unconstrained invalid rate |",
            "|---|---|---|---|---|---|---|",
        ]
        for b in abl:
            e = m[b]
            mt = e["meta"]
            L.append(
                f"| {_NAMES[b]} | {e['n_seeds']} | {e['seed_mean']['recall@10']:.4f} | {e['seed_mean']['ndcg@10']:.4f} | {e['seed_mean']['ndcg@50']:.4f} | {e['beyond']['coverage@10']:.3f} | {mt.get('invalid_rate_unconstrained', float('nan')):.3f} |"
            )
        L += [
            "",
            "*Ablations use a single seed; differences smaller than the seed-to-seed std in the table above are not evidence of an effect.*",
        ]
    L += ["", "## Semantic ID quality", ""]
    sq = res["sid_quality"]
    if sq:
        keys = [
            "utilization_l1",
            "utilization_l2",
            "utilization_l3",
            "perplexity_l1",
            "perplexity_l2",
            "perplexity_l3",
            "collision_rate_before_dedup",
            "max_collision_group",
            "recon_mse",
            "coherence_same_prefix1",
            "coherence_same_prefix2",
            "coherence_random_pairs",
        ]
        L += ["| Metric | " + " | ".join(sq) + " |", "|---|" + "---|" * len(sq)]
        for k in keys:
            L.append(f"| {k} | " + " | ".join(_fmt(v[k], 3) if k in v else "n/a" for v in sq.values()) + " |")
    L += [
        "",
        "## Latency and decoding",
        "",
        "| Model | batch | p50 ms/req | p95 ms/req | req/s |",
        "|---|---|---|---|---|",
    ]
    for b in ("sasrec", "gen_rqvae"):
        lat = m.get(b, {}).get("meta", {}).get("latency")
        if lat:
            for bs, v in lat.items():
                if bs.startswith("bs"):
                    L.append(
                        f"| {_NAMES[b]} | {bs[2:]} | {v['p50_ms']:.1f} | {v['p95_ms']:.1f} | {v['throughput_rps']:.1f} |"
                    )
    g = m.get("gen_rqvae", {}).get("meta", {})
    if g:
        L += [
            "",
            f"Invalid outputs, constrained decoding: **{g.get('invalid_rate_constrained', 0):.4f}**. Unconstrained decoding (diagnostic, 60 users): **{g.get('invalid_rate_unconstrained', float('nan')):.3f}**. "
            f"Lists shorter than K after dropping seen items: {g.get('short_list_rate', 0):.3f}.",
            f"Peak accelerator memory in training: {max(g.get('phase1_peak_mem_mb', 0), g.get('phase2_peak_mem_mb', 0)):.0f} MB; throughput: {g.get('phase2_tokens_per_sec', 0):.0f} tokens/s.",
            f"Hardware: {res['env']['hardware']}",
        ]
    if "judge" in res:
        L += ["", "## LLM-as-judge evaluation", "", res["judge"].get("markdown", "")]
    L += [
        "",
        "## Environment",
        "",
        f"- git SHA: `{res['env']['git_sha']}`",
        f"- profile: `{cfg.profile}`, seed {cfg.seed}",
        f"- packages: {res['env']['packages']}",
        "",
    ]
    return "\n".join(L)


__all__ = ["Manifest", "build_report", "group_runs", "render_markdown", "split_label"]

"""Before/after comparison of generative runs that were evaluated on different numbers of users.

The user cap is a seeded draw, so a run on all users also covers those of a capped run. Both are
scored on the users they share, which is the only like-for-like comparison.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from semrec.artifacts.manifest import Manifest
from semrec.eval.bootstrap import bootstrap_indices, paired_bootstrap
from semrec.eval.metrics import per_user_metrics
from semrec.eval.protocol import EvalSet, build_eval_set


def load_run(run: Path, data_dir: Path) -> tuple[EvalSet, np.ndarray]:
    """The test set a finished run was evaluated on (rebuilt from its manifest) and its lists."""
    cfg = Manifest.read(run).config
    ev, split = cfg["eval"], cfg["split"]
    train = pl.read_parquet(data_dir / f"{split}_train.parquet")
    n_items = pl.read_parquet(data_dir / "items.parquet").height
    pop = np.bincount(train["item_id"].to_numpy(), minlength=n_items)
    test = pl.read_parquet(data_dir / f"{split}_test.parquet")
    es = build_eval_set(test, n_items, pop, ev["ks"], ev["max_users"], cfg["seed"])
    ranked = np.load(run / "ranked_test.npy")
    if len(ranked) != len(es.targets):
        raise ValueError(f"{run} holds {len(ranked)} lists, its manifest implies {len(es.targets)}")
    return es, ranked


def before_after(before: list[Path], after: Path, ease: Path, data_dir: Path, resamples: int = 1000) -> str:
    """Markdown: ``after`` against the mean of the ``before`` seeds, plus the go/no-go validation score.

    ``ease`` must be a run whose validation users are those of ``after`` (``llm.val_users``).
    """
    es, ranked = load_run(after, data_dir)
    old = [load_run(p, data_dir) for p in before]
    users = old[0][0].user_ids
    rows = np.searchsorted(es.user_ids, users)
    if not np.array_equal(es.user_ids[np.minimum(rows, len(es.user_ids) - 1)], users):
        raise ValueError("the new run does not cover the users of the old ones")
    new_pu = per_user_metrics(ranked[rows], es.targets[rows], es.ks)
    old_pu = [per_user_metrics(r, o.targets, o.ks) for o, r in old]
    idx = bootstrap_indices(len(users), resamples, 0)
    ease_val = max(json.loads((ease / "meta.json").read_text())["val_grid"].values())
    new_val = json.loads((after / "meta.json").read_text())["best_val_ndcg@10"]
    lines = [
        f"**Validation NDCG@10** (decides whether to go on): EASE {ease_val:.4f}, new run {new_val:.4f}.",
        "",
        f"**Test, on the {len(users)} users of the first experiment**",
        "",
        f"| Metric | Before (mean of {len(old)} runs) | New run | Difference (95% CI) |",
        "|---|---|---|---|",
    ]
    for m in new_pu:
        b = np.mean([p[m] for p in old_pu], axis=0)
        d = paired_bootstrap(new_pu[m], b, idx)
        lines.append(f"| {m} | {b.mean():.4f} | {new_pu[m].mean():.4f} | {d.diff:+.4f} [{d.lo:+.4f}, {d.hi:+.4f}] |")
    distinct = [len(np.unique(r[:, :10][r[:, :10] >= 0])) for r in [ranked[rows], *(r for _, r in old)]]
    lines.append(f"| different movies in all top 10s | {np.mean(distinct[1:]):.0f} | {distinct[0]} | |")
    return "\n".join(lines)

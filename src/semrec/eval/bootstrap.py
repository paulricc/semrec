"""User-level bootstrap confidence intervals and paired significance tests (§9.3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CI:
    """Mean with a percentile confidence interval."""

    mean: float
    lo: float
    hi: float

    def fmt(self, digits: int = 4) -> str:
        """``0.1234 [0.1100, 0.1370]``."""
        return f"{self.mean:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


def bootstrap_indices(n: int, resamples: int, seed: int) -> np.ndarray:
    """(resamples, n) user indices drawn with replacement; shared across models for pairing."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(resamples, n))


def mean_ci(values: np.ndarray, idx: np.ndarray, alpha: float = 0.05) -> CI:
    """Percentile CI of the mean using precomputed bootstrap indices."""
    if len(values) == 0:
        return CI(float("nan"), float("nan"), float("nan"))
    boots = values[idx].mean(axis=1)
    return CI(
        float(values.mean()),
        float(np.quantile(boots, alpha / 2)),
        float(np.quantile(boots, 1 - alpha / 2)),
    )


@dataclass(frozen=True)
class PairedResult:
    """Paired bootstrap comparison of model A minus model B."""

    diff: float
    lo: float
    hi: float
    p_value: float


def paired_bootstrap(a: np.ndarray, b: np.ndarray, idx: np.ndarray, alpha: float = 0.05) -> PairedResult:
    """Two-sided paired bootstrap on per-user differences (same resampled users for both).

    The p-value is the bootstrap probability mass on the opposite side of zero, doubled, with
    a +1 smoothing so it is never exactly 0.
    """
    d = a - b
    boots = d[idx].mean(axis=1)
    r = len(boots)
    p_le = (np.sum(boots <= 0) + 1) / (r + 1)
    p_ge = (np.sum(boots >= 0) + 1) / (r + 1)
    return PairedResult(
        float(d.mean()),
        float(np.quantile(boots, alpha / 2)),
        float(np.quantile(boots, 1 - alpha / 2)),
        float(min(1.0, 2 * min(p_le, p_ge))),
    )

"""Small torch k-means shared by residual k-means and RQ-VAE initialisation."""

from __future__ import annotations

import torch


def kmeans(x: torch.Tensor, k: int, iters: int, gen: torch.Generator) -> torch.Tensor:
    """Lloyd's algorithm with random-sample init and empty-cluster reseeding.

    Returns (k, d) centroids. If there are fewer than ``k`` points, points are sampled with
    replacement plus small noise so the codebook still has ``k`` distinct rows.
    """
    n = x.shape[0]
    if n >= k:
        c = x[torch.randperm(n, generator=gen)[:k]].clone()
    else:
        c = x[torch.randint(0, n, (k,), generator=gen)].clone()
        c += 1e-3 * torch.randn(c.shape, generator=gen)
    for _ in range(iters):
        assign = torch.cdist(x, c).argmin(dim=1)
        for j in range(k):
            m = assign == j
            if m.any():
                c[j] = x[m].mean(dim=0)
            else:
                c[j] = x[torch.randint(0, n, (1,), generator=gen)].squeeze(0)
    return c

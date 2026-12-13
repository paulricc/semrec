"""Residual k-means: the non-neural SID ablation with the same L and K as RQ-VAE."""

from __future__ import annotations

import numpy as np
import torch

from semrec.sid.kmeans import kmeans


def fit_rkmeans(emb: np.ndarray, levels: int, k: int, iters: int, seed: int) -> tuple[np.ndarray, dict[str, float]]:
    """Return (n_items, levels) codes and reconstruction MSE of the summed centroids."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(emb).float()
    resid = x.clone()
    codes = []
    for _ in range(levels):
        c = kmeans(resid, k, iters, gen)
        idx = torch.cdist(resid, c).argmin(dim=1)
        codes.append(idx)
        resid = resid - c[idx]
    recon_mse = float((resid**2).mean())
    return torch.stack(codes, dim=1).numpy().astype(np.int64), {"recon_mse": recon_mse}

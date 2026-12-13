"""RQ-VAE (Zeghidour et al. 2021; used for generative retrieval in TIGER, Rajput et al. 2023).

Encoder MLP -> L residual quantisation levels (codebook size K) -> decoder MLP. Loss is
reconstruction MSE + codebook loss + beta * commitment loss, with a straight-through
estimator. Dead codes are handled by k-means initialisation on the first batch and by
reseeding codes unused for ``dead_code_steps`` steps.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from semrec.config.schema import SIDConfig
from semrec.sid.kmeans import kmeans
from semrec.utils.logging import get_logger

log = get_logger(__name__)


def _mlp(dims: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class RQVAE(nn.Module):
    """Residual-quantised autoencoder over item embeddings."""

    last_used: torch.Tensor
    initialised: torch.Tensor

    def __init__(self, in_dim: int, cfg: SIDConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = _mlp([in_dim, *cfg.hidden_dims, cfg.latent_dim])
        self.decoder = _mlp([cfg.latent_dim, *reversed(cfg.hidden_dims), in_dim])
        self.codebooks = nn.Parameter(torch.randn(cfg.levels, cfg.codebook_size, cfg.latent_dim) * 0.1)
        self.register_buffer("last_used", torch.zeros(cfg.levels, cfg.codebook_size, dtype=torch.long))
        self.register_buffer("initialised", torch.tensor(False))

    @torch.no_grad()
    def init_codebooks(self, z: torch.Tensor, gen: torch.Generator) -> None:
        """k-means on the first batch's residuals, level by level."""
        resid = z.clone()
        for lvl in range(self.cfg.levels):
            c = kmeans(resid, self.cfg.codebook_size, self.cfg.kmeans_iters, gen)
            self.codebooks.data[lvl] = c
            resid = resid - c[torch.cdist(resid, c).argmin(dim=1)]
        self.initialised.fill_(True)

    def quantize(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Return (z_q, codebook+commit loss, codes (B, L), per-level residual inputs)."""
        resid = z
        zq = torch.zeros_like(z)
        loss = z.new_zeros(())
        codes, resids = [], []
        for lvl in range(self.cfg.levels):
            cb = self.codebooks[lvl]
            idx = torch.cdist(resid.detach(), cb).argmin(dim=1)
            q = cb[idx]
            loss = (
                loss
                + nn.functional.mse_loss(q, resid.detach())
                + self.cfg.beta * nn.functional.mse_loss(resid, q.detach())
            )
            resids.append(resid.detach())
            codes.append(idx)
            zq = zq + q
            resid = resid - q.detach()
        return zq, loss, torch.stack(codes, dim=1), resids

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Return (reconstruction, total quantiser loss, codes, residuals)."""
        z = self.encoder(x)
        zq, qloss, codes, resids = self.quantize(z)
        z_st = z + (zq - z).detach()  # straight-through
        return self.decoder(z_st), qloss, codes, resids

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic codes (B, L) for embeddings ``x``."""
        return self.quantize(self.encoder(x))[2]


def train_rqvae(emb: np.ndarray, cfg: SIDConfig, seed: int) -> tuple[np.ndarray, dict[str, float]]:
    """Train and return (n_items, L) codes plus reconstruction MSE."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(emb).float()
    model = RQVAE(x.shape[1], cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    n = x.shape[0]
    step = 0
    reseeded = 0
    for epoch in range(cfg.epochs):
        perm = torch.randperm(n, generator=gen)
        for b in range(0, n, cfg.batch_size):
            batch = x[perm[b : b + cfg.batch_size]]
            if not bool(model.initialised):
                with torch.no_grad():
                    model.init_codebooks(model.encoder(batch), gen)
            recon, qloss, codes, resids = model(batch)
            loss = nn.functional.mse_loss(recon, batch) + qloss
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            with torch.no_grad():
                for lvl in range(cfg.levels):
                    model.last_used[lvl, codes[:, lvl].unique()] = step
                dead = (step - model.last_used) > cfg.dead_code_steps
                for lvl, code in dead.nonzero().tolist():
                    src = resids[lvl][int(torch.randint(0, len(batch), (1,), generator=gen))]
                    model.codebooks.data[lvl, code] = src + 1e-3 * torch.randn_like(src)
                    model.last_used[lvl, code] = step
                    reseeded += 1
        if epoch % 50 == 0 or epoch == cfg.epochs - 1:
            log.info("rqvae_epoch", epoch=epoch, loss=float(loss))
    model.eval()
    with torch.no_grad():
        codes_all = model.encode(x)
        z = model.encoder(x)
        recon_mse = float(nn.functional.mse_loss(model.decoder(model.quantize(z)[0]), x))
    return codes_all.numpy().astype(np.int64), {
        "recon_mse": recon_mse,
        "codes_reseeded": float(reseeded),
    }

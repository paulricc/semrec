"""SASRec (Kang & McAuley, 2018) with full-softmax training and early stopping.

Full softmax over the catalog is used (catalogs here are <= tens of thousands of items),
which avoids the sampling bias that sampled softmax would need a log-Q correction for.
"""

from __future__ import annotations

import copy

import numpy as np
import polars as pl
import torch
from torch import nn

from semrec.config.schema import SASRecConfig
from semrec.eval.metrics import topk_from_scores
from semrec.eval.protocol import EvalSet, evaluate
from semrec.utils.device import pick_device
from semrec.utils.logging import get_logger
from semrec.utils.seed import seed_everything

log = get_logger(__name__)


class SASRecNet(nn.Module):
    """Causal transformer over item embeddings; item 0 is padding, items are shifted by +1."""

    def __init__(self, n_items: int, cfg: SASRecConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.item_emb = nn.Embedding(n_items + 1, cfg.hidden, padding_idx=0)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.hidden)
        layer = nn.TransformerEncoderLayer(
            cfg.hidden, cfg.heads, cfg.hidden * 4, cfg.dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.hidden)
        self.drop = nn.Dropout(cfg.dropout)
        with torch.no_grad():
            for emb in (self.item_emb, self.pos_emb):
                emb.weight.normal_(0.0, cfg.init_std)
            self.item_emb.weight[0].zero_()

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """(B, L) item ids (0 = pad, left padded) -> (B, L, H) hidden states."""
        _, length = seq.shape
        pos = torch.arange(length, device=seq.device)
        x = self.drop(self.item_emb(seq) * self.cfg.hidden**0.5 + self.pos_emb(pos))
        h = self.encoder(x, mask=self._attention_mask(seq))
        return torch.as_tensor(self.norm(h))

    def _attention_mask(self, seq: torch.Tensor) -> torch.Tensor:
        """(B * heads, L, L) mask, True = blocked: future positions and padding keys.

        Every position may attend to itself, so no row is fully blocked: a fully blocked row
        yields NaN, which spreads to real positions through the following layers.
        """
        length = seq.shape[1]
        ones = torch.ones(length, length, dtype=torch.bool, device=seq.device)
        blocked = torch.triu(ones, 1) | (seq == 0)[:, None, :]
        blocked &= ~torch.eye(length, dtype=torch.bool, device=seq.device)
        return blocked.repeat_interleave(self.cfg.heads, dim=0)

    def item_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Dot product with item embeddings (padding row dropped): (..., n_items)."""
        return h @ self.item_emb.weight[1:].T


def _left_pad(seqs: list[list[int]], length: int) -> np.ndarray:
    out = np.zeros((len(seqs), length), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[-length:]
        if s:
            out[i, -len(s) :] = np.asarray(s) + 1
    return out


class SASRec:
    """Trainable recommender wrapper."""

    name = "sasrec"

    def __init__(self, n_items: int, cfg: SASRecConfig, seed: int = 0, device: str = "auto") -> None:
        self.n_items, self.cfg, self.seed = n_items, cfg, seed
        self.device = pick_device(device)
        seed_everything(seed)
        self.net = SASRecNet(n_items, cfg).to(self.device)

    def fit(self, train: pl.DataFrame, val_set: EvalSet | None = None) -> dict[str, float]:
        """Train with Adam; keep the best epoch by validation NDCG@10 (early stopping)."""
        seqs = [
            list(s)
            for s in train.sort(["user_id", "timestamp", "item_id"])
            .group_by("user_id", maintain_order=True)
            .agg(pl.col("item_id"))["item_id"]
            .to_list()
            if len(s) >= 2
        ]
        rng = np.random.default_rng(self.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        best, best_state, bad = -1.0, copy.deepcopy(self.net.state_dict()), 0
        length = self.cfg.max_len
        for epoch in range(self.cfg.epochs):
            self.net.train()
            order = rng.permutation(len(seqs))
            total = 0.0
            for b in range(0, len(order), self.cfg.batch_size):
                batch = []
                for i in order[b : b + self.cfg.batch_size]:
                    s = seqs[i]
                    start = int(rng.integers(0, max(1, len(s) - length)))  # random window
                    batch.append(s[start : start + length + 1])
                x = torch.from_numpy(_left_pad([s[:-1] for s in batch], length)).to(self.device)
                y = torch.from_numpy(_left_pad([s[1:] for s in batch], length)).to(self.device)
                logits = self.net.item_logits(self.net(x))
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, self.n_items), (y - 1).reshape(-1), ignore_index=-1
                )
                opt.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                total += loss.item()
            if val_set is not None:
                ndcg = float(evaluate(self, val_set).per_user["ndcg@10"].mean())
                log.info("sasrec_epoch", epoch=epoch, loss=total, val_ndcg10=ndcg)
                if ndcg > best:
                    best, bad = ndcg, 0
                    best_state = copy.deepcopy(self.net.state_dict())
                else:
                    bad += 1
                    if bad >= self.cfg.patience:
                        break
        if val_set is not None:
            self.net.load_state_dict(best_state)
        return {"val_ndcg@10": best, "epochs_run": float(epoch + 1)}

    @torch.no_grad()
    def scores(self, histories: list[list[int]]) -> np.ndarray:
        """Full-catalog next-item scores with history masked to -inf."""
        self.net.eval()
        out = []
        for b in range(0, len(histories), 256):
            chunk = histories[b : b + 256]
            x = torch.from_numpy(_left_pad(chunk, self.cfg.max_len)).to(self.device)
            logits = self.net.item_logits(self.net(x)[:, -1])
            out.append(logits.float().cpu().numpy())
        s = np.concatenate(out) if out else np.zeros((0, self.n_items), dtype=np.float32)
        for i, h in enumerate(histories):
            s[i, h] = -np.inf
        return s

    def recommend(self, histories: list[list[int]], k: int) -> np.ndarray:
        """Top-k unseen items."""
        return topk_from_scores(self.scores(histories), k)

    def state(self) -> dict[str, torch.Tensor]:
        """CPU copy of weights."""
        return {k: v.cpu() for k, v in self.net.state_dict().items()}

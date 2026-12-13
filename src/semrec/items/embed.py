"""Item embeddings: sentence-transformers in production, a hashing embedder offline."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from semrec.config.schema import ItemsConfig
from semrec.utils.device import pick_device
from semrec.utils.logging import get_logger

log = get_logger(__name__)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation (zero rows stay zero)."""
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.asarray(x / np.maximum(n, 1e-12))


def hash_embed(texts: list[str], dim: int) -> np.ndarray:
    """Bag-of-hashed-tokens embedding. Deterministic, dependency-free, no network.

    Used for tests and the smoke profile; it preserves lexical overlap (shared genres/tags),
    which is what the synthetic data's latent clusters are expressed through.
    """
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
            out[i, h % dim] += 1.0 if (h >> 32) & 1 else -1.0
    return l2_normalize(out)


def cache_key(model: str, template: str, texts: list[str]) -> str:
    """Hash of (model name, text template, item table) as required by §7.2."""
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(template.encode())
    for t in texts:
        h.update(t.encode())
    return h.hexdigest()[:16]


def embed_items(texts: list[str], cfg: ItemsConfig, cache_dir: Path | None = None) -> np.ndarray:
    """Embed item texts (L2-normalised), using an on-disk cache keyed by content hash."""
    key = cache_key(f"{cfg.embed_backend}:{cfg.embed_model}:{cfg.hash_dim}", cfg.template, texts)
    cache = None if cache_dir is None else cache_dir / f"emb_{key}.npy"
    if cache is not None and cache.exists():
        log.info("embeddings_cache_hit", key=key)
        return np.asarray(np.load(cache))
    if cfg.embed_backend == "hash":
        emb = hash_embed(texts, cfg.hash_dim)
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(cfg.embed_model, device=str(pick_device()))
        emb = l2_normalize(
            model.encode(texts, batch_size=cfg.batch_size, show_progress_bar=False, convert_to_numpy=True)
        ).astype(np.float32)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)
    return emb

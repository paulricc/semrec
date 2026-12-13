import numpy as np
import polars as pl
import pytest

from semrec.config.schema import SIDConfig
from semrec.sid.dedup import dedup_codes
from semrec.sid.metrics import level_stats, semantic_coherence
from semrec.sid.random_ids import random_codes
from semrec.sid.rkmeans import fit_rkmeans
from semrec.sid.rqvae import RQVAE, train_rqvae
from semrec.sid.trie import SIDTrie


def _emb(n: int = 120, d: int = 16, clusters: int = 4) -> np.ndarray:
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(clusters, d))
    x = centers[np.arange(n) % clusters] + 0.4 * rng.normal(size=(n, d))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_rqvae_shapes_range_and_dedup_unique() -> None:
    cfg = SIDConfig(levels=3, codebook_size=8, hidden_dims=[32], latent_dim=8, epochs=80, batch_size=32)
    emb = _emb()
    codes, info = train_rqvae(emb, cfg, seed=0)
    assert codes.shape == (120, 3) and codes.min() >= 0 and codes.max() < 8
    assert info["recon_mse"] < 1.0
    full, stats = dedup_codes(codes, 8)
    assert full.shape == (120, 4)
    assert len({tuple(r) for r in full.tolist()}) == 120
    assert stats["max_collision_group"] >= 1


def test_rqvae_forward_shapes_and_deterministic() -> None:
    cfg = SIDConfig(levels=2, codebook_size=4, hidden_dims=[16], latent_dim=4, epochs=3, batch_size=16)
    m = RQVAE(16, cfg)
    import torch

    recon, loss, codes, resids = m(torch.randn(10, 16))
    assert recon.shape == (10, 16) and codes.shape == (10, 2) and len(resids) == 2 and loss.ndim == 0
    c1, _ = train_rqvae(_emb(), cfg, 3)
    c2, _ = train_rqvae(_emb(), cfg, 3)
    assert np.array_equal(c1, c2)


def test_dedup_fails_loudly_when_group_exceeds_k() -> None:
    codes = np.zeros((10, 3), dtype=np.int64)
    with pytest.raises(ValueError, match="exceeds codebook size"):
        dedup_codes(codes, codebook_size=4)


def test_rkmeans_and_random() -> None:
    codes, info = fit_rkmeans(_emb(), 3, 4, 10, 0)
    assert codes.shape == (120, 3) and info["recon_mse"] >= 0
    r = random_codes(50, 3, 8, 0)
    assert r.shape == (50, 3) and np.array_equal(r, random_codes(50, 3, 8, 0))


def test_level_stats_and_coherence_beats_random() -> None:
    codes = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 10)
    s = level_stats(codes, 4)
    assert s["utilization_l1"] == 0.5 and abs(s["perplexity_l1"] - 2.0) < 1e-6
    genres = [["a"], ["a"], ["b"], ["b"]] * 10
    coh = semantic_coherence(codes[:, :1].copy(), genres, 0, n_pairs=500, prefix_len=1)
    assert coh["coherence_same_prefix1"] > coh["coherence_random_pairs"]
    assert pl.DataFrame({"x": [1]}).height == 1


def test_trie_reachability() -> None:
    seqs = [(1, 2, 3, 9), (1, 2, 4, 9), (1, 5, 3, 9), (7, 2, 3, 9)]
    t = SIDTrie(seqs)
    assert t.allowed_next([]) == [1, 7]
    assert t.allowed_next([1, 2]) == [3, 4]
    assert t.allowed_next([2]) == [] and t.allowed_next([1, 2, 3, 9]) == []
    assert sorted(t.sequences()) == sorted(seqs) and len(t) == 4
    assert all(t.contains(s) for s in seqs) and not t.contains((1, 2))
    # walking only allowed tokens from the root always ends in a valid sequence
    path: list[int] = []
    while nxt := t.allowed_next(path):
        path.append(nxt[0])
    assert t.contains(path)

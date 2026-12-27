"""Serving-side recommender: loads a packaged model dir, never touches training artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl
import torch

from semrec.models.generative.datasets import ItemCatalog
from semrec.models.generative.decode import GenerativeRecommender
from semrec.models.generative.tokenizer_ext import make_vocab
from semrec.serve.schemas import ItemResponse
from semrec.utils.device import pick_device


class ServingRecommender(Protocol):
    """What the API needs. The tests inject a fake implementing this."""

    model_version: str

    def warmup(self) -> None: ...
    def known_item(self, raw_id: int) -> bool: ...
    def known_user_history(self, user_id: str) -> list[int] | None: ...
    def recommend(
        self, history_raw: list[int], k: int, exclude_seen: bool
    ) -> list[tuple[int, str, float, list[int]]]: ...
    def popular(self, k: int, exclude_raw: set[int]) -> list[tuple[int, str, float, list[int]]]: ...
    def item(self, raw_id: int) -> ItemResponse | None: ...
    def search(self, query: str, limit: int) -> list[tuple[int, str]]: ...


class PackagedRecommender:
    """Real implementation over ``artifacts/model/<hash>/``."""

    def __init__(self, model_dir: Path, device: str | None = None) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.dir = model_dir
        meta = json.loads((model_dir / "meta.json").read_text())
        self.meta = meta
        self.model_version = f"{meta['sid_method']}-{model_dir.name}"
        tok = AutoTokenizer.from_pretrained(model_dir / "hf")
        dev = pick_device(device or os.environ.get("SEMREC_DEVICE", "auto"))
        model = AutoModelForCausalLM.from_pretrained(model_dir / "hf").to(dev).eval()
        codes = np.load(model_dir / "sid_codes.npy")
        items = pl.read_parquet(model_dir / "items.parquet").sort("item_id")
        self.items = items
        texts = json.loads((model_dir / "item_texts.json").read_text())
        catalog = ItemCatalog(codes, texts, items["title"].to_list(), items["year"].to_list())
        vocab = make_vocab(tok, meta["levels"], meta["codebook_size"], meta["max_dedup"])
        self.gen = GenerativeRecommender(
            model,
            tok,
            vocab,
            catalog,
            dev,
            meta["max_prompt_items"],
            meta["with_titles"],
            meta["extra_beams"],
            1,
            continue_history=meta.get("loss_on_history", False),
        )
        self.codes = codes
        self.raw_to_idx = {int(r): int(i) for i, r in zip(items["item_id"], items["raw_item_id"], strict=True)}
        self.idx_to_raw = {i: r for r, i in self.raw_to_idx.items()}
        self.titles = items["title"].to_list()
        uh = pl.read_parquet(model_dir / "user_histories.parquet")
        self.users = {str(u): list(h) for u, h in zip(uh["raw_user_id"], uh["history"].to_list(), strict=True)}
        self.pop = json.loads((model_dir / "popularity.json").read_text())

    def warmup(self) -> None:
        """One inference so the first user request does not pay compilation/allocator costs."""
        self.gen.recommend([[0]], 5)

    def known_item(self, raw_id: int) -> bool:
        """Is ``raw_id`` in the catalog?"""
        return raw_id in self.raw_to_idx

    def known_user_history(self, user_id: str) -> list[int] | None:
        """Raw item ids of a known (pseudonymous) user's history, else None."""
        h = self.users.get(user_id)
        return None if h is None else [self.idx_to_raw[i] for i in h]

    def _pack(self, idx: int, score: float) -> tuple[int, str, float, list[int]]:
        return self.idx_to_raw[idx], self.titles[idx], score, self.codes[idx].tolist()

    def recommend(self, history_raw: list[int], k: int, exclude_seen: bool) -> list[tuple[int, str, float, list[int]]]:
        """Constrained beam search; scores are sequence log-probabilities."""
        hist = [self.raw_to_idx[i] for i in history_raw]
        items, scores, _ = self.gen.recommend_scored([hist], k, constrained=True, exclude_seen=exclude_seen)
        return [self._pack(int(i), float(s)) for i, s in zip(items[0], scores[0], strict=True) if i >= 0]

    def popular(self, k: int, exclude_raw: set[int]) -> list[tuple[int, str, float, list[int]]]:
        """Popularity fallback, packaged like model output."""
        from semrec.serve.fallback import PopularityFallback

        ex = {self.raw_to_idx[i] for i in exclude_raw if i in self.raw_to_idx}
        return [self._pack(i, s) for i, s in PopularityFallback(self.pop).top(k, ex)]

    def item(self, raw_id: int) -> ItemResponse | None:
        """Catalog lookup."""
        i = self.raw_to_idx.get(raw_id)
        if i is None:
            return None
        row = self.items.row(i, named=True)
        return ItemResponse(
            item_id=raw_id,
            title=row["title"],
            year=row["year"],
            genres=list(row["genres"]),
            sid=self.codes[i].tolist(),
        )

    def search(self, query: str, limit: int) -> list[tuple[int, str]]:
        """Case-insensitive title substring search (for the demo)."""
        q = query.lower().strip()
        hits = [(self.idx_to_raw[i], t) for i, t in enumerate(self.titles) if q in t.lower()]
        return hits[:limit]


def torch_threads() -> int:
    """Configured torch intra-op threads (informational)."""
    return torch.get_num_threads()

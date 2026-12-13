"""Training examples for the two phases. The loss mask covers target tokens only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
import torch

from semrec.models.generative import prompts as P
from semrec.models.generative.tokenizer_ext import SIDVocab


@dataclass(frozen=True)
class Example:
    """A prompt/target text pair. ``target`` is what the loss is computed on."""

    prompt: str
    target: str


class ItemCatalog:
    """Everything the prompt builders need about items, indexed by contiguous item id."""

    def __init__(self, sids: np.ndarray, texts: list[str], titles: list[str], years: list[int | None]) -> None:
        self.sids = sids
        self.texts = texts
        self.titles = titles
        self.years = years

    @property
    def n_items(self) -> int:
        """Catalog size."""
        return len(self.titles)


def phase1_examples(cat: ItemCatalog, ratio_title2sid: float, epochs: float, seed: int) -> list[Example]:
    """Alignment tasks, mixed per item by ``ratio_title2sid`` (title->SID vs SID->title)."""
    rng = np.random.default_rng(seed)
    out: list[Example] = []
    n_passes = int(np.ceil(epochs))
    for p in range(n_passes):
        order = rng.permutation(cat.n_items)
        if p == n_passes - 1 and epochs < n_passes:
            order = order[: int(len(order) * (epochs - (n_passes - 1)))]
        for i in order.tolist():
            sid = cat.sids[i].tolist()
            if rng.random() < ratio_title2sid:
                out.append(Example(P.title_to_sid_prompt(cat.texts[i]), P.sid_target(sid)))
            else:
                out.append(Example(P.sid_to_title_prompt(sid), P.title_target(cat.titles[i], cat.years[i])))
    return out


def user_sequences(train: pl.DataFrame) -> dict[int, list[int]]:
    """user -> chronologically ordered training items."""
    g = train.sort(["user_id", "timestamp", "item_id"]).group_by("user_id", maintain_order=True).agg(pl.col("item_id"))
    return {int(u): list(s) for u, s in zip(g["user_id"], g["item_id"].to_list(), strict=True)}


def history_example(
    cat: ItemCatalog, history: list[int], target: int | None, max_items: int, with_titles: bool
) -> Example:
    """One next-item example (target None builds an inference prompt)."""
    h = history[-max_items:]
    prompt = P.history_prompt([cat.sids[i].tolist() for i in h], [cat.titles[i] for i in h] if with_titles else None)
    return Example(prompt, "" if target is None else P.sid_target(cat.sids[target].tolist()))


def phase2_examples(
    cat: ItemCatalog,
    seqs: dict[int, list[int]],
    max_per_user: int,
    max_items: int,
    with_titles: bool,
    seed: int,
) -> list[Example]:
    """Sliding-window next-item examples: each prefix (length >= 1) predicts the next item.

    Positions are sampled per user (seeded) and capped at ``max_per_user``.
    """
    rng = np.random.default_rng(seed)
    out: list[Example] = []
    for u in sorted(seqs):
        s = seqs[u]
        positions = np.arange(1, len(s))
        if len(positions) > max_per_user:
            positions = np.sort(rng.choice(positions, size=max_per_user, replace=False))
        out.extend(history_example(cat, s[:t], s[t], max_items, with_titles) for t in positions.tolist())
    return out


class Collator:
    """Tokenise prompt and target separately so the loss mask is exact, then right-pad.

    Target = target tokens + EOS. Prompt labels are -100.
    """

    def __init__(self, tok: Any, vocab: SIDVocab, max_len: int = 1024) -> None:
        self.tok, self.vocab, self.max_len = tok, vocab, max_len
        self.pad_id = tok.pad_token_id

    def __call__(self, batch: list[Example]) -> dict[str, torch.Tensor]:
        ids_list, labels_list = [], []
        for ex in batch:
            p = self.tok(ex.prompt, add_special_tokens=False)["input_ids"]
            t = self.tok(ex.target, add_special_tokens=False)["input_ids"] + [self.vocab.eos_id]
            p = p[-(self.max_len - len(t)) :]  # keep the most recent history if too long
            ids_list.append(p + t)
            labels_list.append([-100] * len(p) + t)
        width = max(len(x) for x in ids_list)
        width = -(-width // 16) * 16  # bucket widths: fewer distinct shapes -> less allocator fragmentation
        ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        # Left padding: targets always sit at the right edge, so the LM head only has to be
        # evaluated on the last few positions (see ``target_loss``), a large memory/time saving
        # when the vocabulary is 50k+ and prompts are ~100 tokens.
        for i, (a, b) in enumerate(zip(ids_list, labels_list, strict=True)):
            n = len(a)
            ids[i, width - n :] = torch.tensor(a)
            labels[i, width - n :] = torch.tensor(b)
            mask[i, width - n :] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}

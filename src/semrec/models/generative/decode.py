"""Constrained beam search over the SID trie.

A ``prefix_allowed_tokens_fn`` backed by :class:`SIDTrie` guarantees that every generated
sequence is a real item's SID, so the invalid-output rate is 0 by construction. The
unconstrained rate is measured separately as a diagnostic.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from semrec.eval.metrics import PAD
from semrec.models.generative.datasets import ItemCatalog, history_example
from semrec.models.generative.prompts import history_sequence_prompt
from semrec.models.generative.tokenizer_ext import SIDVocab
from semrec.sid.trie import SIDTrie
from semrec.utils.device import use_autocast
from semrec.utils.logging import get_logger

log = get_logger(__name__)


def build_trie(catalog: ItemCatalog, vocab: SIDVocab, tok: Any, eos: bool = True) -> SIDTrie:
    """Trie over ``<sid> a b c d </sid>`` (+ ``<eos>``) for every item in the catalog."""
    return SIDTrie(vocab.sid_to_ids(s.tolist(), tok) + [vocab.eos_id] * eos for s in catalog.sids)


class GenerativeRecommender:
    """Wraps (model, tokenizer, SIDs) as a protocol-compliant recommender."""

    def __init__(
        self,
        model: Any,
        tok: Any,
        vocab: SIDVocab,
        catalog: ItemCatalog,
        device: torch.device,
        max_prompt_items: int,
        with_titles: bool,
        extra_beams: int,
        batch_size: int,
        name: str = "generative",
        amp: bool = False,
        continue_history: bool = False,
    ) -> None:
        """``continue_history`` is for models trained with ``loss_on_history``: the next SID follows
        the history directly and ``</sid>`` ends it, because such a model never learned an EOS."""
        self.model, self.tok, self.vocab, self.catalog = model, tok, vocab, catalog
        self.device = device
        self.max_prompt_items = max_prompt_items
        self.with_titles = with_titles
        self.extra_beams = extra_beams
        self.batch_size = batch_size
        self.name = name
        self.amp = use_autocast(amp, device)
        self.continue_history = continue_history
        self.end_id = vocab.close_id if continue_history else vocab.eos_id
        self.trie = build_trie(catalog, vocab, tok, eos=not continue_history)
        self.gen_len = vocab.levels + 3 + (not continue_history)  # <sid> + (levels + dedup) codes + </sid> (+ eos)
        self.code_to_item = {tuple(s.tolist()): i for i, s in enumerate(catalog.sids)}
        self.last_stats: dict[str, float] = {}

    def _prompts(self, histories: list[list[int]]) -> list[str]:
        if self.continue_history:
            return [
                history_sequence_prompt([self.catalog.sids[i].tolist() for i in h[-self.max_prompt_items :]])
                for h in histories
            ]
        return [
            history_example(self.catalog, h, None, self.max_prompt_items, self.with_titles).prompt for h in histories
        ]

    def _encode(self, prompts: list[str]) -> dict[str, torch.Tensor]:
        self.tok.padding_side = "left"
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        return {k: v.to(self.device) for k, v in enc.items()}

    def _prefill(self, enc: dict[str, torch.Tensor], num_beams: int) -> Any:
        """Key/value cache of all prompt tokens but the last, computed once and copied to every beam.

        ``generate`` would push the same prompt through the model once per beam (80 times for a
        top-50 list), which is most of the work when prompts are ~300 tokens and outputs are 7.
        """
        mask = enc["attention_mask"][:, :-1]
        pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
        out = self.model(
            input_ids=enc["input_ids"][:, :-1], attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1
        )
        out.past_key_values.batch_repeat_interleave(num_beams)
        return out.past_key_values

    @torch.no_grad()
    def _generate(self, prompts: list[str], num_beams: int, constrained: bool) -> tuple[np.ndarray, np.ndarray]:
        """Return generated ids (B, nb, T) and scores (B, nb) for one batch of prompts."""
        enc = self._encode(prompts)
        plen = enc["input_ids"].shape[1]
        eos = self.end_id

        def allowed(_batch: int, ids: torch.Tensor) -> list[int]:
            nxt = self.trie.allowed_next(ids[plen:].tolist())
            return nxt or [eos]  # complete sequence: only EOS may follow

        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            out = self.model.generate(
                **enc,
                past_key_values=self._prefill(enc, num_beams),
                max_new_tokens=self.gen_len,
                num_beams=num_beams,
                num_return_sequences=num_beams,
                do_sample=False,
                early_stopping=True,
                length_penalty=0.0,
                prefix_allowed_tokens_fn=allowed if constrained else None,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=eos,
            )
        seqs = out.sequences[:, plen:].cpu().numpy().reshape(len(prompts), num_beams, -1)
        scores = out.sequences_scores.float().cpu().numpy().reshape(len(prompts), num_beams)
        return seqs, scores

    def _to_items(self, seq: np.ndarray) -> int | None:
        ids = [int(t) for t in seq if int(t) != self.tok.pad_token_id or int(t) == self.vocab.eos_id]
        codes = self.vocab.ids_to_sid(ids)
        return None if codes is None else self.code_to_item.get(tuple(codes))

    def recommend_scored(
        self,
        histories: list[list[int]],
        k: int,
        constrained: bool = True,
        exclude_seen: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (items (n,k), scores (n,k), invalid_rate). Seen items are dropped, then top-k."""
        n_beams = k + self.extra_beams
        items = np.full((len(histories), k), PAD, dtype=np.int64)
        scores = np.full((len(histories), k), -np.inf, dtype=np.float64)
        invalid = total = 0
        for b in range(0, len(histories), self.batch_size):
            chunk = histories[b : b + self.batch_size]
            seqs, sc = self._generate(self._prompts(chunk), n_beams, constrained)
            for i, hist in enumerate(chunk):
                seen, taken = (set(hist) if exclude_seen else set()), 0
                done: set[int] = set()
                for beam in np.argsort(-sc[i], kind="stable"):
                    total += 1
                    it = self._to_items(seqs[i, beam])
                    if it is None:
                        invalid += 1
                        continue
                    if it in seen or it in done or taken >= k:
                        continue
                    items[b + i, taken] = it
                    scores[b + i, taken] = sc[i, beam]
                    done.add(it)
                    taken += 1
        return items, scores, invalid / max(total, 1)

    def recommend(self, histories: list[list[int]], k: int) -> np.ndarray:
        """Protocol entry point: constrained decoding, exclude seen items."""
        items, _, inv = self.recommend_scored(histories, k, constrained=True)
        self.last_stats = {"invalid_rate_constrained": inv}
        return items

    def unconstrained_invalid_rate(self, histories: list[list[int]], beams: int = 10) -> float:
        """Diagnostic: fraction of free-decoded beams that are not a valid catalog SID."""
        invalid = total = 0
        for b in range(0, len(histories), self.batch_size):
            seqs, _ = self._generate(self._prompts(histories[b : b + self.batch_size]), beams, constrained=False)
            for row in seqs.reshape(-1, seqs.shape[-1]):
                total += 1
                invalid += self._to_items(row) is None
        return invalid / max(total, 1)

"""Vocabulary extension: one new token per (level, code) plus ``<sid>``/``</sid>`` delimiters.

See ``docs/adr/0002-new-token-init.md`` for why new rows start at the mean of the existing
embeddings plus noise at the same scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

SID_OPEN = "<sid>"
SID_CLOSE = "</sid>"
LEVEL_LETTERS = "abcdefgh"


def level_token(level: int, code: int) -> str:
    """Token string for a code at a 0-based level, e.g. ``<a_12>``."""
    return f"<{LEVEL_LETTERS[level]}_{code}>"


def sid_token_strings(levels: int, codebook_size: int, max_dedup: int) -> list[str]:
    """All new token strings: L levels x K codes, the dedup level, and the two delimiters."""
    toks = [level_token(lvl, c) for lvl in range(levels) for c in range(codebook_size)]
    toks += [level_token(levels, c) for c in range(max_dedup + 1)]
    return [SID_OPEN, SID_CLOSE, *toks]


def sid_to_string(sid: list[int] | np.ndarray) -> str:
    """``[12, 7, 200, 0]`` -> ``<sid><a_12><b_7><c_200><d_0></sid>``."""
    return SID_OPEN + "".join(level_token(i, int(c)) for i, c in enumerate(sid)) + SID_CLOSE


@dataclass
class SIDVocab:
    """Token-id view of the SID vocabulary for a specific tokenizer."""

    levels: int
    codebook_size: int
    max_dedup: int
    open_id: int
    close_id: int
    eos_id: int
    token_to_code: dict[int, tuple[int, int]]

    def sid_to_ids(self, sid: list[int] | np.ndarray, tok: Any) -> list[int]:
        """Token ids for ``<sid>...</sid>`` (no EOS)."""
        ids = [self.open_id]
        ids += [tok.convert_tokens_to_ids(level_token(i, int(c))) for i, c in enumerate(sid)]
        ids.append(self.close_id)
        return ids

    def ids_to_sid(self, ids: list[int]) -> list[int] | None:
        """Parse ``[<sid>, a, b, c, d, </sid>, (eos)]`` back to codes; None if malformed."""
        if not ids or ids[0] != self.open_id:
            return None
        codes: list[int] = []
        for lvl, tid in enumerate(ids[1 : 1 + self.levels + 1]):
            got = self.token_to_code.get(tid)
            if got is None or got[0] != lvl:
                return None
            codes.append(got[1])
        if len(codes) != self.levels + 1:
            return None
        rest = ids[1 + self.levels + 1 :]
        if not rest or rest[0] != self.close_id:
            return None
        return codes


def make_vocab(tok: Any, levels: int, codebook_size: int, max_dedup: int) -> SIDVocab:
    """Build the id mapping after tokens have been added to ``tok``."""
    t2c: dict[int, tuple[int, int]] = {}
    for lvl in range(levels):
        for c in range(codebook_size):
            t2c[tok.convert_tokens_to_ids(level_token(lvl, c))] = (lvl, c)
    for c in range(max_dedup + 1):
        t2c[tok.convert_tokens_to_ids(level_token(levels, c))] = (levels, c)
    return SIDVocab(
        levels, codebook_size, max_dedup,
        tok.convert_tokens_to_ids(SID_OPEN), tok.convert_tokens_to_ids(SID_CLOSE),
        tok.eos_token_id, t2c,
    )  # fmt: skip


@torch.no_grad()
def init_new_embeddings(model: Any, old_vocab: int, seed: int, noise: float = 1.0) -> None:
    """Set new rows to mean(old rows) + N(0, noise * std(old rows)).

    The mean and scale keep new tokens inside the existing embedding cloud; the noise has to
    be as large as the spread between existing rows, or short runs never tell the new tokens
    apart. Applied to the input
    embedding and, when untied, to ``lm_head``.
    """
    gen = torch.Generator().manual_seed(seed)
    for emb in {id(m): m for m in (model.get_input_embeddings(), model.get_output_embeddings()) if m}.values():
        w = emb.weight
        old = w[:old_vocab].float()
        mean, std = old.mean(dim=0), old.std()
        n_new = w.shape[0] - old_vocab
        rows = mean + noise * std * torch.randn((n_new, w.shape[1]), generator=gen)
        w[old_vocab:] = rows.to(w.dtype).to(w.device)


def extend_tokenizer_and_model(
    tok: Any, model: Any, levels: int, codebook_size: int, max_dedup: int, seed: int
) -> SIDVocab:
    """Add SID tokens, resize embeddings, initialise new rows, return the id view."""
    old_vocab = len(tok)
    tok.add_special_tokens({"additional_special_tokens": sid_token_strings(levels, codebook_size, max_dedup)})
    model.resize_token_embeddings(len(tok), mean_resizing=False)
    init_new_embeddings(model, old_vocab, seed)
    return make_vocab(tok, levels, codebook_size, max_dedup)

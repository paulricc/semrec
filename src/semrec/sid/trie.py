"""Prefix trie over valid SID token sequences, used for constrained decoding (§7.6)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any


class SIDTrie:
    """Trie of token-id sequences. ``allowed_next(prefix)`` lists tokens that keep the prefix valid."""

    def __init__(self, sequences: Iterable[Sequence[int]] = ()) -> None:
        self._root: dict[int, Any] = {}
        self._n = 0
        for s in sequences:
            self.add(s)

    def add(self, seq: Sequence[int]) -> None:
        """Insert one full valid sequence."""
        node = self._root
        for tok in seq:
            node = node.setdefault(int(tok), {})
        self._n += 1

    def __len__(self) -> int:
        return self._n

    def _walk(self, prefix: Sequence[int]) -> dict[int, Any] | None:
        node: dict[int, Any] | None = self._root
        for tok in prefix:
            if node is None:
                return None
            node = node.get(int(tok))
        return node

    def allowed_next(self, prefix: Sequence[int]) -> list[int]:
        """Tokens that can follow ``prefix``; empty if the prefix is invalid or complete."""
        node = self._walk(prefix)
        return [] if node is None else sorted(node)

    def contains(self, seq: Sequence[int]) -> bool:
        """True iff ``seq`` is a complete valid sequence."""
        node = self._walk(seq)
        return node is not None and len(node) == 0

    def sequences(self) -> list[tuple[int, ...]]:
        """Enumerate all complete sequences (used by tests to prove every item is reachable)."""
        out: list[tuple[int, ...]] = []

        def rec(node: dict[int, Any], path: tuple[int, ...]) -> None:
            if not node:
                out.append(path)
                return
            for tok in sorted(node):
                rec(node[tok], (*path, tok))

        rec(self._root, ())
        return out

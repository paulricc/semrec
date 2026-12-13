# 0005. Serving: constrained beam search with popularity fallback

- Status: accepted
- Date: 2026-12-13

## Context
Free-form generation can emit token sequences that are not any item's SID. Serving must never
return an item that does not exist, and must degrade predictably under load or failure.

## Decision
Decode with beam search constrained by a prefix trie over all valid SID token sequences
(`prefix_allowed_tokens_fn`), `num_beams = k + extra` (default extra = 20), score = sum of
token log-probabilities (`length_penalty = 0`; all valid sequences have equal length). Items
the user has already seen are dropped after decoding, then top-k is taken. The API wraps
generation in a timeout and falls back to popularity on timeout, error, unknown user, or empty
history, and reports `fallback_used`.

## Alternatives
- *Free decoding + post-hoc filtering*: wastes beams on invalid outputs (measured as the
  unconstrained invalid rate).
- *Retrieve with embeddings, rerank with the LM*: a different system; out of scope.
- *vLLM serving*: faster, listed as an extension; the trie callback is the integration point.

## Consequences
Beam search over a Python trie callback is the latency bottleneck on CPU. Seen-item removal can
leave fewer than k items when many beams are already-seen; the short-list rate is reported, and
`extra_beams` is the lever. A timed-out generation keeps running in its worker thread until it
finishes (documented limitation; a production deployment would add cancellation or a process pool).

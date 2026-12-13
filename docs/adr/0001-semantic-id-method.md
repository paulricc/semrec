# 0001. Semantic IDs from an RQ-VAE (with residual k-means and random controls)

- Status: accepted
- Date: 2026-12-13

## Context
A generative recommender needs each item to be a short sequence of discrete tokens. The
sequence structure decides what the LLM can generalise from: items that share a prefix
should be similar in content, so that "close" mistakes are cheap and cold items inherit
structure from their neighbours.

## Decision
Use a 3-level RQ-VAE over L2-normalised sentence embeddings of item *content* (title, year,
genres, tags), codebook size K per level, plus a 4th disambiguation code for collisions
(TIGER-style). Dead codes are handled by k-means initialisation on the first batch and by
reseeding codes unused for N steps. The run fails loudly if a collision group exceeds K.
Two controls share the same interface and vocabulary: residual k-means (non-neural) and
random unique codes. Random is the key control: if it matches RQ-VAE, the semantic
structure is not what helps.

## Alternatives
- *Plain item IDs as tokens*: no content generalisation and a vocabulary as large as the catalog.
- *Product quantisation / hierarchical k-means*: similar in spirit, but residual quantisation
  gives a coarse-to-fine order that matches left-to-right decoding.
- *Collaborative-signal codes* (from interaction embeddings): rejected for v1 because the
  leakage rule forbids interaction statistics in item content (see ADR 0003).

## Consequences
Codes are only as good as the text embedding. K is a hyperparameter: the spec default is 256;
the laptop-scale dev profile uses 64 because there are only ~7k items and a 256-way
codebook would be underutilised. Utilisation, perplexity, collision rate and genre coherence
are reported for every method so a collapsed codebook is visible.

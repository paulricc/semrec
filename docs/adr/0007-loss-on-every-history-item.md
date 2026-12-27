# 0007. Predict every item of the history, not a few sampled ones

- Status: accepted for the `dev_history` profile; `dev` and `full` keep sampled examples
- Date: 2026-12-27

## Context
In the finished `dev` experiment the generative model lost to SASRec and EASE, and its lists were
close to a popularity list (99 distinct movies in the top 10s of 300 users, against 468 for SASRec).
Phase 2 had sampled 4 positions per user and passed over them once: 8,000 targets out of 312,000.
SASRec predicts the next item at every position and had made more than 30 passes.

## Decision
`llm.loss_on_history` cuts every history into windows of `max_prompt_items + 1` items and puts the loss
on every item but the first. A pass covers all 312,000 targets for about twice the tokens of the
8,000 separate examples, because one window shares its context between 50 targets.

The next SID then has to follow the history directly, so this mode has its own prompt without
`Next item:`, and decoding stops at `</sid>` instead of an end-of-text token the model never saw.

The field is off by default and left out of the stage hash when off. The finished runs keep their
hashes, and no version bump is needed because their logic did not change.

## Evidence before spending GPU time
A 2-layer transformer trained from scratch on a CPU, on the real `dev` data, without Phase 1, one seed.
NDCG@10 on the 300 validation users, where EASE scores 0.0476:

| Phase 2 | Targets | NDCG@10 | Distinct movies in the top 10s |
|---|---|---|---|
| sampled, 1 pass | 8,000 | 0.0149 | 21 |
| every item, passes 1 to 4 | 312,000 per pass | 0.0259, 0.0358, 0.0481, 0.0523 | 657 |

With each user given another user's list, hits in the top 10 fall from 8.0% to 2.7%, so the lists
depend on the history. This is a pilot on validation data, not a result for SmolLM2-135M.

## Alternatives
- *Raise `max_examples_per_user`*: no code change, but 40 examples per user cost 9 times the tokens for
  a quarter of the targets.
- *Bigger base model*: SASRec wins with about 0.6M parameters, so size is not the first limit.

## Consequences
- Users count in proportion to their history length, unlike before and unlike SASRec.
- Items at the start of a window have little context. Long histories are cut at a different random
  offset in each pass to spread this out.
- Titles in the history are not supported in this mode.
- Decoding computes the prompt once and shares it between beams. The results are the same (tested
  against scoring every item directly); without it, testing 2,000 users with 50-item prompts would
  cost more GPU time than the training.

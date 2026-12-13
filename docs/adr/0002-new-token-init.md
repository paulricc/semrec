# 0002. Initialising new SID token embeddings to mean + noise

- Status: accepted
- Date: 2026-12-13

## Context
Extending the vocabulary adds rows to the input embedding (and the output head when it is not
tied). `resize_token_embeddings` leaves them at an arbitrary default, which can put new tokens
far from the existing embedding cloud and produce large, noisy logits in the first steps.

## Decision
Initialise each new row to the mean of the existing embedding rows plus Gaussian noise with
standard deviation `0.02 x std(existing rows)`. The mean keeps new tokens in-distribution;
the noise breaks the symmetry so tokens can differentiate. Applied to the input embedding and,
if untied, to `lm_head`. Phase 1 (alignment) then teaches the rows what they mean.

## Alternatives
- *Random normal*: simple, but the scale is unrelated to the pretrained embedding scale.
- *Initialise from the embeddings of descriptive words*: attractive but arbitrary for
  abstract codes, and it couples results to a tokenizer.
- *Copy the embedding of a related existing token*: no principled mapping exists.

## Consequences
Every new token starts almost identical, so Phase 1 is not optional in spirit: without it the
model must learn token identity from next-item loss alone. The "no Phase 1" ablation measures
this. With LoRA, embeddings and `lm_head` must be fully trainable (`modules_to_save`), which is
enforced by a test.

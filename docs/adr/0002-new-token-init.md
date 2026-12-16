# 0002. Initialising new SID token embeddings to mean + scaled noise

- Status: accepted
- Date: 2026-12-13

## Context
Extending the vocabulary adds rows to the input embedding (and the output head when it is not
tied). `resize_token_embeddings` leaves them at an arbitrary default, which can put new tokens
far from the existing embedding cloud and produce large, noisy logits in the first steps.

## Decision
Initialise each new row to the mean of the existing embedding rows plus Gaussian noise with
standard deviation `1.0 x std(existing rows)`, so new tokens are as far apart from each other
as existing tokens are. Applied to the input embedding and, if untied, to `lm_head`.

The first version used `0.02 x std`. On the MovieLens dev run the SID rows were then still
nearly identical after training (spread 0.004 against 0.10 for text tokens), the code
positions scored close to `ln(K)`, and the loss did not change when a user's history was
swapped for another user's: the model was ignoring its input.

## Alternatives
- *Random normal*: simple, but the scale is unrelated to the pretrained embedding scale.
- *Initialise from the embeddings of descriptive words*: attractive but arbitrary for
  abstract codes, and it couples results to a tokenizer.
- *Copy the embedding of a related existing token*: no principled mapping exists.

## Consequences
Early logits over the new tokens are noisier than with a near-identical start. With LoRA,
embeddings and `lm_head` must be fully trainable (`modules_to_save`), which is enforced by a
test. After training, check that the loss on code positions depends on the history before
reading the recommendation metrics.

# 0003. Split protocol, leakage rules and what "test" means

- Status: accepted
- Date: 2026-12-13

## Context
Sequential recommendation results depend heavily on splits. Leakage (a target or later item
inside a training example) inflates every number and is the most common error in this field.

## Decision
Two splits are produced: leave-last-out (primary, comparable with the literature) and global
temporal (robustness). In both, history is truncated to the last `max_history` items and
(user, item) pairs are deduplicated keeping the earliest timestamp, so a target never appears
in its own history. Item content used for embeddings and SIDs contains no interaction
statistics. Hyperparameters (EASE lambda, SASRec early stopping, generative checkpoint choice)
use validation only; test ranked lists are produced once per hashed configuration by an
idempotent stage. Models are trained on the *training* interactions only (validation targets
are not folded back in), which slightly understates every model equally.

## Alternatives
- *Retrain on train+val for test*: standard practice but doubles cost and makes hash-cached
  results harder to audit.
- *Leave-one-out only*: leaves the global-time leakage (using the future to predict the past)
  untested.

## Consequences
The global temporal split on a *user subsample* leaves few users with a target after the late
cutoffs (see the data card), so it is a robustness check with wide intervals, not a headline
number. Property tests (hypothesis) enforce the leakage rules on random interaction tables.

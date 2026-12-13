# Evaluation

## Protocol
- **Full ranking over the whole catalog.** Every model scores or generates against all items;
  there are no sampled negatives. Sampled metrics can change the ranking of models relative to
  exact metrics (Krichene & Rendle, KDD 2020), so they are not used.
- **History excluded for every model.** Items in the user's (truncated) history are removed from
  every model's candidates. The protocol raises if a model returns one.
- **Identical inputs.** All models see the same users (a seeded cap, `eval.max_users`), the same
  histories (last `max_history` items) and the same targets.
- **One held-out item per user.** With a single relevant item, Recall@k equals HitRate@k;
  NDCG@k is `1/log2(rank+2)` inside the top k; MRR is truncated at the list length (K = 50).

## Metrics
Accuracy: Recall@{10, 50}, NDCG@{10, 50}, MRR. Beyond accuracy (top 10): catalog coverage,
mean training popularity of recommended items, Gini index of recommendation exposure.
Systems: p50/p95 latency per request at batch size 1 and the configured batch size, throughput,
with the hardware recorded.

## Uncertainty
- **95% CIs** are percentile intervals from a user-level bootstrap (1,000 resamples by default);
  the same resampled users are reused for every model so comparisons are paired.
- **Seeds.** The main model and SASRec run with 3 seeds; the seed table shows mean ± std. When
  seed-to-seed spread is as large as a gap between models, there is no gap.
- **Paired bootstrap** on per-user NDCG@10 compares the main model with the best baseline.
- Ablations use one seed. Treat differences within the seed std of the main model as noise.

## Slices
- *cold target*: the target has at most 5 training interactions.
- *head / tail*: target in the top 20% of items by training popularity vs the rest.
- *short / long history*: at most 5 items vs more.

Read slices as "where does the model win or lose", not as separate headline numbers: small
slices have wide intervals (the `n` is printed in each column header).

## Generative-specific diagnostics
- *Invalid-output rate under constrained decoding* must be 0. The unconstrained rate is
  reported as a diagnostic of how much the trie is doing.
- *Short-list rate*: lists with fewer than K items after dropping seen items (the lever is
  `llm.extra_beams`). Short lists lower Recall@50 and are visible rather than hidden.

## LLM-as-judge
Offline metrics reward recovering one held-out item. The judge evaluates the *rest of the list*.
See ADR 0006 for the design. In short:

- Judge sees content only (titles, years, genres); the held-out target and interaction counts
  are hidden.
- Pointwise 1-5 scores for relevance, diversity and overall, with bootstrap CIs.
- Pairwise comparisons in both orders. A system wins a user only if the verdict survives the
  swap; otherwise the user counts 0.5. **Position consistency** is reported next to every
  win rate: a low value means the judge is mostly reacting to position.
- A **random-item control** list shows whether the judge can tell good lists from junk.
- **Rank agreement** (Kendall tau) between the judge's system ranking and NDCG@10.
- Optional **human calibration**: pass `judge.human_labels` (CSV) to compute agreement
  (Cohen's kappa). No human labels ship with this repo, so no calibration claim is made.

Judge scores are an instrument reading, not ground truth. Always read them with the judge name,
parse-failure count and control results.

## Reading the report honestly
`results.md` includes a generated verdict per baseline ("higher on X, lower on Y") so wins and
losses are stated mechanically, not selectively. If the generative model loses to SASRec or
EASE on a metric, the report says so.

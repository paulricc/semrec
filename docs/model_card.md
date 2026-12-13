# Model card: semrec generative recommender

*Hand-written sections are marked **[manual]**; numeric tables are copied from
`reports/<group>/results.md` produced by `semrec report` (see `reports/examples/`).*

## Model details **[manual]**
- **Type:** decoder-only LM with an extended vocabulary that generates the Semantic ID of the next
  item. Two-phase full fine-tune (Phase 1: title <-> SID alignment; Phase 2: next-item prediction).
- **Base models:** `HuggingFaceTB/SmolLM2-135M` (dev profile, Apache-2.0) and `Qwen/Qwen3-0.6B`
  (full profile, Apache-2.0). Item text encoder: `BAAI/bge-small-en-v1.5` (MIT).
- **Semantic IDs:** 3-level RQ-VAE (+1 disambiguation code), built from item *content* only.
- **Decoding:** beam search constrained by a prefix trie, so outputs are always valid catalog items.
- **License of this code:** MIT. The MovieLens data and any derived weights stay subject to the
  GroupLens terms (research use, no redistribution).

## Intended use **[manual]**
Research and demonstration of generative retrieval for personalisation, and as a reference for
evaluation hygiene (full ranking, bootstrap CIs, seeds, strong baselines).

Not intended for: production recommendations to real users, ranking people, or any decision with
material consequences. The model was trained on a public movie-rating dataset and has not been
validated on any other domain.

## Training data
MovieLens-32M, ratings treated as implicit interactions, 5-core filtered, seeded user subsample.
See `docs/data_card.md` and the generated card in `artifacts/data/<hash>/data_card.md`.

## Metrics, slices and comparison
<!-- METRICS:START -->
*Inserted from the final report.*
<!-- METRICS:END -->

## Popularity bias **[manual]**
Measured, not assumed: catalog coverage@10, average training popularity of recommended items and
the Gini index of exposure are reported for every model next to the tail-item slice. Read them
before deploying anything built on this: sequence models tend to concentrate exposure on head items
and the tail slice is where generative retrieval is supposed to help.

## Limitations **[manual]**
- Offline metrics are a proxy for user value. Online behaviour was not tested.
- The headline run is laptop-scale (see README): a 135M-parameter base model, 2,000 users, a
  300-user evaluation sample. Conclusions about a 0.6B model at 50k users are not supported by it.
- One held-out item per user rewards recovering that exact item; the LLM-judge section looks at
  whole lists but is itself an imperfect instrument (see ADR 0006).
- Seeds: the main model and SASRec use 3 seeds, ablations use 1. Differences within the seed spread
  are noise.
- New items are covered by content (title/year/genres/tags), but a catalog change requires
  re-learning SIDs and (at least) Phase 1 again.
- Fairness across user groups was not evaluated; MovieLens users are self-selected.

## Ethical considerations **[manual]**
User IDs are pseudonymous MovieLens ids. Logs never contain raw histories at INFO. Recommenders can
reinforce popularity and filter-bubble effects; exposure Gini and coverage are reported for that
reason.

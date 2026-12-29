# Model card: semrec generative recommender

*Hand-written sections are marked **[manual]**; numeric tables are copied from
`reports/<group>/results.md` produced by `semrec report` .*

## Model details **[manual]**
- **Type:** decoder-only LM with an extended vocabulary that generates the Semantic ID of the next
  item. Two-phase full fine-tune (Phase 1: title <-> SID alignment; Phase 2: next-item prediction).
- **Base models:** `HuggingFaceTB/SmolLM2-135M` (dev profile, Apache-2.0) and `Qwen/Qwen3-0.6B`
  (full profile, Apache-2.0). Item text encoder: `BAAI/bge-small-en-v1.5` (MIT).
- **Semantic IDs:** 3-level RQ-VAE (+1 disambiguation code), built from item *content* only.
- **Decoding:** beam search constrained by a prefix trie, so outputs are always valid catalog items.
- **License of this code:** MIT. The MovieLens data and any derived weights stay subject to the
  GroupLens terms (research use, redistribution under the same conditions, no commercial use
  without permission).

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
*Profile: `dev_history`, 2,000 test users, catalog of 7,228 movies, leave-last-out split. Mean and 95%
user-level bootstrap CI, seed 0 for every model.*

| Model | Recall@10 | Recall@50 | NDCG@10 | NDCG@50 | MRR |
|---|---|---|---|---|---|
| Popularity | 0.0380 [0.0305, 0.0470] | 0.1135 [0.1005, 0.1285] | 0.0197 [0.0154, 0.0250] | 0.0358 [0.0307, 0.0416] | 0.0174 [0.0136, 0.0220] |
| EASE | 0.0850 [0.0735, 0.0975] | 0.2505 [0.2320, 0.2695] | 0.0447 [0.0380, 0.0521] | 0.0800 [0.0725, 0.0876] | 0.0395 [0.0335, 0.0460] |
| SASRec | 0.1155 [0.1015, 0.1305] | 0.2820 [0.2635, 0.3025] | 0.0692 [0.0605, 0.0797] | 0.1053 [0.0960, 0.1152] | 0.0625 [0.0545, 0.0719] |
| Generative (RQ-VAE SID) | 0.1030 [0.0905, 0.1170] | 0.2395 [0.2220, 0.2585] | 0.0577 [0.0498, 0.0663] | 0.0873 [0.0793, 0.0965] | 0.0502 [0.0430, 0.0579] |

| Model | Coverage@10 | Gini of exposure | NDCG@10, head targets (n=1355) | NDCG@10, tail targets (n=645) | p50 latency, batch 1 (T4) |
|---|---|---|---|---|---|
| Popularity | 0.005 | 0.998 | 0.0291 | 0.0000 | |
| EASE | 0.175 | 0.956 | 0.0656 | 0.0006 | |
| SASRec | 0.355 | 0.856 | 0.0937 | 0.0176 | 2.7 ms |
| Generative (RQ-VAE SID) | 0.205 | 0.922 | 0.0836 | 0.0033 | 368 ms |

The generative model is significantly below SASRec on NDCG@10 (paired bootstrap, p = 0.012). None of the
53 targets with at most 5 training interactions reached its top 10. The README has the comparison with
the first experiment.
<!-- METRICS:END -->

## Popularity bias **[manual]**
Measured, not assumed: catalog coverage@10, average training popularity of recommended items and
the Gini index of exposure are reported for every model next to the tail-item slice. Read them
before deploying anything built on this: sequence models tend to concentrate exposure on head items
and the tail slice is where generative retrieval is supposed to help.

## Limitations **[manual]**
- Offline metrics are a proxy for user value. Online behaviour was not tested.
- The headline run is small (see README): a 135M-parameter base model trained and tested on 2,000
  users. Conclusions about a 0.6B model at 50k users are not supported by it.
- One held-out item per user rewards recovering that exact item; the LLM-judge section looks at
  whole lists but is itself an imperfect instrument (see ADR 0006).
- Seeds: in the headline run SASRec has 3 seeds and the generative model 1. In the first experiment both
  have 3 and the ablations 1. Differences within the seed spread are noise.
- New items are covered by content (title/year/genres/tags), but a catalog change requires
  re-learning SIDs and (at least) Phase 1 again.
- Fairness across user groups was not evaluated; MovieLens users are self-selected.

## Ethical considerations **[manual]**
User IDs are pseudonymous MovieLens ids. Logs never contain raw histories at INFO. Recommenders can
reinforce popularity and filter-bubble effects; exposure Gini and coverage are reported for that
reason.

# Data card

The dataset-specific data card is **generated** by the `data` stage into
`artifacts/data/<hash>/data_card.md` (and copied into `reports/<group>/` by the report) from
`data_stats.json`. This file records the permanent facts.

## Source and license
- **MovieLens 32M** (GroupLens Research, University of Minnesota): `ml-32m.zip`, ~32M ratings,
  ~87k movies, 200k users. Harper & Konstan, ACM TiiS 2015.
- The [license](https://files.grouplens.org/datasets/movielens/ml-32m-README.html) allows research
  use, and redistribution of the data and its transformations under the same conditions. It
  requires citation, forbids commercial use without permission, and forbids implying endorsement
  by GroupLens or the University of Minnesota.
- This repository ships only the download URL and a SHA256 checksum
  (`configs/data/movielens32m.yaml`). `data/` and `artifacts/` are gitignored.
- The synthetic dataset used by tests/CI is generated deterministically in code and has no
  license constraints.

## Preprocessing
Every rating is an implicit interaction (optional `min_rating`); (user, item) deduplicated
keeping the earliest timestamp; iterative 5-core on users and items; seeded user subsample
(then 5-core again); contiguous id remap; leave-last-out and global temporal splits.

## Item text
`Title: {title}. Year: {year}. Genres: {genres}. Tags: {top tags}.` Tags are user-applied tags,
lowercased, deduplicated, top 10 by frequency. No interaction statistics are in the text.

## Known limitations
- MovieLens users are self-selected movie enthusiasts, not a streaming audience.
- Ratings are treated as implicit feedback regardless of the score.
- User tags are sparse for most movies, so the content signal for tail items is mainly title,
  year and genres.
- The global temporal split on a user subsample leaves few users with targets after the late
  cutoffs; it is reported as a robustness check only.

# 0006. LLM-as-judge evaluation of recommendation lists

- Status: accepted
- Date: 2026-12-13

## Context
Offline ranking metrics reward recovering one held-out item and say nothing about whether the
rest of a list is sensible, diverse or explainable. LLM judges are widely used to fill that
gap, but they are biased (position, verbosity, self-preference) and must be treated as
instruments to be validated, not oracles.

## Decision
A separate `judge` package grades *lists* from item content only (titles, years, genres): the
held-out target and all interaction statistics are hidden. It supports pointwise 1-5 scores
(relevance, diversity, overall) and pairwise comparisons run in **both orders**; a pair counts
as a win only if the judge agrees with itself after the swap (otherwise it is a split, 0.5),
and the position-consistency rate is reported. A random-item control list measures whether the
judge can distinguish good from junk at all, and the system ranking by judge score is compared
to the ranking by NDCG@10 (Kendall tau). Backends are pluggable: Anthropic API, local Ollama,
and a deterministic heuristic judge for CI. Verdicts are cached on disk by (judge, rubric
version, prompt) so reruns are free and reproducible. A CSV of human labels can be supplied to
compute agreement (Cohen's kappa); none ships with the repo.

## Alternatives
- *Judge sees the held-out item*: turns the judge into a noisy hit-rate metric.
- *Single-order pairwise*: confounds quality with position bias.
- *Only a strong proprietary judge*: not reproducible offline; the interface allows it, the
  default profile for laptops uses a local open-weights judge.

## Consequences
Judge scores are only as trustworthy as the judge. The report states which judge produced them,
how many outputs failed to parse, and the sanity-control results. With a small local model,
expect noisy and partly position-biased verdicts; these numbers complement, never replace, the
offline metrics.

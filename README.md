# semrec: a generative recommender with Semantic IDs

[![ci](https://github.com/paulricc/semrec/actions/workflows/ci.yml/badge.svg)](https://github.com/paulricc/semrec/actions/workflows/ci.yml)

`semrec` trains, evaluates and serves a **generative recommender**: a small open LLM that predicts
the next item a user will watch by *generating that item's Semantic ID*, a short sequence of
discrete codes learned from item content with an RQ-VAE. It is built as a production-style
repository: typed configs, content-hashed idempotent stages, shared evaluation protocol with
bootstrap CIs and strong baselines (Popularity, EASE, SASRec), constrained decoding, an MLflow-
tracked pipeline, a FastAPI service with fallback and telemetry, Docker images, CI, and an
**LLM-as-judge** evaluation of recommendation lists.

It is a portfolio project. The aim is a correct, well-measured system, not state of the art, and
results are reported as measured, including unfavourable ones.

## Architecture

```
             ┌──────────────┐
 raw data ──▶│ ingest+valid │──▶ interactions.parquet, items.parquet
             └──────┬───────┘
                    ▼
             ┌──────────────┐
             │ filter+split │──▶ leave-last-out + global temporal
             └──────┬───────┘
                    ▼
 item text ─▶┌──────────────┐     ┌──────────────┐
             │ embed items  │──▶ │ RQ-VAE → SID │──▶ sid_map.parquet (+ quality metrics)
             └──────────────┘     └──────┬───────┘
                                         ▼
         ┌───────────────┐       ┌────────────────────────┐
         │ baselines     │       │ LLM + SID tokens       │
         │ Pop/EASE/     │       │ phase 1: alignment     │
         │ SASRec        │       │ phase 2: next-item SFT │
         └──────┬────────┘       └──────────┬─────────────┘
                ▼                           ▼
             ┌─────────────────────────────────────┐
             │ evaluation harness (shared protocol)│──▶ reports/ + MLflow
             └───────────────┬─────────────────────┘
                             ├──▶ LLM-as-judge (pairwise, position-debiased)
                             ▼
                   ┌──────────────────────────────────────┐
                   │ FastAPI service (constrained beam    │
                   │ search, popularity fallback) + demo  │
                   └──────────────────────────────────────┘
```

More detail: [`docs/architecture.md`](docs/architecture.md), [`docs/evaluation.md`](docs/evaluation.md),
[`docs/adr/`](docs/adr), [`docs/model_card.md`](docs/model_card.md), [`docs/data_card.md`](docs/data_card.md).

## Quickstart (CPU only, ~1 minute)

```bash
make setup      # uv sync + pre-commit hooks
make smoke      # full pipeline on synthetic data + regression gates + API call
```

`make lint typecheck test` runs ruff, `mypy --strict`, and 78+ unit/integration tests with an 85%
coverage gate. Nothing in the tests touches the network: the integration tests use a tiny,
randomly initialised LM with an offline byte-level tokenizer.

Run any stage on its own (all are idempotent; unchanged inputs are a no-op):

```bash
uv run semrec --help
uv run semrec data      --profile dev
uv run semrec sid       --profile dev --set sid.method=random
uv run semrec baselines --profile dev
uv run semrec train     --profile dev --set llm.lora=true
uv run semrec pipeline  --profile dev --ablations --tracker mlflow
uv run semrec report    --profile dev --update-readme
uv run semrec serve --model-dir artifacts/model/<hash> &   # API on :8000
uv run semrec demo --api-url http://localhost:8000          # Gradio on :7860
```

## Profiles

| Profile | Data | LM | Compute | Purpose |
|---|---|---|---|---|
| `smoke` | synthetic (400 users, 160 items) | tiny random LM (2 layers) | CPU, < 1 min | CI, gates |
| `dev` | MovieLens-32M, 2,000-user subsample | `SmolLM2-135M` full fine-tune | Apple M3 8 GB (MPS, bf16 autocast) | first experiment, 3 seeds and ablations |
| `dev_history` | as `dev`, tested on all 2,000 users | as `dev`, trained on every item of every history | free Colab T4 | the headline results, [ADR 0007](docs/adr/0007-loss-on-every-history-item.md) |
| `full` | MovieLens-32M, 50,000 users | `Qwen3-0.6B` full fine-tune, bf16 | one 24 GB NVIDIA GPU | the design target; **not run for this repo** |

To run `dev` and `dev_history` on a free Colab GPU, open
[`notebooks/colab_dev.ipynb`](https://colab.research.google.com/github/paulricc/semrec/blob/main/notebooks/colab_dev.ipynb).

To reproduce the full profile on a rented GPU (the lockfile pins CPU-only PyTorch on Linux, so
`uv sync` would ignore the GPU; `--no-sources` gets the CUDA build):

```bash
uv venv && uv pip install --no-sources -e '.[judge]'
uv run --no-sync semrec pipeline --profile full --ablations --tracker mlflow   # downloads ml-32m (SHA256-checked)
uv run --no-sync semrec report --profile full --update-readme
```

## Status and results

**SASRec wins.** The generative model reaches 83% of its NDCG@10 (0.0577 against 0.0697, the SASRec
mean over 3 seeds). Every model is ranked over the whole catalog on the same users.

<!-- RESULTS:START -->
*Profile: `dev_history`, 2,000 test users, catalog of 7,228 movies, leave-last-out split. Mean and 95%
user-level bootstrap CI, seed 0 for every model.*

| Model | Recall@10 | Recall@50 | NDCG@10 | NDCG@50 | MRR |
|---|---|---|---|---|---|
| Popularity | 0.0380 [0.0305, 0.0470] | 0.1135 [0.1005, 0.1285] | 0.0197 [0.0154, 0.0250] | 0.0358 [0.0307, 0.0416] | 0.0174 [0.0136, 0.0220] |
| EASE | 0.0850 [0.0735, 0.0975] | 0.2505 [0.2320, 0.2695] | 0.0447 [0.0380, 0.0521] | 0.0800 [0.0725, 0.0876] | 0.0395 [0.0335, 0.0460] |
| SASRec | 0.1155 [0.1015, 0.1305] | 0.2820 [0.2635, 0.3025] | 0.0692 [0.0605, 0.0797] | 0.1053 [0.0960, 0.1152] | 0.0625 [0.0545, 0.0719] |
| Generative (RQ-VAE SID) | 0.1030 [0.0905, 0.1170] | 0.2395 [0.2220, 0.2585] | 0.0577 [0.0498, 0.0663] | 0.0873 [0.0793, 0.0965] | 0.0502 [0.0430, 0.0579] |
<!-- RESULTS:END -->

- **Against SASRec**, the NDCG@10 gap is significant in a paired bootstrap over users: -0.0115, 95% CI
  [-0.0203, -0.0025]. The test compares one run of each model. SASRec's seed-to-seed std is 0.0028;
  the generative model has a single seed here, so its own spread is unknown.
- **Against EASE**, it is ahead on every metric in the table except Recall@50. That lead was not tested
  for significance.
- **Tail and latency** are its weak points:

| Model | Coverage@10 | Gini of exposure | NDCG@10, head targets (n=1355) | NDCG@10, tail targets (n=645) | p50 latency, batch 1 (T4) |
|---|---|---|---|---|---|
| Popularity | 0.005 | 0.998 | 0.0291 | 0.0000 | |
| EASE | 0.175 | 0.956 | 0.0656 | 0.0006 | |
| SASRec | 0.355 | 0.856 | 0.0937 | 0.0176 | 2.7 ms |
| Generative (RQ-VAE SID) | 0.205 | 0.922 | 0.0836 | 0.0033 | 368 ms |

### What changed between the two experiments

The first experiment (`dev`, 3 seeds, 300 test users) sampled 4 training targets per user, 8,000 in all,
and passed over them once with 15 movies of history. The follow-up (`dev_history`) predicts every movie
of every history, 312,000 targets per pass for 4 passes, with 50 movies of history
([ADR 0007](docs/adr/0007-loss-on-every-history-item.md)). On the same 300 users:

| | `dev` (mean of 3 seeds) | `dev_history` (1 seed) | Difference (95% CI) |
|---|---|---|---|
| Recall@10 | 0.0433 | 0.0767 | +0.0333 [+0.0022, +0.0633] |
| NDCG@10 | 0.0217 | 0.0436 | +0.0220 [+0.0057, +0.0404] |
| Distinct movies in all top 10s | 88 | 887 | |

The changes were made together, so their separate effects are not known. SASRec scored 0.0483 ± 0.0079
on these users (3 seeds).

The ablations and the LLM judge were run on `dev` only. Random SIDs scored 0.0133 NDCG@10 against
0.0217 ± 0.0027 for RQ-VAE, and the other variants were between 0.0153 and 0.0200, all with one seed.
The judge (`llama3.1:8b`, 40 users) told random lists apart from real ones, but gave the generative
model and SASRec the same score (3.80 of 5) and kept its verdict between those two in only 25% of
order swaps.

### Two bugs worth knowing about

Both passed the type checker and the tests, and both produced plausible-looking runs.

- **The generative model ignored the user's history.** New Semantic ID tokens were initialised
  almost identical and never separated. The loss did not change when histories were swapped
  between users ([ADR 0002](docs/adr/0002-new-token-init.md)).
- **The SASRec baseline was broken twice.** Left padding produced NaN at inference, and PyTorch's
  default embedding scale stopped it training on MovieLens. A weak baseline would have flattered
  the generative model.

## Evaluating with an LLM judge

Offline metrics reward recovering one held-out item. `semrec.judge` grades the *whole list* from
item content only (the held-out target is hidden) with a pluggable judge: Anthropic API, a local
Ollama model, or a deterministic heuristic for CI. Pairwise verdicts run in both orders and count
as a win only if they survive the swap; position consistency, a random-list control and rank
agreement with NDCG@10 are reported next to every number. See [ADR 0006](docs/adr/0006-llm-as-judge.md).

```bash
uv run semrec pipeline --profile dev --set judge.backend=ollama --set judge.model=llama3.1:8b
uv run semrec pipeline --profile full --set judge.backend=anthropic   # needs ANTHROPIC_API_KEY
```

## Serving

```bash
docker build -f docker/Dockerfile.cpu -t semrec:cpu .
MODEL_DIR=$PWD/artifacts/model/<hash> docker compose up api demo
curl -s localhost:8000/v1/recommend -H 'content-type: application/json' \
     -d '{"history": [1, 260, 1196], "k": 5}' | jq
```

`POST /v1/recommend`, `GET /v1/items/{id}`, `GET /healthz`, `/readyz`, `/metrics` (Prometheus).
Unknown IDs are dropped; with nothing valid left, a timeout, or an error, the response falls
back to popularity and sets `fallback_used=true`. Logs are JSON with a request id and never
contain raw histories at INFO.

## Data, licensing and responsible use

- The repo contains no MovieLens data, only a downloader and a SHA256 checksum. The
  [MovieLens 32M license](https://files.grouplens.org/datasets/movielens/ml-32m-README.html) allows
  research use, and redistribution of the data and its transformations under the same conditions.
  It forbids commercial use without permission and implying endorsement by GroupLens or the
  University of Minnesota, and asks publications to cite Harper & Konstan (2015).
- `data/` and `artifacts/` are gitignored and a pre-commit hook blocks files over 5 MB.
- Code: MIT. Base model (`SmolLM2-135M`: Apache-2.0; `Qwen3-0.6B`: Apache-2.0) and embedding model
  (`BAAI/bge-small-en-v1.5`: MIT) licenses are recorded in the model card.
- User ids are pseudonymous and logs never include full histories at INFO.
- Popularity bias is measured (coverage, Gini, tail slice) and discussed, not hidden. Offline
  metrics are a proxy; online behaviour was not tested.

## Citations

- Rajput et al., *Recommender Systems with Generative Retrieval* (TIGER), NeurIPS 2023.
- Kang & McAuley, *Self-Attentive Sequential Recommendation* (SASRec), ICDM 2018.
- Steck, *Embarrassingly Shallow Autoencoders for Sparse Data* (EASE), WWW 2019.
- Krichene & Rendle, *On Sampled Metrics for Item Recommendation*, KDD 2020.
- Harper & Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 2015.
- Zeghidour et al., *SoundStream* (residual vector quantisation), 2021.

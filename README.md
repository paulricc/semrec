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
| `dev` | MovieLens-32M, 2,000-user subsample | `SmolLM2-135M` full fine-tune | Apple M3 8 GB (MPS, bf16 autocast) | the reported experiment |
| `dev_history` | as `dev`, tested on all 2,000 users | as `dev`, trained on every item of every history | free Colab T4 | follow-up, [ADR 0007](docs/adr/0007-loss-on-every-history-item.md) |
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

**The pipeline is complete and tested; the MovieLens experiment is still running.** Results will
be added here once all seeds and ablations have finished, so that no single-seed number gets
read as a finding. They will come from the `dev` profile, a laptop-scale run, evaluated by full
ranking over the whole catalog with user-level bootstrap confidence intervals.

<!-- RESULTS:START -->
*Pending.*
<!-- RESULTS:END -->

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

- MovieLens data is **not** redistributed. The repo ships a downloader and a SHA256 checksum.
  Use of the data is governed by the [GroupLens terms](https://grouplens.org/datasets/movielens/):
  research use, no redistribution, cite Harper & Konstan (2015). `data/` and `artifacts/` are
  gitignored and a pre-commit hook blocks files over 5 MB.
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

# Contributing

`semrec` is a generative recommender: a small LLM predicts the next item by generating its
Semantic ID. Python 3.12, managed with `uv`. Design and protocol are documented in
`docs/architecture.md`, `docs/evaluation.md` and `docs/adr/`.

## Commands

```bash
make setup                        # dependencies and git hooks
make lint typecheck test          # ruff, mypy --strict, unit + integration (coverage >= 85%)
make smoke                        # end-to-end gates on synthetic data, CPU
make fmt                          # format and autofix
uv run pytest tests/unit -k NAME --no-cov     # one test while iterating
uv run semrec pipeline -p dev --tracker mlflow   # laptop-scale MovieLens run (hours)
```

## Layout

- `src/semrec/`: `data`, `items`, `sid`, `models`, `eval`, `judge`, `serve`; `stages.py` and
  `pipeline.py` wire content-hashed, idempotent stages.
- `configs/`: component YAML files composed by `configs/profiles/{smoke,dev,full}.yaml`.
- `tests/`: `unit`, `integration`, `e2e` (smoke gates and reference metrics).
- `artifacts/`, `data/`, `logs/`: generated, gitignored.

## Workflow

- Write or update the test first. For a bug fix, watch the test fail before fixing.
- Before calling a task done, run `make lint typecheck test`; after changes to data, sid,
  models, eval or serve, also `make smoke`.
- A significant design choice gets an ADR in `docs/adr/`.
- When a requirement is ambiguous, choose the simplest option and record it.

## Rules

- Never commit data, model weights, logs or secrets. Tests never touch the network.
- Never change the evaluation protocol to make a model look better. Report bad results and
  investigate them. Tune on validation, not test.
- Every new config field gets a pydantic schema entry, a default and a docstring.
- Small typed functions, no bare `except`, structlog instead of `print`.

## Gotchas

- Bump `semrec.__version__` when stage logic changes, or cached artifacts are reused.
- LLM-judge changes must bump `RUBRIC_VERSION` (cached verdicts are keyed on it).
- The tiny test LM uses a byte-level tokenizer built in code, so tests stay offline.
- A model that trains and passes metrics code can still ignore its input. Check that loss and
  top-k lists change with the history before trusting a number.
- 8 GB Apple silicon: MPS has about 5 GB usable. Keep micro-batches small, use bf16 autocast,
  and do not run two training jobs at once.

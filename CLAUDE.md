# Working conventions for this repo
- SPEC.md is the source of truth. Implement milestones in order; don't start
  the next one until the current one's acceptance checks pass.
- Before writing code for a stage, write or update its tests.
- Run `make lint typecheck test` before saying a task is done. Run `make smoke`
  after any change to data, sid, models, eval or serve.
- Never commit data, model weights or secrets. Never add network calls to tests.
- Every new config field gets a pydantic schema entry, a default and a docstring.
- Significant design choice -> add an ADR in docs/adr/.
- Don't change evaluation protocol code to make a model look better. If results
  are bad, report them and investigate.
- Keep functions small and typed; no bare `except`; use structlog, never print.
- When the spec is ambiguous, choose the simplest compliant option and record it.

## Repo notes learned while building
- `make test` = unit + integration (builds the smoke pipeline once per session); `make smoke` = e2e gates.
- Bump `semrec.__version__` when stage logic changes in a way that must invalidate cached artifacts.
- Anything under `tests/` must stay offline: the tiny LM uses a byte-level tokenizer built in code.
- LLM-judge changes must bump `RUBRIC_VERSION` (cached verdicts are keyed on it).
- Apple-silicon dev runs: MPS has ~5 GB usable on an 8 GB Mac; keep micro-batches small, use bf16 autocast.

# Architecture

semrec is a pipeline of **stages**. Each stage is a function of (resolved config, upstream
artifacts) that writes to `artifacts/<stage>/<hash>/` together with a `manifest.json`.

```
raw data ──▶ data ──▶ embed ──▶ sid ──┬──▶ generative (per seed / ablation) ──┐
                │                      │                                       ├─▶ judge ─▶ report
                └──▶ baselines (popularity, EASE, SASRec) ─────────────────────┘        │
                                                                                         └─▶ package ─▶ serve ─▶ demo
```

## Stages and artifacts

| Stage | Reads | Writes |
|---|---|---|
| `data` | raw dataset via an adapter | `interactions.parquet`, `items.parquet`, `id_maps/`, `{loo,temporal}_{train,val,test}.parquet`, `data_stats.json`, `data_card.md` |
| `embed` | `items.parquet` | `embeddings.npy`, `item_texts.json` |
| `sid` | embeddings, items | `sid_map.parquet` (item to 4 codes), `sid_codes.npy`, `sid_metrics.json` |
| `run` (baselines) | data | `ranked_test.npy`, `meta.json` |
| `run` (generative) | data, embed, sid | `hf/` (weights + extended tokenizer), `ranked_test.npy`, `meta.json` |
| `judge` | model runs, data | `judge.json` |
| `model` | one generative run + sid + embed + data | `artifacts/model/<hash>/` (everything serving needs) |
| report | all model runs | `reports/<group>/results.{md,json}` |

### Hashing and idempotency
`hash = sha256(stage, resolved stage config, upstream hashes, code version)[:12]`. If
`artifacts/<stage>/<hash>/manifest.json` exists the stage is a no-op unless `--force`. Outputs are
written to `<hash>.tmp` and renamed, so a crash never leaves something that looks finished.
The manifest records inputs, outputs, config, git SHA (`+dirty` if uncommitted), timestamps,
package versions and the stage's metrics. The "code version" is the package version; bump it
when stage logic changes in a way that should invalidate caches.

### Interrupted runs
A stage may keep checkpoints in `<hash>.tmp/resume/`. That directory is the only thing a re-run
keeps after a crash, and it is deleted on success or with `--force`. LLM training writes a
checkpoint every 100 steps and after each validation, and a resumed run skips the batches it has
already seen, so it ends with the same weights up to numerical noise.

`artifacts_mirror_dir` names an optional second root, such as a mounted Google Drive. Finished
stages are copied to it and restored from it, which is what lets work survive a lost Colab
machine. Phase 2 checkpoints are mirrored too, at most every 10 minutes, as one file
(`<hash>.resume.tar`, about 2.2 GB for SmolLM2-135M). It is overwritten in place and emptied before it
is deleted, so that old copies do not pile up in Drive's bin.

### Number format
bf16 autocast is used only on GPUs that support it natively. A T4 (free Colab) only emulates it,
so training and decoding run there in fp32.

### Layered configuration
`configs/profiles/<profile>.yaml` names components (`data`, `sid`, `llm`, `sasrec`, `ease`,
`serve`) loaded from `configs/<kind>/<name>.yaml`; the profile's own keys override them and
`--set a.b=c` overrides both. Everything validates against pydantic schemas with
`extra="forbid"`, so a typo fails at load time.

## The generative model

1. **Vocabulary extension.** `<a_0..K-1>`, `<b_..>`, `<c_..>`, `<d_0..max_dedup>`, `<sid>`,
   `</sid>` are added as special (atomic) tokens; embeddings are resized and the new rows set to
   mean + scaled noise (ADR 0002).
2. **Phase 1, alignment.** Mixed `title -> SID` and `SID -> title` tasks teach the new rows what
   they mean.
3. **Phase 2, next item.** For each user, sliding windows over the *training* history:
   `User history (oldest to newest): <sid>..</sid> ... \nNext item:` -> `<sid>..</sid>`. The loss
   mask covers target tokens only (+ EOS). With `llm.loss_on_history` (profile `dev_history`), every
   item of every history is a target instead of a few sampled ones (ADR 0007).
4. **Decoding.** Beam search with a trie-backed `prefix_allowed_tokens_fn`. Beams are mapped back
   to items through the SID table; seen items are dropped; score = sum of token log-probs.

Prompt formats are versioned (`PROMPT_VERSION`) and pinned by golden-file tests.

## Evaluation harness
One protocol for every model (`eval/protocol.py`): same users (seeded cap), same histories and
targets, full ranking over the whole catalog, history excluded, invariants checked on every
model's output. Metrics, slices and the bootstrap live in `eval/`. The report is rebuilt from
the saved ranked lists, so it cannot drift from what models returned.

## Serving
`semrec.serve.app.create_app` is a factory. It loads *only* `artifacts/model/<hash>/`, warms up
once, exposes `/healthz` `/readyz` `/metrics` `/v1/recommend` `/v1/items/{id}` `/v1/search`, wraps
generation in a timeout with popularity fallback, logs JSON with a request id, and never logs
raw histories at INFO. Metrics use a per-app Prometheus registry.

## Determinism: what is and is not guaranteed
`seed_everything` seeds Python, NumPy and torch and requests deterministic kernels
(`warn_only`). Known remaining non-determinism: some MPS/CUDA backward ops (embedding
backward) have no deterministic variant; bf16 reductions are order dependent; HF beam search
on different hardware can break near-ties differently. Seeds fix data order, initialisation and
sampling, so reruns on the same machine agree closely, but bit-exact equality is not promised.
That is why the e2e regression gate uses a tolerance and the report uses 3 seeds.

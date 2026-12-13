# 0004. Full fine-tuning by default, LoRA as an ablation

- Status: accepted
- Date: 2026-12-13

## Context
Parameter-efficient tuning is attractive, but here the model must learn *new* token embeddings
for the SID vocabulary and a new output distribution over them.

## Decision
Default to full fine-tuning (bf16 + gradient checkpointing on a 24 GB GPU for Qwen3-0.6B;
fp32 for the laptop-scale dev profile). LoRA is implemented as an option with
`modules_to_save=["embed_tokens", "lm_head"]`, because adapters on attention/MLP matrices alone
cannot move the new rows. A unit test asserts this.

## Alternatives
- *LoRA only*: cheaper, but fails silently if embeddings are frozen.
- *Train only embeddings and head*: cheap, but removes the model's ability to compose history.

## Consequences
Full fine-tuning needs ~16 bytes/parameter of optimiser state, which is why the base model is
small. The LoRA ablation reports how much is lost by not updating every weight.

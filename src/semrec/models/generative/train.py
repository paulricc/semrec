"""Two-phase fine-tuning of the base LM with SID tokens.

Phase 1 aligns new SID tokens with item text (title<->SID). Phase 2 trains next-item
prediction from interaction histories, starting from the Phase 1 weights. The loss covers
target tokens only (see :class:`Collator`).
"""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from semrec.artifacts.store import RESUME_DIR, ResumeMirror
from semrec.config.schema import LLMConfig
from semrec.eval.protocol import EvalSet, evaluate
from semrec.models.generative.datasets import Collator, Example, ItemCatalog
from semrec.models.generative.decode import GenerativeRecommender
from semrec.models.generative.tokenizer_ext import SIDVocab, extend_tokenizer_and_model
from semrec.tracking.base import Tracker
from semrec.utils.device import pick_device, use_autocast
from semrec.utils.logging import get_logger
from semrec.utils.seed import seed_everything

log = get_logger(__name__)

CHECKPOINT_EVERY = 100
"""Optimiser steps between checkpoints. Not a config field: it does not affect results, and
stage hashes cover every ``LLMConfig`` field."""
LOG_EVERY = 20

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def build_tiny_tokenizer() -> Any:
    """Offline byte-level tokenizer (256 byte tokens, no merges) for the tiny test LM."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    alphabet = ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet))}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk)
    tok.add_special_tokens({"eos_token": "<|eos|>", "pad_token": "<|pad|>"})
    return tok


def load_base(cfg: LLMConfig, seed: int) -> tuple[Any, Any]:
    """Return (model, tokenizer): a pretrained LM, or a random tiny LM when ``cfg.tiny``."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM

    if cfg.tiny:
        tok = build_tiny_tokenizer()
        torch.manual_seed(seed)
        conf = LlamaConfig(
            vocab_size=len(tok), hidden_size=cfg.tiny_hidden, intermediate_size=cfg.tiny_hidden * 2,
            num_hidden_layers=cfg.tiny_layers, num_attention_heads=cfg.tiny_heads,
            num_key_value_heads=cfg.tiny_heads, max_position_embeddings=1024, tie_word_embeddings=True,
            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        )  # fmt: skip
        return LlamaForCausalLM(conf), tok
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=_DTYPES[cfg.dtype])
    return model, tok


def build_lora_config(cfg: LLMConfig) -> Any:
    """LoRA config. Embeddings and ``lm_head`` MUST be fully trainable (``modules_to_save``):
    the new SID rows are untrained noise, and a frozen embedding table can never learn them.
    """
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, target_modules="all-linear",
        modules_to_save=["embed_tokens", "lm_head"], task_type="CAUSAL_LM",
    )  # fmt: skip


def device_memory_mb(device: torch.device) -> float:
    """Peak (CUDA) or current (MPS) accelerator memory in MB; 0 on CPU."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / 2**20
    return 0.0


def target_loss(model: Any, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Cross-entropy on target tokens only, computing logits just for the last K positions.

    Batches are left padded, so every row's targets are within the last ``K`` positions where
    ``K`` is the longest target. Equivalent to the standard shifted LM loss with -100 masking
    (checked in a unit test) but never materialises (B, L, V) logits.
    """
    ids, mask, labels = batch["input_ids"], batch["attention_mask"], batch["labels"]
    k = int((labels != -100).sum(dim=1).max())
    pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=k + 1)
    logits = out.logits[:, :-1].float()
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels[:, -k:].reshape(-1), ignore_index=-100
    )


@dataclass
class TrainState:
    """Mutable training bookkeeping (also what a resume restores)."""

    step: int = 0
    best_ndcg: float = -1.0
    tokens: int = 0
    seconds: float = 0.0
    last_loss: float = float("nan")


def _release_accelerator_memory(device: torch.device) -> None:
    """Free cached accelerator memory (validation decoding leaves a lot behind on 8 GB Macs)."""
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _save_checkpoint(path: Path, blob: dict[str, Any]) -> None:
    """Write then rename, so a crash mid-write keeps the previous checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    torch.save(blob, part)
    part.replace(path)


def _drop_weights(ckpt: Path) -> None:
    """Keep only the bookkeeping of a finished phase whose weights a later checkpoint supersedes."""
    if ckpt.exists():
        blob = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
        if "model" in blob:
            _save_checkpoint(ckpt, {"state": blob["state"]})


def _cosine(opt: torch.optim.Optimizer, total: int, warmup: int) -> torch.optim.lr_scheduler.LambdaLR:
    def f(s: int) -> float:
        if s < warmup:
            return (s + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def run_phase(
    name: str,
    model: Any,
    examples: list[Example],
    collate: Collator,
    cfg: LLMConfig,
    device: torch.device,
    seed: int,
    tracker: Tracker,
    out_dir: Path,
    state: TrainState,
    on_eval: Any = None,
    epochs_multiplier: int = 1,
    on_checkpoint: Callable[[bool], None] | None = None,
) -> dict[str, float]:
    """One training phase: AdamW, cosine+warmup, grad clip 1.0, optional periodic validation.

    ``state`` is updated in place. A checkpoint in ``out_dir/RESUME_DIR`` is picked up first:
    batches already trained on are skipped, so a resumed run sees the same data as an
    uninterrupted one. A finished phase leaves a weights-only checkpoint and is not repeated.
    ``on_checkpoint(done)`` runs after each one is written.
    """
    if not examples:
        return {}
    loader: DataLoader[Any] = DataLoader(
        examples,  # type: ignore[arg-type]
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
    steps_total = max(1, len(loader) * epochs_multiplier // cfg.grad_accum)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, foreach=False)
    sched = _cosine(opt, steps_total, max(1, int(cfg.warmup_ratio * steps_total)))
    ckpt = out_dir / RESUME_DIR / f"ckpt_{name}.pt"
    if cfg.resume and ckpt.exists():
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        if "model" in blob:  # dropped from phase 1 once phase 2 has its own checkpoint
            model.load_state_dict(blob["model"])
        if "opt" in blob:
            opt.load_state_dict(blob["opt"])
            sched.load_state_dict(blob["sched"])
        vars(state).update(blob["state"])
        del blob
        log.info("resumed", phase=name, step=state.step)
    model.train()
    t0, micro, skip = time.perf_counter() - state.seconds, 0, state.step * cfg.grad_accum

    def checkpoint(done: bool = False) -> None:
        state.seconds = time.perf_counter() - t0
        blob = {"model": model.state_dict(), "state": vars(state)}
        if not done:
            blob |= {"opt": opt.state_dict(), "sched": sched.state_dict()}
        _save_checkpoint(ckpt, blob)
        if on_checkpoint is not None:
            on_checkpoint(done)

    for _ in range(epochs_multiplier):
        for batch in loader:
            if state.step >= steps_total:
                break
            if micro < skip:
                micro += 1
                continue
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_autocast(cfg.amp, device)):
                loss = target_loss(model, batch) / cfg.grad_accum
            loss.backward()  # type: ignore[no-untyped-call]
            state.tokens += int(batch["attention_mask"].sum())
            micro += 1
            if micro % cfg.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            state.step += 1
            if device.type == "mps" and state.step % 10 == 0:
                torch.mps.empty_cache()  # 8 GB Macs hit the GPU working-set cap through fragmentation
            state.last_loss = loss.detach().item() * cfg.grad_accum
            if state.step % LOG_EVERY == 0:
                tps = state.tokens / (time.perf_counter() - t0)
                tracker.log_metrics(
                    {
                        f"{name}/loss": state.last_loss,
                        f"{name}/tokens_per_sec": tps,
                        f"{name}/mem_mb": device_memory_mb(device),
                    },
                    step=state.step,
                )
                log.info(
                    "train",
                    phase=name,
                    step=state.step,
                    of=steps_total,
                    loss=round(state.last_loss, 4),
                    tok_s=int(tps),
                )
            validated = on_eval is not None and cfg.eval_every > 0 and state.step % cfg.eval_every == 0
            if validated:
                _release_accelerator_memory(device)
                on_eval(state)
                _release_accelerator_memory(device)
                model.train()
            if state.step < steps_total and (validated or state.step % CHECKPOINT_EVERY == 0):
                checkpoint()
    if state.step > skip // cfg.grad_accum:
        checkpoint(done=True)
    return {
        f"{name}_final_loss": state.last_loss,
        f"{name}_tokens_per_sec": state.tokens / max(state.seconds, 1e-9),
        f"{name}_peak_mem_mb": device_memory_mb(device),
        f"{name}_steps": float(state.step),
        f"{name}_seconds": state.seconds,
    }


def train_generative(
    cfg: LLMConfig,
    seed: int,
    sid_codes: np.ndarray,
    codebook_size: int,
    catalog: ItemCatalog,
    phase1: list[Example],
    phase2: list[Example],
    val_set: EvalSet | None,
    tracker: Tracker,
    out_dir: Path,
    mirror: ResumeMirror | None = None,
) -> tuple[dict[str, float], Any, Any, SIDVocab]:
    """Run both phases, keep the best checkpoint by validation NDCG@10, save model + tokenizer.

    ``mirror`` receives a copy of the Phase 2 checkpoints. Phase 1 takes minutes and is not copied.
    """
    seed_everything(seed)
    device = pick_device(cfg.device)
    model, tok = load_base(cfg, seed)
    levels = sid_codes.shape[1] - 1
    vocab = extend_tokenizer_and_model(tok, model, levels, codebook_size, int(sid_codes[:, -1].max()), seed)
    if cfg.lora:
        from peft import get_peft_model

        model = get_peft_model(model, build_lora_config(cfg))
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)
    collate = Collator(tok, vocab, cfg.max_seq_len)
    metrics: dict[str, float] = {"n_params": float(sum(p.numel() for p in model.parameters()))}
    best_dir = out_dir / RESUME_DIR / "best"
    phase1_state, phase2_state = TrainState(), TrainState()

    def rec_for_val() -> GenerativeRecommender:
        return GenerativeRecommender(
            model, tok, vocab, catalog, device, cfg.max_prompt_items, cfg.include_titles_in_history,
            cfg.extra_beams, cfg.infer_batch_size, amp=cfg.amp, continue_history=cfg.loss_on_history,
        )  # fmt: skip

    def validate(state: TrainState) -> None:
        if val_set is None:
            return
        model.eval()
        ndcg = float(evaluate(rec_for_val(), val_set).per_user["ndcg@10"].mean())
        tracker.log_metrics({"val/ndcg@10": ndcg}, step=state.step)
        log.info("validation", step=state.step, ndcg10=ndcg)
        if ndcg > state.best_ndcg:
            state.best_ndcg = ndcg
            _save(model, tok, best_dir)

    def after_checkpoint(done: bool) -> None:
        _drop_weights(out_dir / RESUME_DIR / "ckpt_phase1.pt")
        if mirror is not None:
            mirror.save(out_dir / RESUME_DIR, force=done)

    if cfg.phase1:
        metrics.update(run_phase("phase1", model, phase1, collate, cfg, device, seed, tracker, out_dir, phase1_state))
    metrics.update(
        run_phase(
            "phase2",
            model,
            phase2,
            collate,
            cfg,
            device,
            seed + 1,
            tracker,
            out_dir,
            phase2_state,
            on_eval=validate,
            on_checkpoint=after_checkpoint,
        )
    )
    model.eval()
    validate(phase2_state)  # always validate the final weights
    if best_dir.exists():
        model = _load_best(model, best_dir, device)
    metrics["best_val_ndcg@10"] = phase2_state.best_ndcg
    _save(model, tok, out_dir / "hf")
    return metrics, model, tok, vocab


def _save(model: Any, tok: Any, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    m = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    m.save_pretrained(path)
    tok.save_pretrained(path)


def _load_best(model: Any, best_dir: Path, device: torch.device) -> Any:
    from transformers import AutoModelForCausalLM

    del model
    best = AutoModelForCausalLM.from_pretrained(best_dir).to(device)
    best.eval()
    return best

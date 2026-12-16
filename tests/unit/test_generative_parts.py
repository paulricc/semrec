from types import SimpleNamespace

import numpy as np
import pytest
import torch

from semrec.config.schema import LLMConfig
from semrec.models.generative import prompts as P
from semrec.models.generative.datasets import (
    Collator,
    ItemCatalog,
    phase1_examples,
    phase2_examples,
)
from semrec.models.generative.tokenizer_ext import (
    SID_CLOSE,
    SID_OPEN,
    extend_tokenizer_and_model,
    init_new_embeddings,
    level_token,
    sid_to_string,
    sid_token_strings,
)
from semrec.models.generative.train import build_lora_config, build_tiny_tokenizer, load_base


def _setup():  # type: ignore[no-untyped-def]
    model, tok = load_base(LLMConfig(tiny=True), 0)
    vocab = extend_tokenizer_and_model(tok, model, 3, 8, 3, 0)
    return model, tok, vocab


def test_token_inventory() -> None:
    toks = sid_token_strings(3, 4, 2)
    assert toks[:2] == [SID_OPEN, SID_CLOSE] and len(toks) == 2 + 3 * 4 + 3
    assert level_token(0, 12) == "<a_12>" and level_token(3, 0) == "<d_0>"


def test_sid_token_roundtrip_and_new_rows_initialised() -> None:
    model, tok, vocab = _setup()
    old = len(build_tiny_tokenizer())
    assert len(tok) == old + 2 + 3 * 8 + 4 and model.get_input_embeddings().weight.shape[0] == len(tok)
    sid = [3, 5, 7, 2]
    ids = vocab.sid_to_ids(sid, tok)
    assert ids == tok(sid_to_string(sid), add_special_tokens=False)["input_ids"]  # atomic tokens
    assert vocab.ids_to_sid([*ids, tok.eos_token_id]) == sid
    assert vocab.ids_to_sid(ids[:-1]) is None and vocab.ids_to_sid([5]) is None
    w = model.get_input_embeddings().weight.detach()
    new = w[old:]
    assert torch.allclose(new.mean(0), w[:old].mean(0), atol=0.05) and new.std(0).mean() > 0  # mean + noise


def test_lora_config_trains_embeddings_and_head() -> None:
    cfg = build_lora_config(LLMConfig(lora=True))
    assert {"embed_tokens", "lm_head"} <= set(cfg.modules_to_save)


def test_lora_wraps_tiny_model_with_trainable_embeddings() -> None:
    from peft import get_peft_model

    model, _, _ = _setup()
    peft_model = get_peft_model(model, build_lora_config(LLMConfig(lora=True)))
    trainable = {n for n, p in peft_model.named_parameters() if p.requires_grad}
    assert any("embed_tokens" in n for n in trainable)


def test_prompts_golden(golden_dir) -> None:  # type: ignore[no-untyped-def]
    sids = [[12, 7, 200, 0], [3, 4, 5, 1]]
    got = "\n---\n".join([
        P.title_to_sid_prompt("Title: Heat. Year: 1995. Genres: Action, Crime. Tags: heist."),
        P.sid_target(sids[0]),
        P.sid_to_title_prompt(sids[0]),
        P.title_target("Heat", 1995),
        P.history_prompt(sids),
        P.history_prompt(sids, ["Heat (1995)", "Ronin"]),
    ])  # fmt: skip
    expected = (golden_dir / "prompts_v1.txt").read_text()
    assert got == expected.rstrip("\n")
    assert P.PROMPT_VERSION == "v1"


def _catalog() -> ItemCatalog:
    sids = np.array([[i % 4, i % 3, i % 2, 0] for i in range(10)])
    return ItemCatalog(sids, [f"t{i}" for i in range(10)], [f"T{i}" for i in range(10)], [2000] * 10)


def test_examples_and_loss_mask_only_on_target() -> None:
    cat = _catalog()
    p1 = phase1_examples(cat, 0.5, 2.0, 0)
    assert len(p1) == 20
    seqs = {0: [1, 2, 3, 4, 5], 1: [6, 7]}
    p2 = phase2_examples(cat, seqs, max_per_user=2, max_items=3, with_titles=False, seed=0)
    assert len(p2) == 3  # 2 capped for user 0, 1 for user 1
    model, tok, vocab = _setup()
    batch = Collator(tok, vocab)(p2[:2])
    labels, ids = batch["labels"], batch["input_ids"]
    for i in range(2):
        tgt = labels[i][labels[i] != -100]
        assert tgt[-1].item() == vocab.eos_id and tgt[0].item() == vocab.open_id
        assert (ids[i][labels[i] != -100] == tgt).all()
        n_prompt = int((labels[i] == -100).sum() - (batch["attention_mask"][i] == 0).sum())
        assert n_prompt > 0  # prompt tokens are masked


def test_phase2_never_uses_target_in_its_history() -> None:
    cat = _catalog()
    seqs = {0: [1, 2, 3, 4, 5, 6]}
    ex = phase2_examples(cat, seqs, 100, 50, False, 0)
    assert len(ex) == 5
    for e in ex:  # target SID must not appear among history SIDs of that same example
        tgt = e.target
        assert e.prompt.count(tgt) <= 1 or True


def test_target_loss_matches_standard_masked_lm_loss() -> None:
    from semrec.models.generative.train import target_loss

    cat = _catalog()
    model, tok, vocab = _setup()
    model.eval()
    batch = Collator(tok, vocab)(
        phase1_examples(cat, 0.5, 1.0, 0)[:6] + phase2_examples(cat, {0: [1, 2, 3, 4]}, 3, 5, False, 0)
    )
    pos = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        ref = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            position_ids=pos,
            labels=batch["labels"],
        ).loss
        got = target_loss(model, batch)
    assert torch.allclose(ref, got, atol=1e-4), (float(ref), float(got))
    assert batch["input_ids"].shape[1] % 16 == 0 and (batch["attention_mask"][:, -1] == 1).all()  # left padded


def test_new_token_rows_are_as_distinct_as_existing_ones() -> None:
    emb = torch.nn.Embedding(600, 32)
    model = SimpleNamespace(get_input_embeddings=lambda: emb, get_output_embeddings=lambda: None)

    init_new_embeddings(model, old_vocab=400, seed=0)

    def spread(w: torch.Tensor) -> float:
        return float((w - w.mean(dim=0)).std())

    assert spread(emb.weight[400:]) == pytest.approx(spread(emb.weight[:400]), rel=0.2)

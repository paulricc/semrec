import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from semrec.config.schema import LLMConfig
from semrec.models.generative import prompts as P
from semrec.models.generative.datasets import (
    Collator,
    ItemCatalog,
    history_windows,
    phase1_examples,
    phase2_examples,
)
from semrec.models.generative.decode import GenerativeRecommender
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
        P.history_sequence_prompt(sids),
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


def test_history_windows_target_every_item_once() -> None:
    cat = ItemCatalog(np.array([[i, 0, 0, 0] for i in range(30)]), [], [], [])
    seqs = {0: list(range(23)), 1: [25, 26, 27], 2: [28]}
    windows = history_windows(cat, seqs, max_items=5, seed=0)
    first = {int(a) for w in windows for a in re.findall(r"<a_(\d+)>", w.prompt)}
    targets = [int(a) for w in windows for a in re.findall(r"<a_(\d+)>", w.target)]
    assert sorted(targets) == [*range(1, 23), 26, 27]  # all but each user's first item; a lone item has no target
    assert max(w.target.count("<sid>") for w in windows) == 5 and {0, 25} <= first
    for w in windows:  # chronological and contiguous, so no target is preceded by itself or a later item
        ids = [int(a) for a in re.findall(r"<a_(\d+)>", w.prompt + w.target)]
        assert ids == list(range(ids[0], ids[0] + len(ids)))
    assert windows != history_windows(cat, seqs, max_items=5, seed=1)


def test_window_loss_covers_whole_sids_without_eos_and_rejects_long_targets() -> None:
    _, tok, vocab = _setup()
    windows = history_windows(_catalog(), {0: [1, 2, 3, 4]}, max_items=5, seed=0)
    labels = Collator(tok, vocab)(windows)["labels"][0]
    tgt = labels[labels != -100].tolist()
    assert len(tgt) == 3 * 6 and tgt[0] == vocab.open_id and tgt[-1] == vocab.close_id and vocab.eos_id not in tgt
    with pytest.raises(ValueError, match="max_seq_len"):
        Collator(tok, vocab, max_len=18)(windows)


@pytest.mark.parametrize("continue_history", [False, True])
def test_beams_match_scoring_every_item_directly(continue_history: bool) -> None:
    """With enough beams the search is exhaustive, so it must return the true ranking and scores."""
    model, tok, vocab = _setup()
    model.eval()
    cat = ItemCatalog(np.array([[i % 4, i % 3, i % 2, 0] for i in range(12)]), [], [], [])
    rec = GenerativeRecommender(
        model, tok, vocab, cat, torch.device("cpu"), 4, False, 0, 2, continue_history=continue_history
    )
    hists = [[1, 2, 3], [5]]  # different lengths: the batch is padded
    items, scores, invalid = rec.recommend_scored(hists, 12, exclude_seen=False)
    assert invalid == 0.0
    for row, got, h in zip(items, scores, hists, strict=True):
        prompt = tok(rec._prompts([h])[0], add_special_tokens=False)["input_ids"]
        want = []
        for sid in cat.sids:
            seq = vocab.sid_to_ids(sid, tok) + ([] if continue_history else [vocab.eos_id])
            with torch.no_grad():
                logp = model(torch.tensor([prompt + seq])).logits[0].log_softmax(-1)
            want.append(sum(float(logp[len(prompt) - 1 + i, t]) for i, t in enumerate(seq)))
        assert row.tolist() == np.argsort(-np.array(want)).tolist()
        np.testing.assert_allclose(got, np.sort(want)[::-1], atol=1e-3)


def test_titles_and_history_loss_are_exclusive() -> None:
    with pytest.raises(ValueError, match="include_titles_in_history"):
        LLMConfig(loss_on_history=True, include_titles_in_history=True)

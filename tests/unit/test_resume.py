"""Interrupted training continues from its checkpoint and ends with the same weights."""

from pathlib import Path

import numpy as np
import pytest
import torch

from semrec.artifacts.store import RESUME_DIR, ResumeMirror
from semrec.config.schema import LLMConfig
from semrec.models.generative import train
from semrec.models.generative.datasets import ItemCatalog, phase1_examples, phase2_examples
from semrec.tracking import NoopTracker
from semrec.utils import device as device_utils

CFG = LLMConfig(
    tiny=True, tiny_hidden=16, device="cpu", batch_size=2, grad_accum=2, max_prompt_items=3, eval_every=3, lr=1e-3
)


class KilledError(RuntimeError):
    """Stands in for an out-of-memory error or a lost session."""


class DyingTracker(NoopTracker):
    """Raises when the given phase logs the given step."""

    def __init__(self, phase: str, step: int) -> None:
        super().__init__()
        self.phase, self.at = phase, step

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if step == self.at and f"{self.phase}/loss" in metrics:
            raise KilledError
        super().log_metrics(metrics, step)


def _train(
    out: Path, tracker: NoopTracker, mirror: ResumeMirror | None = None
) -> tuple[dict[str, float], dict[str, torch.Tensor], NoopTracker]:
    codes = np.stack([np.arange(24) % 4, np.arange(24) // 4 % 4, np.arange(24) // 16, np.zeros(24, int)], axis=1)
    cat = ItemCatalog(codes, [f"text {i}" for i in range(24)], [f"title {i}" for i in range(24)], [2000] * 24)
    seqs = {u: [(u + i) % 24 for i in range(8)] for u in range(5)}
    out.mkdir(exist_ok=True)
    metrics, model, _, _ = train.train_generative(
        CFG, 0, codes, 4, cat, phase1_examples(cat, 0.5, 1.0, 0), phase2_examples(cat, seqs, 6, 3, False, 0),
        None, tracker, out, mirror,
    )  # fmt: skip
    return metrics, model.state_dict(), tracker


@pytest.fixture(autouse=True)
def _frequent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "CHECKPOINT_EVERY", 2)
    monkeypatch.setattr(train, "LOG_EVERY", 1)


@pytest.mark.parametrize(("phase", "step"), [("phase1", 5), ("phase2", 1), ("phase2", 6)])
def test_resumed_training_matches_uninterrupted(tmp_path: Path, phase: str, step: int) -> None:
    want_metrics, want, _ = _train(tmp_path / "a", NoopTracker())
    with pytest.raises(KilledError):
        _train(tmp_path / "b", DyingTracker(phase, step))
    got_metrics, got, tracker = _train(tmp_path / "b", NoopTracker())
    for k, v in want.items():
        torch.testing.assert_close(got[k], v, msg=k)
    assert got_metrics["phase1_steps"] == want_metrics["phase1_steps"]
    assert got_metrics["phase2_final_loss"] == pytest.approx(want_metrics["phase2_final_loss"], rel=1e-4)
    logged = [s for name, _, s in tracker.metrics if name == f"{phase}/loss"]
    assert logged[0] == (step - 1) // 2 * 2 + 1  # continues after the last even step


def test_training_continues_on_another_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ResumeMirror, "EVERY_S", 0.0)
    _, want, _ = _train(tmp_path / "a", NoopTracker())
    mirror = ResumeMirror(tmp_path / "drive" / "h.resume.tar")
    with pytest.raises(KilledError):
        _train(tmp_path / "vm1", DyingTracker("phase2", 6), mirror)
    (tmp_path / "vm2").mkdir()
    assert mirror.restore(tmp_path / "vm2" / RESUME_DIR)
    metrics, got, tracker = _train(tmp_path / "vm2", NoopTracker(), mirror)
    for k, v in want.items():
        torch.testing.assert_close(got[k], v, msg=k)
    steps = [(name, s) for name, _, s in tracker.metrics if name.endswith("/loss")]
    assert steps[0] == ("phase2/loss", 5) and metrics["phase1_steps"] == 6  # phase 1 is not repeated


def test_autocast_needs_native_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert not device_utils.use_autocast(True, cuda)  # T4: emulated only, so train in fp32
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert device_utils.use_autocast(True, cuda) and not device_utils.use_autocast(False, cuda)
    assert device_utils.use_autocast(True, torch.device("mps"))
    assert not device_utils.use_autocast(True, torch.device("cpu"))

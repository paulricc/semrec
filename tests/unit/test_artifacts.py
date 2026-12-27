from collections.abc import Callable
from pathlib import Path

import pytest

from semrec.artifacts import RESUME_DIR, ArtifactStore, Manifest, stage_hash
from semrec.artifacts.store import ResumeMirror
from semrec.config import load_config
from semrec.tracking import NoopTracker


def test_hash_depends_on_config_and_upstream() -> None:
    a = stage_hash("s", {"x": 1}, {"u": "a"})
    assert a == stage_hash("s", {"x": 1}, {"u": "a"})
    assert a != stage_hash("s", {"x": 2}, {"u": "a"}) and a != stage_hash("s", {"x": 1}, {"u": "b"})


def test_run_stage_is_idempotent_unless_forced(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    calls: list[int] = []

    def fn(out: Path) -> dict[str, int]:
        calls.append(1)
        (out / "f.txt").write_text("x")
        return {"n": 1}

    r1 = store.run_stage("s", {"a": 1}, {}, fn)
    r2 = store.run_stage("s", {"a": 1}, {}, fn)
    assert not r1.cached and r2.cached and len(calls) == 1 and r1.path == r2.path
    store.run_stage("s", {"a": 1}, {}, fn, force=True)
    assert len(calls) == 2
    m = Manifest.read(r1.path)
    assert (m.stage == "s" and m.outputs == ["f.txt", "manifest.json"]) or "f.txt" in m.outputs


def test_failed_stage_leaves_no_artifact(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)

    def boom(out: Path) -> None:
        raise RuntimeError("x")

    try:
        store.run_stage("s", {}, {}, boom)
    except RuntimeError:
        pass
    h = stage_hash("s", {}, {})
    assert not (store.path_for("s", h) / "manifest.json").exists()


def test_noop_tracker_records_in_memory() -> None:
    t = NoopTracker()
    with t.run("x", nested=True):
        t.log_params({"a": 1})
        t.log_metrics({"m": 2.0}, step=3)
    assert t.params == {"a": 1} and t.metrics == [("m", 2.0, 3)]


def test_restart_keeps_only_resume_files(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    seen: list[list[str]] = []

    def fn(out: Path) -> None:
        seen.append(sorted(p.name for p in out.iterdir()))
        (out / RESUME_DIR).mkdir(exist_ok=True)
        (out / RESUME_DIR / "ckpt.pt").write_text("state")
        (out / "partial.txt").write_text("x")
        if len(seen) == 1:
            raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        store.run_stage("s", {}, {}, fn)
    r = store.run_stage("s", {}, {}, fn)
    assert seen == [[], [RESUME_DIR]]
    assert not (r.path / RESUME_DIR).exists() and RESUME_DIR not in Manifest.read(r.path).outputs
    store.run_stage("s", {}, {}, fn, force=True)
    assert seen[2] == []


def _write_one(out: Path) -> None:
    (out / "f.txt").write_text("x")


def _must_not_run(out: Path) -> None:
    raise AssertionError("stage should have been restored")


def test_finished_stage_is_restored_from_mirror(tmp_path: Path) -> None:
    mirror = tmp_path / "drive"
    first = ArtifactStore(tmp_path / "vm1", mirror).run_stage("s", {}, {}, _write_one)
    assert (mirror / "s" / first.hash / "manifest.json").exists()
    r = ArtifactStore(tmp_path / "vm2", mirror).run_stage("s", {}, {}, _must_not_run)
    assert r.cached and (r.path / "f.txt").read_text() == "x"


def test_incomplete_mirror_copy_is_not_restored(tmp_path: Path) -> None:
    mirror = tmp_path / "drive"
    first = ArtifactStore(tmp_path / "vm1", mirror).run_stage("s", {}, {}, _write_one)
    (mirror / "s" / first.hash / "f.txt").unlink()
    r = ArtifactStore(tmp_path / "vm2", mirror).run_stage("s", {}, {}, _write_one)
    assert not r.cached and (mirror / "s" / first.hash / "f.txt").exists()


def _dies_after_checkpoint(mirror: Path) -> Callable[[Path], None]:
    def fn(out: Path) -> None:
        (out / RESUME_DIR / "best").mkdir(parents=True)
        (out / RESUME_DIR / "ckpt.pt").write_text("step 100")
        (out / RESUME_DIR / "best" / "w").write_text("weights")
        assert ResumeMirror.for_output(mirror, out).save(out / RESUME_DIR, force=True)
        raise RuntimeError("Colab disconnected")

    return fn


def test_checkpoint_survives_a_lost_machine(tmp_path: Path) -> None:
    mirror = tmp_path / "drive"
    with pytest.raises(RuntimeError):
        ArtifactStore(tmp_path / "vm1", mirror).run_stage("s", {}, {}, _dies_after_checkpoint(mirror))
    seen: list[str] = []

    def fn(out: Path) -> None:
        seen.extend(sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()))

    r = ArtifactStore(tmp_path / "vm2", mirror).run_stage("s", {}, {}, fn)
    assert seen == [f"{RESUME_DIR}/best/w", f"{RESUME_DIR}/ckpt.pt"]
    assert not list(mirror.rglob("*.tar")) and (mirror / "s" / r.hash / "manifest.json").exists()


@pytest.mark.parametrize("keep", [0, 700, 0.5])
def test_cut_off_mirrored_checkpoint_is_ignored(tmp_path: Path, keep: float) -> None:
    src = tmp_path / RESUME_DIR
    src.mkdir()
    (src / "ckpt.pt").write_bytes(b"x" * 20_000)
    m = ResumeMirror(tmp_path / "drive" / "h.resume.tar")
    assert m.save(src, force=True)
    data = m.path.read_bytes()
    m.path.write_bytes(data[: int(keep * len(data)) if keep < 1 else int(keep)])
    out = tmp_path / "vm2" / RESUME_DIR
    out.parent.mkdir()
    assert not m.restore(out) and not list(out.parent.iterdir())


def test_checkpoint_mirror_is_throttled_and_never_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / RESUME_DIR
    src.mkdir()
    m = ResumeMirror(tmp_path / "drive" / "h.resume.tar")
    assert not m.save(src)  # too soon
    monkeypatch.setattr(ResumeMirror, "EVERY_S", 0.0)
    assert m.save(src) and m.restore(tmp_path / "back")
    (tmp_path / "file").write_text("")
    assert not ResumeMirror(tmp_path / "file" / "h.resume.tar").save(src, force=True)  # e.g. Drive is gone


def test_finished_dev_runs_keep_their_hashes() -> None:
    """These runs took hours on a laptop and on Colab. New config fields must not orphan them."""
    cfg = load_config("dev")
    data = stage_hash("data", {"data": cfg.data.model_dump(), "seed": 0}, {})
    base = {"eval": cfg.eval.hash_view(), "split": "loo", "seed": 0}
    ease = stage_hash("run", {**base, "model": "ease", "ease": cfg.ease.model_dump()}, {"data": data})
    gen = stage_hash(
        "run",
        {**base, "llm": cfg.llm.hash_view(), "sid": cfg.sid.model_dump(), "model": "generative", "run_seed": 0},
        {"data": data, "embed": "b4af65283726", "sid": "39e3f6dcc5b8"},
    )
    assert (data, ease, gen) == ("a8c492dafd49", "6ff52d5fe25c", "eb14a87eca62")

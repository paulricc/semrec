from pathlib import Path

from semrec.artifacts import ArtifactStore, Manifest, stage_hash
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

import json
from pathlib import Path

import numpy as np

from semrec.judge.evaluate import (
    JudgeInputs,
    cohens_kappa,
    kendall_tau,
    render_judge_markdown,
    run_judge,
)
from semrec.judge.judges import HeuristicJudge, LLMJudge, parse_json_object
from semrec.judge.rubric import ItemView, pairwise_prompt, pointwise_prompt


class FakeBackend:
    name = "fake"

    def __init__(self, replies: list[str]) -> None:
        self.replies, self.calls = replies, 0

    def complete(self, system: str, user: str) -> str:
        r = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return r


H = [ItemView("A", 2000, ("Action",)), ItemView("B", 2001, ("Action", "Sci-Fi"))]
GOOD = [ItemView("C", 2002, ("Action",))] * 3
BAD = [ItemView("D", 2003, ("Romance",))] * 3


def test_parse_json_object_variants() -> None:
    assert parse_json_object('noise {"a": 1} tail') == {"a": 1}
    assert parse_json_object("no json") is None and parse_json_object("{bad") is None


def test_prompts_hide_nothing_but_target_and_have_both_lists() -> None:
    p = pairwise_prompt(H, GOOD, BAD)
    assert "List A" in p and "List B" in p and "A (2000) - Action" in p
    assert "Respond as JSON" in pointwise_prompt(H, GOOD)


def test_llm_judge_parses_retries_and_counts_failures(tmp_path: Path) -> None:
    ok = json.dumps({"relevance": 4, "diversity": 3, "overall": 4, "reason": "fine"})
    j = LLMJudge(FakeBackend(["garbage", ok]), max_retries=2, cache_path=tmp_path / "c.jsonl")
    v = j.pointwise(H, GOOD)
    assert v is not None and v.overall == 4 and j.failures == 0
    j2 = LLMJudge(FakeBackend(["garbage"]), max_retries=1)
    assert j2.pointwise(H, GOOD) is None and j2.failures == 1
    j3 = LLMJudge(FakeBackend([json.dumps({"relevance": 9, "diversity": 1, "overall": 1})]), max_retries=0)
    assert j3.pointwise(H, GOOD) is None  # out-of-range score rejected by validation


def test_llm_judge_disk_cache_prevents_recalls(tmp_path: Path) -> None:
    ok = json.dumps({"winner": "A"})
    be = FakeBackend([ok])
    cache = tmp_path / "c.jsonl"
    assert LLMJudge(be, cache_path=cache).pairwise(H, GOOD, BAD) == "A"
    be2 = FakeBackend(["should not be called"])
    assert LLMJudge(be2, cache_path=cache).pairwise(H, GOOD, BAD) == "A" and be2.calls == 0


def test_pairwise_parsing() -> None:
    assert LLMJudge(FakeBackend(['{"winner": "tie"}'])).pairwise(H, GOOD, BAD) == "tie"
    assert LLMJudge(FakeBackend(['{"winner": "B"}'])).pairwise(H, GOOD, BAD) == "B"
    assert LLMJudge(FakeBackend(['{"winner": "zzz"}']), max_retries=0).pairwise(H, GOOD, BAD) is None


def test_heuristic_judge_prefers_on_genre_list() -> None:
    j = HeuristicJudge()
    assert j.pairwise(H, GOOD, BAD) == "A" and j.pairwise(H, BAD, GOOD) == "B"
    assert j.pointwise(H, GOOD).relevance > j.pointwise(H, BAD).relevance  # type: ignore[union-attr]


def test_position_bias_is_detected_by_swap_consistency() -> None:
    class AlwaysA(HeuristicJudge):
        name = "always-a"

        def pairwise(self, history, a, b):  # type: ignore[no-untyped-def,override]
            return "A"

    inp = JudgeInputs([0, 1], {0: H, 1: H}, {"x": {0: GOOD, 1: GOOD}, "y": {0: BAD, 1: BAD}}, {"x": 0.5, "y": 0.1})
    res = run_judge(AlwaysA(), inp, [("x", "y")], seed=0, resamples=50)
    pw = res["pairwise"]["x_vs_y"]
    assert pw["win_rate"] == 0.5 and pw["position_consistency"] == 0.0  # pure position bias -> ties
    honest = run_judge(HeuristicJudge(), inp, [("x", "y")], seed=0, resamples=50)
    assert (
        honest["pairwise"]["x_vs_y"]["win_rate"] == 1.0 and honest["pairwise"]["x_vs_y"]["position_consistency"] == 1.0
    )
    assert "x vs y" in render_judge_markdown(honest)


def test_agreement_statistics() -> None:
    assert cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == 1.0
    assert abs(cohens_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"])) < 1e-9
    assert kendall_tau([1, 2, 3], [10, 20, 30]) == 1.0 and kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0
    assert np.isnan(cohens_kappa([], []))

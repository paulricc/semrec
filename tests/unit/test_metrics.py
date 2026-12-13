import numpy as np

from semrec.eval.metrics import (
    beyond_accuracy,
    gini_index,
    per_user_metrics,
    target_ranks,
    topk_from_scores,
)


def test_ndcg_recall_mrr_hand_computed() -> None:
    ranked = np.array([[5, 1, 2], [3, 4, 5], [9, 8, 7]])
    targets = np.array([5, 5, 0])  # ranks 0, 2, miss
    m = per_user_metrics(ranked, targets, [1, 3])
    assert m["recall@1"].tolist() == [1.0, 0.0, 0.0]
    assert m["recall@3"].tolist() == [1.0, 1.0, 0.0]
    assert np.allclose(m["ndcg@3"], [1.0, 1 / np.log2(4), 0.0])
    assert np.allclose(m["mrr"], [1.0, 1 / 3, 0.0])


def test_target_ranks_missing() -> None:
    assert target_ranks(np.array([[1, 2]]), np.array([7])).tolist() == [-1]


def test_topk_ties_broken_by_item_id() -> None:
    scores = np.array([[1.0, 1.0, 1.0, 0.5]])
    assert topk_from_scores(scores, 3).tolist() == [[0, 1, 2]]


def test_topk_k_larger_than_catalog_is_padded() -> None:
    out = topk_from_scores(np.array([[0.1, 0.9]]), 5)
    assert out.tolist() == [[1, 0, -1, -1, -1]]


def test_topk_masked_items_never_returned() -> None:
    out = topk_from_scores(np.array([[-np.inf, 2.0, -np.inf]]), 3)
    assert out.tolist() == [[1, -1, -1]]


def test_gini_extremes() -> None:
    assert gini_index(np.array([5, 5, 5, 5])) < 1e-9
    assert gini_index(np.array([0, 0, 0, 10])) > 0.7
    assert gini_index(np.zeros(4)) == 0.0


def test_beyond_accuracy() -> None:
    ranked = np.array([[0, 1], [0, 2]])
    out = beyond_accuracy(ranked, n_items=4, train_pop=np.array([10, 1, 1, 0]), k=2)
    assert out["coverage@2"] == 0.75
    assert out["avg_pop@2"] == (10 + 1 + 10 + 1) / 4

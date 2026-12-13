import numpy as np

from semrec.eval.bootstrap import bootstrap_indices, mean_ci, paired_bootstrap


def test_ci_contains_mean_and_is_seeded() -> None:
    x = np.random.default_rng(0).random(200)
    idx = bootstrap_indices(200, 500, 1)
    ci = mean_ci(x, idx)
    assert ci.lo <= ci.mean <= ci.hi
    assert np.array_equal(idx, bootstrap_indices(200, 500, 1))


def test_paired_detects_difference_and_null() -> None:
    rng = np.random.default_rng(0)
    a = rng.random(300)
    idx = bootstrap_indices(300, 1000, 0)
    assert paired_bootstrap(a + 0.2, a, idx).p_value < 0.01
    assert paired_bootstrap(a, a.copy(), idx).p_value > 0.5

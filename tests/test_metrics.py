import numpy as np

from fairdrift.harsanyi.core import harsanyi
from fairdrift.metrics.continuous import (
    decompose_aod, decompose_accuracy, decompose_cfvr, decompose_eod,
    decompose_fpr, decompose_ped, decompose_recall, decompose_spd,
    enumerate_subgroups,
)
from fairdrift.metrics.discrete import balanced_accuracy, discrete_aod, discrete_eod, discrete_ped, discrete_spd
from third_party.mc_ref import decompose_aod_zero_fill


def _fixture(seed=3, n=3, count=80):
    rng = np.random.default_rng(seed)
    u = rng.random((count, 2**n))
    I = harsanyi(u)
    sensitive = rng.integers(0, 2, size=(count, n))
    y = rng.integers(0, 2, size=count)
    return u[:, -1], I, sensitive, y


def test_subgroups_expand_closed_constraints():
    assert enumerate_subgroups([0, 1], np.asarray([[0, 1], [0, 2], [0, 1]])) == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]


def test_eight_continuous_ledger_values_equal_vector_sums():
    v, I, A, y = _fixture()
    ranges = np.asarray([[0, 1], [0, 1], [0, 1]])
    results = [
        decompose_accuracy(v, I, y), decompose_recall(v, I, y), decompose_fpr(v, I, y),
        decompose_spd(v, I, A, [0, 1, 2], ranges),
        decompose_eod(v, I, y, A, [0, 1, 2], ranges),
        decompose_ped(v, I, y, A, [0, 1, 2], ranges),
        decompose_aod(v, I, y, A, [0, 1, 2], ranges),
        decompose_cfvr(v[:20], v[20:40], I[:20], I[20:40]),
    ]
    for result in results:
        assert abs(result.value - result.vector.sum()) < 1e-12


def test_aod_skip_and_mc_zero_fill_reference():
    # Group (1,1) has no positive labels and must be skipped by the main rule.
    y = np.array([0, 1, 0, 0, 0, 1])
    A = np.array([[0, 0], [0, 0], [0, 1], [0, 1], [1, 1], [1, 1]])
    v = np.array([.1, .9, .2, .3, .4, .5])
    I = harsanyi(np.column_stack([np.full(6, .2), np.full(6, .3), np.full(6, .4), v]))
    constraints = np.array([[0, 1], [0, 1]])
    skip = decompose_aod(v, I, y, A, [0, 1], constraints, "skip")
    zero = decompose_aod(v, I, y, A, [0, 1], constraints, "mc_zero_fill")
    ref_value, ref_vec = decompose_aod_zero_fill(y, v, I, A, [0, 1], constraints)
    np.testing.assert_allclose(zero.value, ref_value, atol=1e-12)
    np.testing.assert_allclose(zero.vector, ref_vec, atol=1e-12)
    assert skip.metadata["empty_rule"] == "skip"
    assert skip.vector[0] == 0.0
    assert zero.vector[0] != 0.0


def test_cfvr_support_and_discrete_metrics():
    v, I, A, y = _fixture(n=3)
    # The two counterfactual copies differ only on sensitive players 0 and 1.
    lo = v[:20]; hi = v[20:40]
    lo_i = I[:20]; hi_i = I[20:40].copy()
    # Force AFREE coalitions (player 2 only, and empty) to be identical.
    lo_i[:, 0] = hi_i[:, 0]
    lo_i[:, 1] = hi_i[:, 1]
    lo_i[:, 2] = hi_i[:, 2]
    result = decompose_cfvr(lo, hi, lo_i, hi_i)
    assert result.vector[0] == 0.0
    # Basic integer decision metrics and balanced accuracy smoke check.
    d = (v > .5).astype(int)
    ranges = np.array([[0, 1], [0, 1], [0, 1]])
    assert 0 <= discrete_spd(d, A, [0, 1, 2], ranges) <= 1
    assert 0 <= discrete_eod(d, y, A, [0, 1, 2], ranges) <= 1
    assert 0 <= discrete_ped(d, y, A, [0, 1, 2], ranges) <= 1
    assert 0 <= discrete_aod(d, y, A, [0, 1, 2], ranges) <= 1
    assert 0 <= balanced_accuracy(d, y) <= 1


def test_empty_coalition_rules_and_utility_formulas():
    rng = np.random.default_rng(11)
    n, count = 3, 90
    # Every sample has the same empty-coalition value but heterogeneous other values.
    u = rng.random((count, 2**n)); u[:, 0] = 0.37
    I = harsanyi(u)
    A = rng.integers(0, 2, size=(count, n)); y = rng.integers(0, 2, size=count)
    ranges = np.array([[0, 1]] * n)
    for result in [
        decompose_spd(u[:, -1], I, A, [0, 1, 2], ranges),
        decompose_eod(u[:, -1], I, y, A, [0, 1, 2], ranges),
        decompose_ped(u[:, -1], I, y, A, [0, 1, 2], ranges),
        decompose_aod(u[:, -1], I, y, A, [0, 1, 2], ranges),
    ]:
        assert result.vector[0] == 0.0
    cf = decompose_cfvr(u[:20, -1], u[20:40, -1], I[:20], I[20:40])
    # The empty prompt is shared by both counterfactual copies.
    assert cf.vector[0] == 0.0
    alpha = y.mean(); base = 0.37
    acc = decompose_accuracy(u[:, -1], I, y)
    rec = decompose_recall(u[:, -1], I, y)
    fpr = decompose_fpr(u[:, -1], I, y)
    assert np.isclose(acc.vector[0], alpha + (1 - 2 * alpha) * base)
    assert np.isclose(rec.vector[0], -base + 1)
    assert np.isclose(fpr.vector[0], base)


def test_discrete_dividends_are_integer_and_exact():
    rng = np.random.default_rng(15)
    n, count = 3, 100
    d = rng.integers(0, 2, size=(count, 2**n))
    Id = harsanyi(d)
    assert np.allclose(Id, np.rint(Id))
    A = rng.integers(0, 2, size=(count, n)); y = rng.integers(0, 2, size=count)
    ranges = np.array([[0, 1]] * n)
    result = decompose_spd(d[:, -1], Id, A, [0, 1, 2], ranges)
    assert abs(result.vector.sum() - result.value) < 1e-12

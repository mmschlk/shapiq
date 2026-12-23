"""Regression tests for efficiency-preserving L1 feature selection in KernelSHAP."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq import ExactComputer, KernelSHAP
from shapiq.approximator.regression.kernelshap import _sparse_shapley_regression


@pytest.mark.parametrize("alpha", [-1, np.nan, np.inf, True, None, "high"])
def test_invalid_alpha(alpha):
    """Reject invalid penalties at construction rather than during model evaluation."""
    with pytest.raises(ValueError, match="l1_alpha"):
        KernelSHAP(n=3, l1_alpha=alpha)


def test_l1_selects_and_refits_sparse_additive_game():
    """Recover positive and negative effects without shrinkage at a limited budget."""
    coefficients = np.zeros(50)
    coefficients[[2, 9, 38]] = [4, -2, 1.5]
    queries = 0

    def game(coalitions):
        nonlocal queries
        queries += len(coalitions)
        return 3 + coalitions @ coefficients

    values = KernelSHAP(n=50, l1_alpha=0.05, random_state=42).approximate(80, game)
    actual = np.array([values[(i,)] for i in range(50)])
    np.testing.assert_allclose(actual, coefficients, atol=1e-10)
    assert np.count_nonzero(actual) == 3
    assert values.baseline_value == 3
    assert values.estimated
    assert queries == 80
    assert actual.sum() == pytest.approx(coefficients.sum())


def test_l1_disabled_preserves_default_and_full_enumeration():
    """Neither an explicit zero penalty nor full enumeration changes the old API."""
    def game(coalitions):
        return 1.5 + coalitions @ np.arange(1, 6) + 2 * coalitions[:, 0] * coalitions[:, 1]

    default = KernelSHAP(n=5, random_state=42).approximate(15, game)
    disabled = KernelSHAP(n=5, l1_alpha=0, random_state=42).approximate(15, game)
    np.testing.assert_array_equal(default.values, disabled.values)

    dense_full = KernelSHAP(n=5, random_state=42).approximate(32, game)
    l1_full = KernelSHAP(n=5, l1_alpha=1000, random_state=42).approximate(32, game)
    exact = ExactComputer(game, n_players=5)("SV", order=1)
    np.testing.assert_array_equal(l1_full.values, dense_full.values)
    np.testing.assert_allclose(
        [l1_full[(i,)] for i in range(5)], [exact[(i,)] for i in range(5)], atol=1e-7
    )
    assert not l1_full.estimated


@pytest.mark.parametrize("pairing", [False, True])
def test_l1_efficiency_and_determinism_on_nonadditive_game(pairing):
    """Preserve the grand-coalition difference with signed, nonlinear responses."""
    def game(coalitions):
        return -3 + 2 * coalitions[:, 1] - 4 * coalitions[:, 3] * coalitions[:, 5]

    kwargs = {"n": 12, "l1_alpha": 0.1, "random_state": 3, "pairing_trick": pairing}
    values = KernelSHAP(**kwargs).approximate(25, game)
    repeat = KernelSHAP(**kwargs).approximate(25, game)
    np.testing.assert_array_equal(values.values, repeat.values)
    assert values.baseline_value == -3
    assert np.isfinite(values.values).all()
    assert sum(values[(i,)] for i in range(12)) == pytest.approx(-2, abs=1e-12)


def test_two_query_budget_gives_minimum_norm_allocation():
    """Without interior coalitions, efficiency is the only identifiable constraint."""
    values = KernelSHAP(n=6, l1_alpha=1).approximate(2, lambda x: 7 - x.sum(axis=1))
    np.testing.assert_allclose([values[(i,)] for i in range(6)], np.full(6, -1))
    assert values.baseline_value == 7


def test_constant_game_and_zero_difference():
    """A constant game has zero attributions even with regularization."""
    values = KernelSHAP(n=6, l1_alpha=0.1).approximate(12, lambda x: np.full(len(x), 2.5))
    np.testing.assert_array_equal([values[(i,)] for i in range(6)], np.zeros(6))
    assert values.baseline_value == 2.5


def test_zero_total_does_not_remove_cancelling_effects():
    """A zero grand-coalition difference can still have important signed effects."""
    coefficients = np.array([3, -3, 0, 0, 0, 0])
    values = KernelSHAP(n=6, l1_alpha=0.01, random_state=42).approximate(
        30, lambda x: x @ coefficients
    )
    np.testing.assert_allclose([values[(i,)] for i in range(6)], coefficients, atol=1e-10)


def test_empty_support_with_nonzero_difference_falls_back_to_full_support():
    """Do not assign the whole difference to an arbitrary feature after selection."""
    X = np.array([[1, 1, 0], [0, 0, 1]], dtype=float)
    y = np.array([3.0, 1.0])
    result = _sparse_shapley_regression(X, y, np.ones(2), difference=4, alpha=1e3)
    np.testing.assert_allclose(result, [1.5, 1.5, 1], atol=1e-12)


def test_empty_support_with_zero_difference_is_feasible():
    """A completely suppressed support is feasible when efficiency requires zero."""
    result = _sparse_shapley_regression(
        np.eye(2), np.array([1.0, -1.0]), np.ones(2), difference=0, alpha=1e3
    )
    np.testing.assert_array_equal(result, np.zeros(2))


def test_constrained_refit_matches_independent_kkt_solution():
    """Check the WLS solution against the equality-constrained normal equations."""
    rng = np.random.default_rng(42)
    X = rng.integers(0, 2, size=(20, 4)).astype(float)
    y = rng.normal(size=20)
    weights = rng.uniform(0.1, 2, size=20)
    difference = 4.5
    gram = X.T @ (weights[:, None] * X)
    KKT = np.block([[gram, np.ones((4, 1))], [np.ones((1, 4)), np.zeros((1, 1))]])
    rhs = np.concatenate((X.T @ (weights * y), [difference]))
    expected = np.linalg.solve(KKT, rhs)[:4]
    # The intentionally large penalty forces the documented full-support fallback.
    actual = _sparse_shapley_regression(X, y, weights, difference, alpha=1e6)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    assert actual.sum() == pytest.approx(difference, abs=1e-12)


def test_nonfinite_game_rejected():
    """Fail clearly before fitting Lasso on invalid game outputs."""
    with pytest.raises(ValueError, match="finite"):
        KernelSHAP(n=5, l1_alpha=1).approximate(8, lambda x: np.full(len(x), np.nan))

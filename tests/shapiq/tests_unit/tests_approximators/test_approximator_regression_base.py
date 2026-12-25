"""This module contains all tests regarding the base Regression approximator."""

from __future__ import annotations

from typing import get_args
from unittest.mock import patch

import numpy as np
import pytest

from shapiq.approximator.regression import Regression
from shapiq.approximator.regression.base import ValidRegressionIndices, solve_regression


def test_basic_functions():
    """Tests the initialization of the Regression approximator."""
    for index in set(get_args(ValidRegressionIndices)):
        _ = Regression(n=7, max_order=2, index=index)

    with pytest.raises(ValueError):
        _ = Regression(n=7, max_order=2, index="wrong_index")


def test_solve_regression_full_rank_fast_path():
    """The fast path on a well-conditioned full-rank system returns the correct solution."""
    rng = np.random.default_rng(0)
    n_rows, n_cols = 20, 4
    X = rng.standard_normal((n_rows, n_cols))
    true_coef = np.array([1.0, -2.0, 3.0, -1.5])
    y = X @ true_coef
    weights = np.ones(n_rows)

    with patch.object(np.linalg, "lstsq", side_effect=AssertionError("Unexpected SVD fallback")):
        result = solve_regression(X=X, y=y, kernel_weights=weights, use_svd=False)
    np.testing.assert_allclose(result, true_coef, atol=1e-8)


def test_solve_regression_rank_deficient_falls_back_to_lstsq():
    """use_svd=False with a rank-deficient Gram matrix must fall back to lstsq without crashing.

    When two columns of X are identical the Gram matrix is singular (rank < n_cols),
    so np.linalg.solve would raise LinAlgError. The guard must detect this and fall
    back to lstsq, returning a finite result.
    """
    rng = np.random.default_rng(1)
    n_rows, n_cols = 20, 4
    X = rng.standard_normal((n_rows, n_cols))
    X[:, 2] = X[:, 1]  # make column 2 identical to column 1 → rank-deficient Gram matrix
    y = rng.standard_normal(n_rows)
    weights = np.ones(n_rows)

    result = solve_regression(X=X, y=y, kernel_weights=weights, use_svd=False)
    expected = solve_regression(X, y, weights, use_svd=True)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_solve_regression_gram_nan_guard():
    """A genuinely non-finite weighted design returns all-NaN, not a LAPACK error."""
    rng = np.random.default_rng(2)
    n_rows, n_cols = 10, 3
    X = rng.standard_normal((n_rows, n_cols))
    y = rng.standard_normal(n_rows)
    weights = np.ones(n_rows)
    weights[0] = np.inf  # causes Inf in WX → Inf in Gram matrix

    result = solve_regression(X=X, y=y, kernel_weights=weights, use_svd=False)
    assert result.shape == (n_cols,)
    assert np.all(np.isnan(result)), f"Expected all-NaN, got {result}"


def test_solve_regression_underdetermined_no_svd():
    """use_svd=False with fewer rows than columns (underdetermined) falls back to lstsq.

    The rank check (X.shape[0] < X.shape[1]) triggers lstsq, which returns the
    minimum-norm solution. The result must be finite.
    """
    rng = np.random.default_rng(3)
    n_rows, n_cols = 3, 6  # underdetermined: more unknowns than equations
    X = rng.standard_normal((n_rows, n_cols))
    y = rng.standard_normal(n_rows)
    weights = np.ones(n_rows)

    result = solve_regression(X=X, y=y, kernel_weights=weights, use_svd=False)
    assert result.shape == (n_cols,)
    assert np.all(np.isfinite(result)), f"Expected finite result, got {result}"


@pytest.mark.parametrize("zero_weight_rows", [False, True])
def test_underdetermined_regression_returns_minimum_norm(zero_weight_rows):
    """A nearly singular Gram solve can succeed but return an arbitrary large solution."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4, 9))
    y = rng.normal(size=4)
    weights = np.exp(rng.normal(size=4))
    if zero_weight_rows:
        X = np.vstack((X, rng.normal(size=(10, 9))))
        y = np.concatenate((y, rng.normal(size=10)))
        weights = np.concatenate((weights, np.zeros(10)))

    expected = solve_regression(X, y, weights, use_svd=True)
    result = solve_regression(X, y, weights)

    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X[weights > 0] @ result, y[weights > 0], atol=1e-12)


@pytest.mark.parametrize("perturbation", [1e-5, 1e-6, 1e-9])
def test_ill_conditioned_regression_matches_svd(perturbation):
    """Even Gram matrices that do not trigger LinAlgWarning can lose accuracy."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 4))
    X[:, 3] = X[:, 1] + perturbation * rng.normal(size=30)
    y = X @ np.arange(1.0, 5.0)
    weights = np.ones(30)

    expected = solve_regression(X, y, weights, use_svd=True)
    result = solve_regression(X, y, weights)

    np.testing.assert_allclose(result, expected, rtol=1e-7, atol=1e-7)


def test_solve_regression_overflowed_gram_falls_back_to_finite_design():
    """Finite inputs can overflow the Gram matrix but not the weighted design."""
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    weights = np.full(3, 1e308)
    coefficients = np.array([0.5, -0.5])
    y = X @ coefficients

    actual = solve_regression(X, y, weights)

    np.testing.assert_allclose(actual, coefficients, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(0, 0), (3, 0), (0, 3)])
def test_solve_regression_empty_design(shape):
    """Empty designs bypass Cholesky condition estimation."""
    X = np.zeros(shape)
    y = np.zeros(shape[0])
    weights = np.ones(shape[0])

    actual = solve_regression(X, y, weights)

    np.testing.assert_array_equal(actual, np.zeros(shape[1]))

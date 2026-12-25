"""This test module contains all tests regarding the SV KernelSHAP regression approximator."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq.approximator.regression import KernelSHAP
from shapiq.interaction_values import InteractionValues
from shapiq_games.synthetic import DummyGame


@pytest.mark.parametrize("n", [3, 7, 10])
def test_initialization(n):
    """Tests the initialization of the RegressionFSII approximator."""
    approximator = KernelSHAP(n)
    assert approximator.n == n
    assert approximator.max_order == 1
    assert approximator.top_order is False
    assert approximator.min_order == 0
    assert approximator.iteration_cost == 1


@pytest.mark.parametrize(("n", "budget"), [(7, 380), (7, 100)])
def test_approximate(n, budget):
    """Tests the approximation of the KernelSHAP approximator."""
    interaction = (1, 2)
    game = DummyGame(n, interaction)

    approximator = KernelSHAP(n)
    sv_estimates = approximator.approximate(budget, game)
    assert isinstance(sv_estimates, InteractionValues)
    assert sv_estimates.max_order == 1
    assert sv_estimates.min_order == 0
    assert sv_estimates.index == "SV"
    assert sv_estimates.estimation_budget <= budget
    assert sv_estimates.estimated != (budget >= 2**n)

    # check that the budget is respected
    assert game.access_counter <= budget

    # check that the values are in the correct range
    # check that the estimates are correct
    # for order 1 player 1 and 2 are the most important with 0.6429
    assert sv_estimates[(1,)] == pytest.approx(0.6429, abs=0.1)
    assert sv_estimates[(2,)] == pytest.approx(0.6429, abs=0.1)

    # check efficiency
    efficiency = np.sum(sv_estimates.values)
    assert efficiency == pytest.approx(2.0, abs=0.1)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_small_budget_returns_stable_additive_estimate(seed):
    """The underdetermined fit preserves efficiency without arbitrary large coefficients."""
    coefficients = np.zeros(50)
    coefficients[[2, 9, 38]] = [4, -2, 1.5]

    def game(coalitions):
        return 3 + coalitions @ coefficients

    result = KernelSHAP(n=50, random_state=seed).approximate(30, game)
    values = np.array([result[(i,)] for i in range(50)])

    assert result.estimation_budget <= 30
    assert result.baseline_value == pytest.approx(3)
    assert values.sum() == pytest.approx(coefficients.sum(), abs=1e-7)
    # The true additive coefficients satisfy all observations. A minimum-norm fit
    # must not have a larger norm than that feasible solution.
    assert np.linalg.norm(values) <= np.linalg.norm(coefficients) + 1e-7

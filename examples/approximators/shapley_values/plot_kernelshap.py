"""
KernelSHAP
==========

Estimate Shapley values by weighted least squares: KernelSHAP fits a linear model to sampled
coalitions, and its coefficients are the Shapley values.

:class:`~shapiq.approximator.KernelSHAP` :cite:p:`Lundberg.2017` is what the explainers use for
Shapley values by default.
"""

# sphinx_gallery_thumbnail_path = "_static/gallery/approximators_regression.png"

from __future__ import annotations

import numpy as np

import shapiq

N_PLAYERS = 8
BUDGET = 200
feature_names = [f"x{i}" for i in range(N_PLAYERS)]

weights = np.array([0.4, 0.3, 0.2, 0.1, 0.05, -0.1, -0.2, -0.3])


def game_fun(coalitions: np.ndarray) -> np.ndarray:
    coalitions = np.atleast_2d(coalitions)
    return (coalitions @ weights) + 0.5 * coalitions[:, 0] * coalitions[:, 1]


# %%
# Approximate Shapley values
# --------------------------

approximator = shapiq.KernelSHAP(n=N_PLAYERS, random_state=42)
iv = approximator.approximate(BUDGET, game_fun)
print(iv)

# %%
# Visualize the result
# --------------------

iv.plot_force(feature_names=feature_names)

# %%
# Sparse feature selection under a small query budget
# ---------------------------------------------------
# For a high-dimensional game with only a few important features, an underdetermined
# regression can allocate effects to many irrelevant players. Setting ``l1_alpha``
# uses Lasso for feature selection, then refits only the selected coefficients by
# weighted least squares with their sum constrained to the grand-coalition difference.
# No extra game evaluations are required. The default ``l1_alpha=0`` retains the usual
# estimator; full enumeration also bypasses the penalty.
#
# The strength must be tuned to the scale and sparsity of the game. A strong penalty
# may discard genuine small effects, and so is not a generally better default.

sparse_weights = np.zeros(50)
sparse_weights[[2, 9, 38]] = [4, -2, 1.5]


def sparse_game(coalitions: np.ndarray) -> np.ndarray:
    return 3 + coalitions @ sparse_weights


# Compare ten fixed sampling seeds at the same budget. Because the game is additive,
# the known coefficients are its exact Shapley values. Nonzero support is measured
# with a small numerical tolerance, rather than counting rounding noise.
for alpha in (0.0, 0.02):
    errors = []
    support_sizes = []
    for seed in range(10):
        estimate = shapiq.KernelSHAP(n=50, l1_alpha=alpha, random_state=seed).approximate(
            20, sparse_game
        )
        coefficients = np.array([estimate[(i,)] for i in range(50)])
        errors.append(np.linalg.norm(coefficients - sparse_weights))
        support_sizes.append(np.count_nonzero(np.abs(coefficients) > 1e-8))
    print(
        f"alpha={alpha}: median L2 error={np.median(errors):.3f}, "
        f"median support size={np.median(support_sizes):.1f}"
    )

# When using a tabular explainer, pass the configured KernelSHAP instance as its
# ``approximator`` argument. Choose the alpha on representative data or report a
# sensitivity analysis rather than selecting it based on the displayed explanation.

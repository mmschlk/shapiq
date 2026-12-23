"""This module contains the KernelSHAP regression approximator for estimating the SV."""

from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING, Literal

import numpy as np
from sklearn.linear_model import Lasso

from .base import Regression

if TYPE_CHECKING:
    from typing import Any

    from shapiq.typing import FloatVector

ValidRegressionKernelSHAIndices = Literal["SV"]


class KernelSHAP(Regression[ValidRegressionKernelSHAIndices]):
    """The KernelSHAP regression approximator for estimating the Shapley values.

    The KernelSHAP approximator is described in :cite:t:`Lundberg.2017`. The method estimates the
    Shapley values by solving a weighted regression problem, where the Shapley values are the
    coefficients of the regression problem.

    Optionally, ``l1_alpha > 0`` uses Lasso for feature selection when only a subset
    of coalitions is evaluated. The selected coefficients are then refitted without
    the penalty, subject to Shapley efficiency: their sum equals the difference between
    the grand and empty coalition values. This can reduce variance in sparse problems,
    but may suppress genuine small effects. Full enumeration and the default
    ``l1_alpha=0`` retain the existing unregularized computation.

    Example:
        >>> from shapiq_games.synthetic import DummyGame
        >>> from shapiq.approximator import KernelSHAP
        >>> game = DummyGame(n=5, interaction=(1, 2))
        >>> approximator = KernelSHAP(n=5)
        >>> approximator.approximate(budget=100, game=game)
        InteractionValues(
            index=SV, order=1, estimated=False, estimation_budget=32,
            values={
                (0,): 0.2,
                (1,): 0.7,
                (2,): 0.7,
                (3,): 0.2,
                (4,): 0.2,
            }
        )

    See Also:
        - :class:`~shapiq.approximator.regression.kernelshapiq.KernelSHAPIQ`: The KernelSHAPIQ
            approximator for estimating the Shapley interaction index (SII) and the
            k-Shapley interaction index (k-SII).
        - :class:`~shapiq.approximator.regression.faithful.RegressionFSII`: The Faithful KernelSHAP
            approximator for estimating the Faithful Shapley interaction index (FSII).

    """

    valid_indices: tuple[ValidRegressionKernelSHAIndices, ...] = ("SV",)

    def __init__(
        self,
        n: int,
        *,
        pairing_trick: bool = False,
        sampling_weights: np.ndarray | None = None,
        random_state: int | None = None,
        l1_alpha: float = 0.0,
        **kwargs: Any,  # noqa: ARG002
    ) -> None:
        """Initialize the KernelSHAP approximator.

        Args:
            n: The number of players.

            pairing_trick: If ``True``, the pairing trick is applied to the sampling procedure.
                Defaults to ``False``.

            sampling_weights: An optional array of weights for the sampling procedure. The weights
                must be of shape ``(n + 1,)`` and are used to determine the probability of sampling
                a coalition of a certain size. Defaults to ``None``.

            random_state: The random state of the estimator. Defaults to ``None``.

            l1_alpha: Nonnegative Lasso penalty for selecting a support before the
                constrained weighted least-squares refit. Zero (default) disables
                selection. The penalty is on the scale of the game outputs, so it
                should be tuned to the problem. Ignored for full enumeration.

            **kwargs: Additional keyword arguments (not used only for compatibility).
        """
        if (
            isinstance(l1_alpha, bool)
            or not isinstance(l1_alpha, Real)
            or not np.isfinite(l1_alpha)
            or l1_alpha < 0
        ):
            msg = "l1_alpha must be a finite nonnegative number."
            raise ValueError(msg)
        self.l1_alpha = float(l1_alpha)
        super().__init__(
            n,
            max_order=1,
            index="SV",
            random_state=random_state,
            pairing_trick=pairing_trick,
            sampling_weights=sampling_weights,
        )

    def kernel_shap_iq_routine(
        self,
        kernel_weights_dict: dict[int, FloatVector],
        game_values: FloatVector,
    ) -> FloatVector:
        """Select a sparse support and refit with exact efficiency for sampled SV.

        Args:
            kernel_weights_dict: Log kernel weights indexed by interaction size.
            game_values: Values of the sampled coalitions.

        Returns:
            The empty coalition value followed by the estimated Shapley values.
        """
        if not self.l1_alpha or self._sampler.n_coalitions == 2**self.n:
            return super().kernel_shap_iq_routine(kernel_weights_dict, game_values)

        coalitions = self._sampler.coalitions_matrix
        sizes = np.sum(coalitions, axis=1)
        baseline = float(game_values[sizes == 0][0])
        difference = float(game_values[sizes == self.n][0]) - baseline
        if not np.all(np.isfinite(game_values)) or not np.isfinite(difference):
            msg = "L1 feature selection requires finite coalition values and differences."
            raise ValueError(msg)

        interior = (sizes > 0) & (sizes < self.n)
        if not np.any(interior):
            # Only efficiency is identifiable; the minimum-norm allocation is uniform.
            return np.concatenate(([baseline], np.full(self.n, difference / self.n)))

        log_weights = (
            kernel_weights_dict[1][sizes[interior]]
            + self._sampler.log_sampling_adjustment_weights[interior]
        )
        weights = np.exp(log_weights - np.max(log_weights))
        values = _sparse_shapley_regression(
            coalitions[interior].astype(float),
            game_values[interior] - baseline,
            weights,
            difference,
            self.l1_alpha,
        )
        return np.concatenate(([baseline], values))


def _sparse_shapley_regression(
    X: np.ndarray,
    y: FloatVector,
    weights: FloatVector,
    difference: float,
    alpha: float,
) -> FloatVector:
    """Select features by weighted Lasso, then solve the efficiency-constrained WLS.

    The augmented selection problem includes the residuals for both a coalition and
    its complement, whose implied responses sum to the grand-coalition difference.
    The second stage removes L1 shrinkage on the selected support. Centering the
    design on that support solves in the subspace of zero-sum coefficient adjustments
    without privileging a pivot feature, including for rank-deficient designs.

    Args:
        X: Matrix of interior coalition membership indicators.
        y: Coalition values relative to the empty coalition.
        weights: Positive regression weights for the interior coalitions.
        difference: Grand coalition value minus empty coalition value.
        alpha: Positive Lasso regularization strength.

    Returns:
        The efficiency-constrained coefficients in player order.
    """
    n = X.shape[1]
    if difference == 0 and not np.any(y):
        return np.zeros(n)
    fractions = X.sum(axis=1) / n
    augmented_X = np.concatenate((X, X - 1), axis=0)
    augmented_y = np.concatenate((y, y - difference))
    augmented_weights = np.concatenate((weights * (1 - fractions), weights * fractions))
    selector = Lasso(alpha=alpha, fit_intercept=False, max_iter=10_000, tol=1e-8)
    selector.fit(augmented_X, augmented_y, sample_weight=augmented_weights)
    support = np.flatnonzero(selector.coef_)

    if len(support) == 0:
        if difference == 0:
            return np.zeros(n)
        # An empty support cannot satisfy efficiency for a nonzero difference.
        # Fall back to the full support rather than arbitrarily selecting one feature.
        support = np.arange(n)

    design = X[:, support]
    initial = np.full(len(support), difference / len(support))
    centered = design - design.mean(axis=1, keepdims=True)
    sqrt_weights = np.sqrt(weights)
    correction = np.linalg.lstsq(
        sqrt_weights[:, None] * centered,
        sqrt_weights * (y - design @ initial),
        rcond=None,
    )[0]
    # Project again to remove floating-point drift from the zero-sum subspace.
    correction -= correction.mean()
    result = np.zeros(n)
    result[support] = initial + correction
    return result

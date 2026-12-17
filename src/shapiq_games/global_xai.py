"""Tabular global explanation games: how much of a model's behavior a set of features explains."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from shapiq.game import Game
from shapiq.imputer.base import Imputer
from shapiq_games._base import (
    as_bool_coalitions,
    predicts_row_by_row,
    resolve_class_index,
    resolve_predict_function,
)
from shapiq_games.local_xai import _BATCH_SAFE_IMPUTERS, _SAMPLING_IMPUTERS, _build_imputer

if TYPE_CHECKING:
    from shapiq.typing import CoalitionMatrix, FloatVector, GameValues
    from shapiq_games.typing import (
        ImputerName,
        Loss,
        LossName,
        SampleLoss,
        SampleLossName,
    )

__all__ = [
    "TabularGlobalExplanation",
    "TabularGlobalRiskGame",
    "TabularGlobalSensitivityGame",
]

_MAX_ROWS = 2**16  # the most rows passed to the model at once

_LOSSES: dict[LossName, Loss] = {
    "mse": lambda reference, prediction: float(np.mean((reference - prediction) ** 2)),
    "mae": lambda reference, prediction: float(np.mean(np.abs(reference - prediction))),
}


def _binary_cross_entropy(y_obs: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return elementwise binary cross-entropy loss with probability clipping."""
    eps = 1e-15
    prob = np.clip(y_pred, eps, 1.0 - eps)
    return -(y_obs * np.log(prob) + (1.0 - y_obs) * np.log(1.0 - prob))


_SAMPLE_LOSSES: dict[SampleLossName, SampleLoss] = {
    "mse": lambda y_obs, y_pred: (y_obs - y_pred) ** 2,
    "mae": lambda y_obs, y_pred: np.abs(y_obs - y_pred),
    "cross_entropy": _binary_cross_entropy,
}


class TabularGlobalExplanation(Game):
    r"""The tabular global explanation game (SAGE-like): the loss a coalition of features explains.

    For evaluation rows :math:`X` and replacement rows :math:`R` (each feature independently
    permuted, i.e. drawn from the product of the marginals), let :math:`X_S` keep the features in
    :math:`S` from :math:`X` and take the others from :math:`R`. The value of a coalition is the
    negative loss between the model's predictions on the full and on the masked rows:

    .. math::
        v(S) = -\ell\big(f(X), f(X_S)\big)

    Hence :math:`v(N) = 0`, and the normalized game :math:`v(S) - v(\emptyset)` is the loss
    reduction explained by :math:`S` (higher is better). The evaluation and replacement rows are
    drawn once at construction, so the game is deterministic.

    Attributes:
        class_index: The explained class for classifiers, ``None`` for regressors or callables.
        x_eval: The evaluation rows.
        x_replacement: The replacement rows.
        empty_value: The value of the empty coalition before centering (all features replaced).

    Examples:
        >>> from sklearn.datasets import make_regression
        >>> X, y = make_regression(n_samples=200, n_features=5, random_state=0)
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> model = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)
        >>> game = TabularGlobalExplanation(model, data=X[:100], loss="mse")
        >>> game.n_players
        5
    """

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        data: np.ndarray,
        *,
        class_index: int | None = None,
        loss: LossName | Loss = "mse",
        n_samples: int = 100,
        random_state: int = 42,
        normalize: bool = True,
        verbose: bool = False,
    ) -> None:
        """Initialize the global explanation game.

        Args:
            model: A fitted scikit-learn compatible model, or a callable mapping a
                ``(n_samples, n_features)`` matrix to ``(n_samples,)`` predictions.
            data: The data the rows are drawn from, of shape ``(n_samples, n_features)``.
            class_index: The explained class for classifiers (its probability is compared).
                Defaults to ``None``, which means class ``1`` for classifiers.
            loss: ``"mse"``, ``"mae"``, or a callable ``loss(reference, prediction) -> float``.
                Defaults to ``"mse"``.
            n_samples: The number of evaluation rows. Defaults to ``100``.
            random_state: The seed of the evaluation and replacement rows. Defaults to ``42``.
            normalize: Whether to center the game such that the value of the empty coalition is
                zero. Defaults to ``True``.
            verbose: Whether to show a progress bar when evaluating the game.
        """
        data = np.asarray(data)
        self._predict, self.class_index = resolve_predict_function(model, class_index)
        if callable(loss):
            self._loss = loss
        elif loss in _LOSSES:
            self._loss = _LOSSES[loss]
        else:
            msg = f"Unknown loss {loss!r}. Choose 'mse', 'mae', or pass a callable."
            raise ValueError(msg)

        self._row_by_row = predicts_row_by_row(model)
        rng = np.random.default_rng(random_state)
        n_rows = min(n_samples, data.shape[0])
        self.x_eval = data[rng.choice(data.shape[0], size=n_rows, replace=False)]
        self.x_replacement = np.empty_like(self.x_eval)
        for feature in range(data.shape[1]):
            rows = rng.choice(data.shape[0], size=n_rows, replace=False)
            self.x_replacement[:, feature] = data[rows, feature]
        self._reference_predictions = np.asarray(self._predict(self.x_eval), dtype=float)

        self.empty_value = float(self.value_function(np.zeros((1, data.shape[1]), dtype=bool))[0])
        super().__init__(
            data.shape[1],
            normalize=normalize,
            normalization_value=self.empty_value,
            verbose=verbose,
        )

    def value_function(self, coalitions: CoalitionMatrix) -> GameValues:
        """Return the negative loss between full and masked predictions."""
        coalitions = as_bool_coalitions(coalitions)
        n_rows, n_features = self.x_eval.shape
        # many coalitions per model call where that cannot change a row's prediction
        step = max(1, _MAX_ROWS // n_rows) if self._row_by_row else 1
        values = np.zeros(coalitions.shape[0])
        for start in range(0, coalitions.shape[0], step):
            chunk = coalitions[start : start + step]
            masked = np.where(chunk[:, None, :], self.x_eval, self.x_replacement)
            predictions = np.asarray(self._predict(masked.reshape(-1, n_features)), dtype=float)
            predictions = predictions.reshape(chunk.shape[0], n_rows, *predictions.shape[1:])
            for i, prediction in enumerate(predictions, start=start):
                values[i] = -self._loss(self._reference_predictions, prediction)
        return values


class _TabularGlobalImputerGame(Game):
    """Shared base for global tabular games built from a :class:`~shapiq.imputer.base.Imputer`."""

    x_eval: np.ndarray
    sample_weight: FloatVector
    class_index: int | None
    imputer: Imputer
    random_state: int
    empty_value: float
    original_model_output: float
    _eval_indices: np.ndarray | None
    _row_seeds: list[int]

    def _init_imputer_game(
        self,
        model: Any,  # noqa: ANN401
        data: np.ndarray,
        *,
        imputer: ImputerName | Imputer,
        sample_weight: np.ndarray | None,
        class_index: int | None,
        n_samples: int | None,
        sample_size: int,
        baseline: float | np.ndarray | None,
        random_state: int,
    ) -> np.ndarray:
        """Validate data/weights/imputer, subsample evaluation rows, and return 2D ``data``."""
        if baseline is not None and not (isinstance(imputer, str) and imputer == "baseline"):
            msg = f"baseline applies to imputer='baseline', got imputer={imputer!r}."
            raise ValueError(msg)

        data = np.asarray(data)
        if data.ndim != 2 or data.shape[0] == 0:
            msg = f"data must be a non-empty 2D array, got shape {data.shape}."
            raise ValueError(msg)

        if sample_weight is None:
            weights = np.ones(data.shape[0], dtype=float)
        else:
            weights = np.asarray(sample_weight, dtype=float)
            if weights.ndim != 1 or weights.shape[0] != data.shape[0]:
                msg = (
                    f"sample_weight must be a 1D array with length matching data "
                    f"({data.shape[0]}), got shape {weights.shape}."
                )
                raise ValueError(msg)
            if not np.all(np.isfinite(weights)) or np.any(weights < 0):
                msg = "sample_weight must contain finite, non-negative values."
                raise ValueError(msg)

        if n_samples is not None and n_samples <= 0:
            msg = f"n_samples must be a positive integer or None, got {n_samples}."
            raise ValueError(msg)

        if n_samples is not None and n_samples < data.shape[0]:
            self._eval_indices = np.random.default_rng(random_state).choice(
                data.shape[0], size=n_samples, replace=False
            )
            self.x_eval = data[self._eval_indices]
            weights = weights[self._eval_indices]
        else:
            self._eval_indices = None
            self.x_eval = data.copy()

        weight_sum = float(np.sum(weights))
        if weight_sum <= 0.0:
            msg = "sample_weight must have a strictly positive sum over the evaluation rows."
            raise ValueError(msg)
        self.sample_weight = weights / weight_sum

        if isinstance(imputer, Imputer):
            if imputer.random_state is None and isinstance(imputer, _SAMPLING_IMPUTERS):
                msg = (
                    f"The {type(imputer).__name__} draws random samples: give it a random_state, "
                    "so that the game's values are deterministic."
                )
                raise ValueError(msg)
            if imputer.n_features != data.shape[1]:
                msg = (
                    f"Imputer expects {imputer.n_features} features, but data has "
                    f"{data.shape[1]} features."
                )
                raise ValueError(msg)
            self.imputer = imputer
            self.class_index = None if model is None else resolve_class_index(model, class_index)
            self.random_state = (
                random_state if imputer.random_state is None else imputer.random_state
            )
        else:
            if model is None:
                msg = "model must be provided unless an Imputer instance is passed."
                raise ValueError(msg)
            predict, self.class_index = resolve_predict_function(model, class_index)
            self.random_state = random_state
            self.imputer = _build_imputer(
                imputer,
                predict,
                data,
                self.x_eval[0],
                model=model,
                sample_size=sample_size,
                baseline=baseline,
                random_state=random_state,
            )

        seed_seq = np.random.SeedSequence(self.random_state)
        self._row_seeds = [
            int(child.generate_state(1)[0]) for child in seed_seq.spawn(self.x_eval.shape[0])
        ]
        return data

    def _finalize_game(self, *, normalize: bool, verbose: bool) -> None:
        """Evaluate empty/grand coalitions and initialize :class:`~shapiq.game.Game`."""
        n_players = self.x_eval.shape[1]
        # evaluate empty and grand coalitions together (2 rows also validates loss vectorization)
        endpoints = np.vstack([np.zeros(n_players, dtype=bool), np.ones(n_players, dtype=bool)])
        self.empty_value, self.original_model_output = map(float, self.value_function(endpoints))
        super().__init__(
            n_players,
            normalize=normalize,
            normalization_value=self.empty_value,
            verbose=verbose,
        )

    def _impute(self, coalitions: CoalitionMatrix, seed: int) -> FloatVector:
        self.imputer._rng = np.random.default_rng(seed)  # noqa: SLF001
        return np.asarray(self.imputer.value_function(coalitions), dtype=float).reshape(-1)

    def _predict_coalitions(self, coalitions: CoalitionMatrix) -> np.ndarray:
        """Return imputed predictions of shape ``(n_coalitions, n_rows)``."""
        predictions = np.empty((coalitions.shape[0], self.x_eval.shape[0]), dtype=float)
        batch_safe = isinstance(self.imputer, _BATCH_SAFE_IMPUTERS)
        for row_idx, (row, seed) in enumerate(zip(self.x_eval, self._row_seeds, strict=True)):
            self.imputer.fit(row)
            if batch_safe:
                predictions[:, row_idx] = self._impute(coalitions, seed)
            else:
                predictions[:, row_idx] = [self._impute(c[None], seed)[0] for c in coalitions]
        return predictions


class TabularGlobalRiskGame(_TabularGlobalImputerGame):
    r"""The tabular global risk game: negative expected predictive loss given a coalition.

    For evaluation rows :math:`(X, y)` and a restricted predictor
    :math:`f_S(x_S) = \mathbb{E}[f(x_S, X_{\bar{S}})]` defined by a
    :class:`~shapiq.imputer.base.Imputer`, the value of a coalition :math:`S` is the negative
    (optionally weighted) average loss against the observed targets :math:`y`:

    .. math::
        v(S) = -\sum_{i=1}^{n} w_i \, \ell\big(y_i, f_S(x^{(i)}_S)\big)

    When ``normalize=True`` (default), the game is centered by :math:`v(\emptyset)`, so
    :math:`v(S) - v(\emptyset)` is the expected loss reduction (difference between losses)
    achieved by knowing the features in :math:`S` (higher is better). Decomposing this game with
    Shapley values yields SAGE; higher-order indices yield global risk interactions
    :cite:p:`Fumagalli.2025`.

    Any :class:`~shapiq.imputer.base.Imputer` can be passed via ``imputer``, or one of the
    built-in shorthand names ``"marginal"``, ``"conditional"``, or ``"baseline"``. The loss must
    be a vectorized per-sample callable ``loss(y_obs, y_pred)`` returning an array of the same
    shape as ``y_pred`` (or one of the built-in names ``"mse"``, ``"mae"``, ``"cross_entropy"``).

    Attributes:
        class_index: The explained class for classifiers, ``None`` for regressors or callables.
        imputer: The imputer used to compute :math:`f_S(x_S)` for each evaluation row.
        x_eval: The evaluation feature matrix of shape ``(n_rows, n_features)``.
        y_eval: The evaluation target vector of shape ``(n_rows,)``.
        sample_weight: Normalized evaluation sample weights of shape ``(n_rows,)`` summing to 1.
        empty_value: The value of the empty coalition before centering.
        original_model_output: The value of the grand coalition before centering.

    Examples:
        >>> from sklearn.datasets import make_regression
        >>> X, y = make_regression(n_samples=200, n_features=5, random_state=0)
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> model = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)
        >>> game = TabularGlobalRiskGame(model, data=X[:100], y=y[:100], loss="mse")
        >>> game.n_players
        5
    """

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        data: np.ndarray,
        y: np.ndarray,
        *,
        imputer: ImputerName | Imputer = "marginal",
        loss: SampleLossName | SampleLoss = "mse",
        sample_weight: np.ndarray | None = None,
        class_index: int | None = None,
        n_samples: int | None = 100,
        sample_size: int = 100,
        baseline: float | np.ndarray | None = None,
        random_state: int = 42,
        normalize: bool = True,
        verbose: bool = False,
    ) -> None:
        """Initialize the tabular global risk game.

        Args:
            model: A fitted scikit-learn compatible model, a callable mapping a
                ``(n_samples, n_features)`` matrix to ``(n_samples,)`` predictions, or ``None``
                when an already constructed :class:`~shapiq.imputer.base.Imputer` is passed.
            data: The evaluation data of shape ``(n_samples, n_features)``. Also used as
                background data when ``imputer`` is a string shorthand.
            y: The observed targets of shape ``(n_samples,)``.
            imputer: ``"marginal"``, ``"conditional"``, ``"baseline"``, or an already constructed
                :class:`~shapiq.imputer.base.Imputer`. An imputer brings its own model, background
                data, and seed.
            loss: ``"mse"``, ``"mae"``, ``"cross_entropy"``, or a vectorized per-sample callable
                ``loss(y_obs, y_pred)`` returning an array with the same shape as ``y_pred``.
                Defaults to ``"mse"``.
            sample_weight: Optional non-negative per-sample weights of shape ``(n_samples,)``.
                Defaults to ``None`` (uniform weights).
            class_index: The explained class for classifiers. Defaults to ``None``, which means
                class ``1`` for classifiers.
            n_samples: Maximum number of evaluation rows drawn from ``(data, y)``. ``None`` uses
                all rows. Defaults to ``100``.
            sample_size: The number of background rows the built-in marginal imputer averages
                over. Defaults to ``100``.
            baseline: The values absent features take with ``imputer="baseline"``. ``None``
                (default) uses the mean (mode for non-numeric features) of ``data``.
            random_state: Seed for subsampling evaluation rows and deterministic imputation.
                Defaults to ``42``.
            normalize: Whether to center the game such that the value of the empty coalition is
                zero. Defaults to ``True``.
            verbose: Whether to show a progress bar when evaluating the game.

        Raises:
            ValueError: If inputs have incompatible shapes, invalid weights, an unsupported loss,
                or a non-deterministic sampling imputer.
        """
        data_arr = self._init_imputer_game(
            model,
            data,
            imputer=imputer,
            sample_weight=sample_weight,
            class_index=class_index,
            n_samples=n_samples,
            sample_size=sample_size,
            baseline=baseline,
            random_state=random_state,
        )
        y_arr = np.asarray(y, dtype=float)
        if y_arr.ndim != 1 or y_arr.shape[0] != data_arr.shape[0]:
            msg = (
                f"y must be a 1D array with length matching data ({data_arr.shape[0]}), "
                f"got shape {y_arr.shape}."
            )
            raise ValueError(msg)
        self.y_eval = y_arr.copy() if self._eval_indices is None else y_arr[self._eval_indices]

        if callable(loss):
            self._loss: SampleLoss = loss
        elif loss in _SAMPLE_LOSSES:
            self._loss = _SAMPLE_LOSSES[loss]
        else:
            msg = (
                f"Unknown loss {loss!r}. Choose 'mse', 'mae', 'cross_entropy', or pass a "
                "vectorized per-sample callable loss(y_obs, y_pred)."
            )
            raise ValueError(msg)

        self._finalize_game(normalize=normalize, verbose=verbose)

    def _evaluate_loss(self, predictions: np.ndarray) -> np.ndarray:
        """Evaluate the vectorized per-sample loss and validate its output shape."""
        y_obs = self.y_eval[np.newaxis, :]
        try:
            losses = np.asarray(self._loss(y_obs, predictions), dtype=float)
        except Exception as exc:
            msg = (
                "Failed to evaluate loss(y_obs, y_pred) with y_obs of shape "
                f"{y_obs.shape} and y_pred of shape {predictions.shape}. "
                "Pass a vectorized per-sample loss that broadcasts y_obs against y_pred and "
                "returns an array of shape (n_coalitions, n_samples), e.g. "
                "`lambda y_obs, y_pred: (y_obs - y_pred) ** 2`."
            )
            raise ValueError(msg) from exc
        if losses.shape != predictions.shape:
            msg = (
                "loss(y_obs, y_pred) must return per-sample losses with shape matching y_pred "
                f"{predictions.shape}, but got shape {losses.shape}. "
                "Scalar-reducing losses (such as sklearn.metrics.mean_squared_error) are not "
                "supported; pass a vectorized per-sample loss instead, e.g. "
                "`lambda y_obs, y_pred: (y_obs - y_pred) ** 2`."
            )
            raise ValueError(msg)
        return losses

    def value_function(self, coalitions: CoalitionMatrix) -> GameValues:
        """Return the negative expected loss of the imputed predictions against ``y_eval``."""
        coalitions = as_bool_coalitions(coalitions)
        predictions = self._predict_coalitions(coalitions)
        losses = self._evaluate_loss(predictions)
        return -(losses @ self.sample_weight)


class TabularGlobalSensitivityGame(_TabularGlobalImputerGame):
    r"""The tabular global sensitivity game: variance of the restricted predictor given a coalition.

    For evaluation rows :math:`X` and a restricted predictor
    :math:`f_S(x_S) = \mathbb{E}[f(x_S, X_{\bar{S}})]` defined by a
    :class:`~shapiq.imputer.base.Imputer`, the value of a coalition :math:`S` is the (optionally
    weighted) variance of :math:`f_S(X_S)` across the evaluation rows:

    .. math::
        v(S) = \operatorname{Var}_{X}\!\big[f_S(X_S)\big]
             = \sum_{i=1}^{n} w_i \, \big(f_S(x^{(i)}_S) - \mu_S\big)^2,
        \qquad \mu_S = \sum_{i=1}^{n} w_i \, f_S(x^{(i)}_S)

    This connects cooperative game theory with functional ANOVA and Sobol sensitivity analysis
    :cite:p:`Fumagalli.2025`: for independent features, the Möbius transform recovers the
    functional ANOVA variance components, and Shapley values yield Shapley Effects.

    Attributes:
        class_index: The explained class for classifiers, ``None`` for regressors or callables.
        imputer: The imputer used to compute :math:`f_S(x_S)` for each evaluation row.
        x_eval: The evaluation feature matrix of shape ``(n_rows, n_features)``.
        sample_weight: Normalized evaluation sample weights of shape ``(n_rows,)`` summing to 1.
        empty_value: The value of the empty coalition before centering.
        original_model_output: The variance of the full model predictions before centering.

    Examples:
        >>> from sklearn.datasets import make_regression
        >>> X, y = make_regression(n_samples=200, n_features=5, random_state=0)
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> model = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)
        >>> game = TabularGlobalSensitivityGame(model, data=X[:100])
        >>> game.n_players
        5
    """

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        data: np.ndarray,
        *,
        imputer: ImputerName | Imputer = "marginal",
        sample_weight: np.ndarray | None = None,
        class_index: int | None = None,
        n_samples: int | None = 100,
        sample_size: int = 100,
        baseline: float | np.ndarray | None = None,
        random_state: int = 42,
        normalize: bool = True,
        verbose: bool = False,
    ) -> None:
        """Initialize the tabular global sensitivity game.

        Args:
            model: A fitted scikit-learn compatible model, a callable mapping a
                ``(n_samples, n_features)`` matrix to ``(n_samples,)`` predictions, or ``None``
                when an already constructed :class:`~shapiq.imputer.base.Imputer` is passed.
            data: The evaluation data of shape ``(n_samples, n_features)``. Also used as
                background data when ``imputer`` is a string shorthand.
            imputer: ``"marginal"``, ``"conditional"``, ``"baseline"``, or an already constructed
                :class:`~shapiq.imputer.base.Imputer`. An imputer brings its own model, background
                data, and seed.
            sample_weight: Optional non-negative per-sample weights of shape ``(n_samples,)``.
                Defaults to ``None`` (uniform weights).
            class_index: The explained class for classifiers. Defaults to ``None``, which means
                class ``1`` for classifiers.
            n_samples: Maximum number of evaluation rows drawn from ``data``. ``None`` uses all
                rows. Defaults to ``100``.
            sample_size: The number of background rows the built-in marginal imputer averages
                over. Defaults to ``100``.
            baseline: The values absent features take with ``imputer="baseline"``. ``None``
                (default) uses the mean (mode for non-numeric features) of ``data``.
            random_state: Seed for subsampling evaluation rows and deterministic imputation.
                Defaults to ``42``.
            normalize: Whether to center the game such that the value of the empty coalition is
                zero. Defaults to ``True``.
            verbose: Whether to show a progress bar when evaluating the game.

        Raises:
            ValueError: If inputs have incompatible shapes, invalid weights, or a
                non-deterministic sampling imputer.
        """
        self._init_imputer_game(
            model,
            data,
            imputer=imputer,
            sample_weight=sample_weight,
            class_index=class_index,
            n_samples=n_samples,
            sample_size=sample_size,
            baseline=baseline,
            random_state=random_state,
        )
        self._finalize_game(normalize=normalize, verbose=verbose)

    def value_function(self, coalitions: CoalitionMatrix) -> GameValues:
        """Return the (weighted) variance of the imputed predictions across ``x_eval``."""
        coalitions = as_bool_coalitions(coalitions)
        predictions = self._predict_coalitions(coalitions)
        mean = predictions @ self.sample_weight
        return ((predictions - mean[:, np.newaxis]) ** 2) @ self.sample_weight

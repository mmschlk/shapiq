"""Model-agnostic remove-and-contextualize imputation."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Self

import numpy as np

from shapiq.typing import SklearnLikeModel

from .base import Imputer

if TYPE_CHECKING:
    from collections.abc import Callable


class ContextualImputer[TModel: SklearnLikeModel](Imputer[TModel]):
    """Explain refittable tabular models using Remove-and-Contextualize.

    Each nonempty proper coalition is evaluated using an estimator fitted on the
    corresponding training columns. The grand coalition uses a separate, fully fitted
    reference estimator. This avoids changing the state of an already-fitted model or
    carrying state from one coalition into another. Prediction inputs are copied so
    estimators or callbacks that preprocess in place cannot change another coalition's
    inputs or the caller's reference and prediction data. These are retraining-based
    values, not conditional or causal expectations for a fixed fitted model.

    The factory must return a fresh estimator each time. For reproducible explanations,
    configure deterministic seeds in the factory. Refitting can be expensive; use a
    suitable coalition budget. No model-specific package is required by this imputer.

    When an estimator needs feature-dependent settings, such as categorical column
    indices in TabPFN or column selectors in a scikit-learn pipeline, use
    ``configure_model``. It receives the original retained feature indices before
    each new estimator is fitted, including the full reference estimator.

    For repeated explanations, opt into bounded least-recently-used model caching with
    ``max_cached_models``. Only fitted proper-coalition estimators are cached, never their
    predictions. Caching assumes deterministic fits, unchanged training data and estimator
    configuration, and predictions that do not alter subsequent outputs. Cached estimators
    may consume substantial memory; the limit counts models, not bytes.

    Example:
        >>> from sklearn.linear_model import LinearRegression
        >>> data = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        >>> labels = 2 * data[:, 0] + 3 * data[:, 1]
        >>> imputer = ContextualImputer(LinearRegression, data, labels, empty_prediction=0.0)
        >>> imputer.fit(np.array([2, 4]))  # doctest: +ELLIPSIS
        ContextualImputer(...)
        >>> np.round(imputer(np.array([[True, False], [True, True]])), 8).tolist()
        [4.0, 16.0]

    """

    def __init__(
        self,
        model_factory: Callable[[], TModel],
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        x_test: np.ndarray | None = None,
        empty_prediction: float | None = None,
        predict_function: Callable[[TModel, np.ndarray], np.ndarray] | None = None,
        verbose: bool = False,
        max_cached_models: int = 0,
        configure_model: Callable[[TModel, tuple[int, ...]], None] | None = None,
    ) -> None:
        """Initialize an independent reference estimator and the empty coalition value.

        Args:
            model_factory: Callable returning a new estimator with fit and predict methods.
            x_train: Nonempty two-dimensional training data.
            y_train: One-dimensional training labels, aligned with x_train.
            x_test: Nonempty reference data for estimating the empty coalition value.
            empty_prediction: Explicit baseline, overriding x_test if provided.
            predict_function: Optional scalar-output callback accepting (model, data).
                Defaults to model.predict. For classifiers, supply a callback selecting
                the desired class probability or score rather than a hard class label.
            verbose: Whether to show progress during game evaluation.
            max_cached_models: Maximum number of fitted proper-coalition estimators
                retained across explanation points. Zero (default) disables caching.
                The full reference estimator is retained separately.
            configure_model: Optional callback receiving the fresh model and the original
                indices of retained features, in training-column order. Set any subset-specific
                parameters on the model before fit. This is called for the full model as well
                as each new subset model, but not for cache hits or the empty coalition.

        """
        if (
            isinstance(max_cached_models, bool)
            or not isinstance(max_cached_models, int)
            or max_cached_models < 0
        ):
            msg = "max_cached_models must be a nonnegative integer."
            raise ValueError(msg)
        self._max_cached_models = max_cached_models
        self._model_cache: OrderedDict[bytes, TModel] = OrderedDict()

        x_train = np.asarray(x_train)
        y_train = np.asarray(y_train)
        if x_train.ndim != 2 or not all(x_train.shape):
            msg = "x_train must be a nonempty two-dimensional array."
            raise ValueError(msg)
        if y_train.ndim != 1 or len(y_train) != len(x_train):
            msg = "y_train must be a vector with one label per training row."
            raise ValueError(msg)
        if empty_prediction is None:
            if x_test is None:
                msg = "Provide x_test or an explicit empty_prediction."
                raise ValueError(msg)
            x_test = np.asarray(x_test)
            if x_test.ndim != 2 or not len(x_test) or x_test.shape[1] != x_train.shape[1]:
                msg = "x_test must be nonempty and have the same columns as x_train."
                raise ValueError(msg)
        elif not np.isfinite(empty_prediction):
            msg = "empty_prediction must be finite."
            raise ValueError(msg)

        self.x_train = x_train.copy()
        self.y_train = y_train.copy()
        self.model_factory = model_factory
        self._context_predict_function = predict_function
        self._configure_model = configure_model
        model = model_factory()
        if configure_model is not None:
            configure_model(model, tuple(range(x_train.shape[1])))
        model.fit(self.x_train.copy(), self.y_train.copy())
        super().__init__(
            model=model,
            data=self.x_train,
            sample_size=None,
            verbose=verbose,
            predict_function=self._predict_model,
        )
        if empty_prediction is None:
            assert x_test is not None
            empty_prediction = float(np.mean(self.predict(x_test)))
        self.empty_prediction = float(empty_prediction)

    def _predict_model(self, model: TModel, x: np.ndarray) -> np.ndarray:
        callback = self._context_predict_function
        # Some estimators (e.g. pipelines with StandardScaler(copy=False)) preprocess
        # in place. In particular, the grand coalition must not change the point used
        # by later coalitions, and reference predictions must not change caller data.
        prediction_input = x.copy()
        predictions = (
            model.predict(prediction_input)
            if callback is None
            else callback(model, prediction_input)
        )
        values = np.asarray(predictions, dtype=float)
        if values.shape != (len(x),) or not np.all(np.isfinite(values)):
            msg = "The prediction function must return one finite scalar per row."
            raise ValueError(msg)
        return values

    def fit(self, x: np.ndarray) -> Self:
        """Set a point and invalidate its predecessor's stored coalition values."""
        x = np.asarray(x)
        if x.shape not in ((self.n_features,), (1, self.n_features)):
            msg = "x must contain exactly one row with the training feature count."
            raise ValueError(msg)
        super().fit(x)
        # Game's precomputed values and coalition properties are local to the point.
        # Fitted estimators, in contrast, depend only on the training columns.
        self.game_values.clear()
        self._precompute_flag = False
        self._empty_coalition_value_property = None
        self._grand_coalition_value_property = None
        return self

    def clear_model_cache(self) -> None:
        """Release cached proper-coalition estimators without changing the reference model."""
        self._model_cache.clear()

    def value_function(self, coalitions: np.ndarray) -> np.ndarray:
        """Evaluate feature subsets with separate contextual fits.

        Args:
            coalitions: Boolean matrix of shape (n_coalitions, n_features).

        Returns:
            One scalar game value per coalition, in input order.

        """
        output = np.full(len(coalitions), self.empty_prediction, dtype=float)
        if not np.any(coalitions):
            return output
        x = self.x
        for i, coalition in enumerate(coalitions):
            if not np.any(coalition):
                continue
            if np.all(coalition):
                output[i] = self.predict(x)[0]
                continue
            key = coalition.tobytes()
            cached_model = self._model_cache.get(key)
            if cached_model is not None:
                output[i] = self._predict_model(cached_model, x[:, coalition])[0]
                self._model_cache.move_to_end(key)
                continue

            model = self.model_factory()
            if model is self.model or any(model is cached for cached in self._model_cache.values()):
                msg = "model_factory must return a fresh estimator on every call."
                raise ValueError(msg)
            if self._configure_model is not None:
                features = tuple(int(feature) for feature in np.flatnonzero(coalition))
                self._configure_model(model, features)
            model.fit(self.x_train[:, coalition], self.y_train.copy())
            output[i] = self._predict_model(model, x[:, coalition])[0]
            if self._max_cached_models:
                if len(self._model_cache) >= self._max_cached_models:
                    self._model_cache.popitem(last=False)
                self._model_cache[key] = model
        return output

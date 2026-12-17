"""TabPFNImputer module.

This module contains the TabPFNImputer class, which incorporates the Remove-and-Contextualize
paradigm for explaining predictions from TabPFN and other models that can be refit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from shapiq.typing import SklearnLikeModel

from .base import Imputer

if TYPE_CHECKING:
    from collections.abc import Callable


class TabPFNImputer[TModel: SklearnLikeModel](Imputer[TModel]):
    """Explain a model with the Remove-and-Contextualize paradigm.

    The method was developed for TabPFN :cite:p:`Hollmann.2025` and is described in
    :cite:t:`Rundel.2024`. For each coalition, the imputer removes absent columns from the
    training data and fits the model on the remaining columns. It then predicts the explanation
    point with the same columns. Other models can use the same method if they support fitting and
    predicting on these subsets of features.

    Attributes:
        x_train: The training data to contextualize the model on.
        y_train: The training labels to contextualize the model on.
        empty_prediction: The model's average prediction on an empty data point.

    """

    def __init__(
        self,
        model: TModel,
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        x_test: np.ndarray | None = None,
        empty_prediction: float | None = None,
        verbose: bool = False,
        predict_function: Callable[[TModel, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        """Initialize an imputer that refits a model on subsets of features.

        Args:
            model: A model that implements ``fit(X, y)`` and ``predict(X)``. The model must accept
                reduced feature matrices during fitting and prediction.
            x_train: The training data to fit or contextualize the model on for each coalition.
            y_train: The training labels used for each coalition.
            x_test: The test data to evaluate the model's average (empty) prediction on. If no test
                data is provided, the empty prediction must be given. Defaults to ``None``.

            empty_prediction: The model's average prediction on an empty data point (all features
                missing). This can be computed by averaging the model's predictions on the test
                data.

            verbose: A flag to enable verbose output. Defaults to ``False``.

            predict_function: A function that accepts the model and a data matrix and returns one
                scalar prediction per row. For regression, use
                ``lambda model, data: model.predict(data)``. For classification, return one column
                of ``model.predict_proba(data)``. The adapter installed by ``shapiq.Explainer``
                takes precedence. Otherwise this argument is required.

        """
        self.x_train = x_train
        self.y_train = y_train

        predict_function = getattr(model, "_shapiq_predict_function", predict_function)
        if predict_function is None:
            msg = (
                f"If the Imputer is not instantiated via a ``shapiq.Explainer`` object, you"
                f" must provide a ``predict_function`` (received"
                f" predict_function={predict_function})."
            )
            raise ValueError(msg)

        if x_test is None and empty_prediction is None:
            msg = "The empty prediction must be given if no test data is provided"
            raise ValueError(msg)
        if x_test is None:
            x_test = np.empty((0, x_train.shape[1]))
        super().__init__(
            model=model,
            data=x_test,
            x=None,
            sample_size=None,
            random_state=None,
            verbose=verbose,
            predict_function=predict_function,
        )

        if empty_prediction is None:
            self.model.fit(x_train, y_train)  # contextualize the model on the training data
            predictions = self.predict(x_test)
            empty_prediction = float(np.mean(predictions))
        self.empty_prediction = empty_prediction

    def value_function(self, coalitions: np.ndarray) -> np.ndarray:
        """Evaluate each coalition by refitting on the features it contains.

        Args:
            coalitions: A boolean array indicating which features are present (``True``) and which
                are missing (``False``). The shape of the array must be ``(n_subsets, n_players)``.

        Returns:
            The model's predictions on the restricted data points. The shape of the array is
                ``(n_subsets,)``.

        """
        output = np.zeros(len(coalitions), dtype=float)
        for i, coalition in enumerate(coalitions):
            if sum(coalition) == 0:
                output[i] = self.empty_prediction
                continue
            x_train_coal = self.x_train[:, coalition]
            x_explain_coal = self.x[:, coalition]
            self.model.fit(x_train_coal, self.y_train)
            pred = float(self.predict(x_explain_coal)[0])
            output[i] = pred
        # refit the model on the full training data to ensure it is in a consistent state
        self.model.fit(self.x_train, self.y_train)
        return output

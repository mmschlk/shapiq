"""End-to-end integration of contextual imputation with the public explainer."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from shapiq import ContextualImputer, TabularExplainer


def test_contextual_imputer_exact_shapley_values():
    """Recover the known attributions of an additive model."""
    data = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    labels = 2 * data[:, 0] + 3 * data[:, 1]
    imputer = ContextualImputer(LinearRegression, data, labels, x_test=data)
    explainer = TabularExplainer(
        imputer.model, data, imputer=imputer, approximator="exact", index="SV"
    )
    values = explainer.explain(np.array([2, 4]), budget=4)
    np.testing.assert_allclose([values[(0,)], values[(1,)]], [4, 12], atol=1e-10)
    np.testing.assert_allclose(values.baseline_value, 0, atol=1e-10)


def test_contextual_classifier_uses_the_same_scalar_output():
    """The public prediction and the coalition game explain the same class."""
    data = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    labels = (data[:, 0] + data[:, 1] > 0).astype(int)

    def predict_class_zero(model, x):
        return model.predict_proba(x)[:, 0]

    imputer = ContextualImputer(
        LogisticRegression, data, labels, x_test=data, predict_function=predict_class_zero
    )
    explainer = TabularExplainer(
        imputer.model, data, imputer=imputer, approximator="exact", index="SV"
    )
    x = np.array([[1, 1]])
    expected = imputer.predict(x)[0]
    assert not np.isclose(expected, imputer.model.predict_proba(x)[0, 1])
    np.testing.assert_allclose(explainer.predict(x), [expected])
    values = explainer.explain(x[0], budget=4)
    np.testing.assert_allclose(
        values.baseline_value + values[(0,)] + values[(1,)], expected, atol=1e-10
    )


@pytest.mark.parametrize("mismatch", ["model", "features", "class_index"])
def test_contextual_explainer_rejects_mismatched_configuration(mismatch):
    """Prevent accidentally explaining a different model or output."""
    data = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    labels = 2 * data[:, 0] + 3 * data[:, 1]
    imputer = ContextualImputer(LinearRegression, data, labels, empty_prediction=0.0)
    model = imputer.model
    kwargs = {}
    if mismatch == "model":
        model = LinearRegression().fit(data, labels)
    elif mismatch == "features":
        data = data[:, :1]
    else:
        kwargs["class_index"] = 0

    messages = {"model": "imputer.model", "features": "feature count", "class_index": "class_index"}
    with pytest.raises(ValueError, match=messages[mismatch]):
        TabularExplainer(model, data, imputer=imputer, **kwargs)


def test_contextual_callback_used_during_initial_validation():
    """The estimator's default prediction entry point need not be usable."""
    data = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    labels = 2 * data[:, 0] + 3 * data[:, 1]

    class CallbackOnlyRegressor(LinearRegression):
        def predict(self, X):
            msg = "Use the explicit prediction callback."
            raise RuntimeError(msg)

    imputer = ContextualImputer(
        CallbackOnlyRegressor,
        data,
        labels,
        empty_prediction=0,
        predict_function=LinearRegression.predict,
    )
    explainer = TabularExplainer(
        imputer.model, data, imputer=imputer, approximator="exact", index="SV"
    )
    values = explainer.explain(np.array([2, 4]), budget=4)
    np.testing.assert_allclose(explainer.predict(np.array([[2, 4]])), [16])
    np.testing.assert_allclose([values[(0,)], values[(1,)]], [4, 12], atol=1e-10)

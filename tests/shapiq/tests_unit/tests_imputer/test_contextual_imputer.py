"""Tests for model-agnostic Remove-and-Contextualize."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from shapiq.imputer.contextual_imputer import ContextualImputer


@pytest.fixture
def training_data():
    """Balanced independent features with known linear effects."""
    data = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    return data, 2 * data[:, 0] + 3 * data[:, 1]


def test_exact_coalition_values_and_model_isolation(training_data):
    """Fresh models fit only coalition columns, and full fits are reused."""
    data, labels = training_data
    models = []

    def factory():
        model = LinearRegression()
        models.append(model)
        return model

    imputer = ContextualImputer(factory, data, labels, x_test=data)
    imputer.fit(np.array([2, 4]))
    masks = np.array([[False, False], [True, False], [False, True], [True, True]])
    np.testing.assert_allclose(imputer(masks), [0, 4, 12, 16], atol=1e-12)
    np.testing.assert_allclose(imputer(masks[::-1]), [16, 12, 4, 0], atol=1e-12)
    assert len(models) == 5
    assert [model.n_features_in_ for model in models] == [2, 1, 1, 1, 1]
    np.testing.assert_allclose(imputer.model.coef_, [2, 3])
    np.testing.assert_allclose(imputer.predict(np.array([[2, 4]])), [16])


def test_class_probability_callback(training_data):
    """Classification callbacks can select probabilities without modifying the model."""
    data, _ = training_data
    labels = (data[:, 0] + data[:, 1] > 0).astype(int)

    def predict(model, x):
        return model.predict_proba(x)[:, 1]

    imputer = ContextualImputer(
        LogisticRegression, data, labels, x_test=data, predict_function=predict
    ).fit(np.array([1, 1]))
    masks = np.array([[True, False], [False, True], [True, True], [False, False]])
    expected = []
    for mask in masks[:3]:
        model = LogisticRegression().fit(data[:, mask], labels)
        expected.append(predict(model, np.ones((1, 2))[:, mask])[0])
    expected.append(predict(imputer.model, data).mean())
    np.testing.assert_allclose(imputer(masks), expected)
    assert not hasattr(imputer.model, "_shapiq_predict_function")


def test_empty_and_full_coalitions_do_not_create_more_models(training_data):
    """An explicit baseline works even without a fitted explanation point."""
    data, labels = training_data
    models = []

    def factory():
        model = LinearRegression()
        models.append(model)
        return model

    imputer = ContextualImputer(factory, data, labels, empty_prediction=7.0)
    np.testing.assert_array_equal(imputer(np.zeros((2, 2), dtype=bool)), [7, 7])
    imputer.fit(np.array([1, 1]))
    np.testing.assert_allclose(imputer(np.ones((2, 2), dtype=bool)), [5, 5])
    assert len(models) == 1


def test_failed_partial_fit_preserves_full_model(training_data):
    """A failure in a new estimator does not corrupt the reference estimator."""
    data, labels = training_data

    class PartialFailure(LinearRegression):
        def fit(self, X, y):
            if X.shape[1] == 1:
                msg = "partial fit failed"
                raise RuntimeError(msg)
            return super().fit(X, y)

    imputer = ContextualImputer(
        PartialFailure, data, labels, empty_prediction=0.0
    ).fit(np.array([2, 4]))
    with pytest.raises(RuntimeError, match="partial fit failed"):
        imputer(np.array([[True, False]]))
    np.testing.assert_allclose(imputer.predict(np.array([[2, 4]])), [16])
    assert imputer.model.n_features_in_ == 2


def test_factory_must_return_fresh_model(training_data):
    """Reject factories that would refit the reference estimator in place."""
    data, labels = training_data
    model = LinearRegression()
    imputer = ContextualImputer(
        lambda: model, data, labels, empty_prediction=0.0
    ).fit(np.array([1, 1]))
    with pytest.raises(ValueError, match="fresh estimator"):
        imputer(np.array([[True, False]]))
    assert model.n_features_in_ == 2


@pytest.mark.parametrize(
    ("data", "labels", "kwargs", "message"),
    [
        (np.ones(2), np.ones(2), {"empty_prediction": 0}, "x_train"),
        (np.empty((0, 2)), np.empty(0), {"empty_prediction": 0}, "x_train"),
        (np.ones((2, 2)), np.ones(1), {"empty_prediction": 0}, "y_train"),
        (np.ones((2, 2)), np.ones(2), {}, "x_test or"),
        (np.ones((2, 2)), np.ones(2), {"x_test": np.ones((2, 1))}, "x_test must"),
        (np.ones((2, 2)), np.ones(2), {"empty_prediction": np.nan}, "finite"),
    ],
)
def test_invalid_training_inputs(data, labels, kwargs, message):
    """Invalid training and baseline shapes fail before fitting."""
    with pytest.raises(ValueError, match=message):
        ContextualImputer(LinearRegression, data, labels, **kwargs)


@pytest.mark.parametrize("x", [np.ones(3), np.ones((2, 2)), np.ones((2, 1))])
def test_invalid_explanation_shape(training_data, x):
    """The imputer expects a single point with the original feature count."""
    data, labels = training_data
    imputer = ContextualImputer(LinearRegression, data, labels, empty_prediction=0)
    with pytest.raises(ValueError, match="exactly one row"):
        imputer.fit(x)


@pytest.mark.parametrize("invalid_output", [np.ones((4, 2)), np.full(4, np.nan)])
def test_invalid_prediction_callback(training_data, invalid_output):
    """Reject ambiguous or nonfinite model predictions."""
    data, labels = training_data
    with pytest.raises(ValueError, match="finite scalar"):
        ContextualImputer(
            LinearRegression,
            data,
            labels,
            x_test=data,
            predict_function=lambda model, x: invalid_output,
        )

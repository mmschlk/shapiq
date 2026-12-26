"""Tests for model-agnostic Remove-and-Contextualize."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


@pytest.mark.parametrize("partial", [False, True])
def test_refit_invalidates_precomputed_values(training_data, partial):
    """Stored predictions belong to the previous explanation point only."""
    data, labels = training_data
    imputer = ContextualImputer(LinearRegression, data, labels, empty_prediction=7.0)
    imputer.fit(np.array([2, 4]))
    assert imputer.grand_coalition_value == pytest.approx(16)
    masks = np.array([[False, False], [True, False], [False, True], [True, True]])
    imputer.precompute(masks[1:2] if partial else None)
    assert imputer.precomputed
    assert imputer.n_values_stored == (1 if partial else 4)

    imputer.fit(np.array([-1, 2]))
    assert not imputer.precomputed
    assert imputer.n_values_stored == 0
    np.testing.assert_allclose(imputer(masks), [7, -2, 6, 4], atol=1e-12)
    assert imputer.grand_coalition_value == pytest.approx(4)
    assert imputer.empty_coalition_value == pytest.approx(7)


def test_refit_invalidates_cached_grand_coalition(training_data):
    """Even without precompute, the cached grand coalition belongs to the old point."""
    data, labels = training_data
    imputer = ContextualImputer(LinearRegression, data, labels, empty_prediction=0)
    imputer.fit(np.array([2, 4]))
    assert imputer.grand_coalition_value == pytest.approx(16)
    imputer.fit(np.array([-1, 2]))
    assert imputer.grand_coalition_value == pytest.approx(4)


def test_cached_models_reused_across_explanation_points(training_data):
    """Reuse fitted models but never predictions across points."""
    data, labels = training_data
    models = []

    def factory():
        model = LinearRegression()
        models.append(model)
        return model

    cached = ContextualImputer(factory, data, labels, empty_prediction=0, max_cached_models=2)
    uncached = ContextualImputer(LinearRegression, data, labels, empty_prediction=0)
    masks = np.array([[False, False], [True, False], [False, True], [True, True], [True, False]])
    for point in (np.array([2, 4]), np.array([-1, 2])):
        np.testing.assert_allclose(cached.fit(point)(masks), uncached.fit(point)(masks))
    assert len(models) == 3  # reference plus one fit per proper coalition
    cached.clear_model_cache()
    np.testing.assert_allclose(cached(masks), uncached(masks))
    assert len(models) == 5


def test_model_cache_evicts_least_recently_used():
    """Limit retained estimators and promote cache hits to most recently used."""
    data = np.array(list(np.ndindex(2, 2, 2)))
    labels = data @ np.array([2, 3, 5])
    fit_count = 0

    def factory():
        nonlocal fit_count
        fit_count += 1
        return LinearRegression()

    imputer = ContextualImputer(
        factory, data, labels, empty_prediction=0, max_cached_models=2
    ).fit(np.array([1, 1, 1]))
    a, b, c = np.eye(3, dtype=bool)
    imputer(np.array([a, b, a, c, a]))
    assert fit_count == 4  # reference, A, B, C; A retained after hit
    imputer(np.array([b]))
    assert fit_count == 5  # B had been evicted


@pytest.mark.parametrize("limit", [-1, 1.5, True])
def test_invalid_cache_limit(training_data, limit):
    """Reject invalid or ambiguous sizes before fitting a model."""
    data, labels = training_data
    with pytest.raises(ValueError, match="max_cached_models"):
        ContextualImputer(
            LinearRegression, data, labels, empty_prediction=0, max_cached_models=limit
        )


@pytest.mark.parametrize("cache_size", [0, 6])
def test_configure_model_remaps_pipeline_columns(cache_size):
    """Original feature indices allow column-based pipelines to fit any subset."""
    data = np.array(list(np.ndindex(2, 3, 2)))
    labels = 2 * data[:, 0] + 3 * (data[:, 1] == 1) + 5 * data[:, 2]
    configured = []

    def factory():
        return Pipeline(
            [
                (
                    "preprocessing",
                    ColumnTransformer(
                        [("categorical", OneHotEncoder(handle_unknown="ignore"), [1])],
                        remainder="passthrough",
                    ),
                ),
                ("regression", LinearRegression()),
            ]
        )

    def configure(model, features):
        configured.append(features)
        categorical = [i for i, original in enumerate(features) if original == 1]
        model.set_params(
            preprocessing__transformers=[
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ]
        )

    imputer = ContextualImputer(
        factory,
        data,
        labels,
        x_test=data,
        max_cached_models=cache_size,
        configure_model=configure,
    )
    masks = np.array(list(np.ndindex(2, 2, 2)), dtype=bool)
    # Independent balanced inputs make the conditional subset effects analytic.
    for point in (np.array([1, 1, 1]), np.array([0, 2, 0])):
        baseline = labels.mean()
        contributions = np.array(
            [2 * point[0] - 1, 3 * (point[1] == 1) - 1, 5 * point[2] - 2.5]
        )
        np.testing.assert_allclose(
            imputer.fit(point)(masks), baseline + masks @ contributions, atol=1e-10
        )
    assert configured[0] == (0, 1, 2)
    assert set(configured) == {(0, 1, 2), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)}
    assert len(configured) == (7 if cache_size else 13)
    assert imputer.model.named_steps["preprocessing"].transformers[0][2] == [1]


def test_configure_model_failure_is_not_cached(training_data):
    """Failed configuration must not contaminate the reference or enter the cache."""
    data, labels = training_data
    configured = []

    def configure(model, features):
        configured.append(features)
        if features == (0,) and configured.count((0,)) == 1:
            msg = "configuration failed"
            raise RuntimeError(msg)

    imputer = ContextualImputer(
        LinearRegression,
        data,
        labels,
        empty_prediction=0,
        max_cached_models=1,
        configure_model=configure,
    ).fit(np.array([2, 4]))
    mask = np.array([[True, False]])
    with pytest.raises(RuntimeError, match="configuration failed"):
        imputer(mask)
    np.testing.assert_allclose(imputer.predict(np.array([[2, 4]])), [16])
    np.testing.assert_allclose(imputer(mask), [4])
    np.testing.assert_allclose(imputer(mask), [4])
    assert configured == [(0, 1), (0,), (0,)]


@pytest.fixture
def inplace_pipeline_data():
    """Independent shifted/scaled features and an in-place preprocessing pipeline."""
    data = np.array([[10.0, 100.0], [10.0, 140.0], [20.0, 100.0], [20.0, 140.0]])
    labels = data @ np.array([2.0, 3.0])

    def factory():
        return Pipeline(
            [("scaler", StandardScaler(copy=False)), ("regression", LinearRegression())]
        )

    return data, labels, factory


@pytest.mark.parametrize("use_callback", [False, True])
def test_inplace_preprocessing_preserves_reference_data(inplace_pipeline_data, use_callback):
    """Computing the baseline must not modify the caller's reference data."""
    data, labels, factory = inplace_pipeline_data
    reference = data.copy()
    imputer = ContextualImputer(
        factory,
        data,
        labels,
        x_test=reference,
        predict_function=(lambda model, x: model.predict(x)) if use_callback else None,
    )
    np.testing.assert_array_equal(reference, data)
    assert imputer.empty_prediction == pytest.approx(labels.mean())


@pytest.mark.parametrize("use_callback", [False, True])
def test_inplace_preprocessing_preserves_prediction_point(inplace_pipeline_data, use_callback):
    """Public predictions must be repeatable without mutating caller data."""
    data, labels, factory = inplace_pipeline_data
    imputer = ContextualImputer(
        factory,
        data,
        labels,
        empty_prediction=labels.mean(),
        predict_function=(lambda model, x: model.predict(x)) if use_callback else None,
    )
    point = np.array([[25.0, 160.0]])
    np.testing.assert_allclose(imputer.predict(point), [530.0])
    np.testing.assert_array_equal(point, [[25.0, 160.0]])
    np.testing.assert_allclose(imputer.predict(point), [530.0])


@pytest.mark.parametrize("cache_size", [0, 2])
@pytest.mark.parametrize("use_callback", [False, True])
def test_inplace_preprocessing_does_not_change_later_coalitions(
    inplace_pipeline_data, cache_size, use_callback
):
    """Repeated grand coalitions cannot change subset predictions in the same batch."""
    data, labels, factory = inplace_pipeline_data
    point = np.array([[25.0, 160.0]])
    imputer = ContextualImputer(
        factory,
        data,
        labels,
        empty_prediction=labels.mean(),
        max_cached_models=cache_size,
        predict_function=(lambda model, x: model.predict(x)) if use_callback else None,
    ).fit(point)
    masks = np.array(
        [[True, True], [True, False], [False, True], [True, True], [False, False]]
    )
    # Analytic values from the additive model: omitted features contribute their
    # original training mean. In particular the full prediction repeats unchanged.
    expected = np.array([530.0, 410.0, 510.0, 530.0, 390.0])
    np.testing.assert_allclose(imputer(masks), expected, atol=1e-10)
    np.testing.assert_allclose(imputer(masks[::-1]), expected[::-1], atol=1e-10)
    np.testing.assert_allclose(imputer(masks), expected, atol=1e-10)
    np.testing.assert_array_equal(imputer.x, point)
    imputer.precompute()
    np.testing.assert_allclose(imputer(masks), expected, atol=1e-10)
    np.testing.assert_array_equal(imputer.x, point)

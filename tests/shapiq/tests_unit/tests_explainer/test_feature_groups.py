"""Tests for grouped tabular feature explanations."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from shapiq import Explainer, KernelSHAP, TabularExplainer
from shapiq.imputer import BaselineImputer


BACKGROUND = np.array([[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 3.0], [0.0, 0.0, 1.0, 5.0]])
POINT = np.array([0.0, 1.0, 0.0, 8.0])


def _one_hot_model(rows):
    """Reject partially imputed categories to detect invalid model inputs."""
    np.testing.assert_array_equal(rows[:, :3].sum(axis=1), 1)
    assert np.all(np.isin(rows[:, :3], [0, 1]))
    return (rows[:, :3] @ np.array([1.0, 4.0, 8.0])) * rows[:, 3]


def _sum_model(rows):
    return rows.sum(axis=1)


@pytest.mark.parametrize("approximator", ["exact", "auto", KernelSHAP(n=2)])
def test_grouped_one_hot_validity_and_efficiency(approximator):
    """Only complete one-hot categories reach the model; group values match manual SV."""
    explainer = TabularExplainer(
        _one_hot_model, BACKGROUND, feature_groups=[[0, 1, 2]],
        approximator=approximator, random_state=42,
    )
    result = explainer.explain(POINT, budget=4)
    assert explainer.feature_groups == ((0, 1, 2), (3,))
    assert result.n_players == 2
    assert explainer.imputer.n_players == 4
    assert result.baseline_value == pytest.approx(18)
    assert result[(0,)] == pytest.approx(-11 / 3, abs=1e-5)
    assert result[(1,)] == pytest.approx(53 / 3, abs=1e-5)
    assert result.values.sum() == pytest.approx(32, abs=1e-5)
    if result.estimation_budget is not None:
        assert result.estimation_budget <= 4


def test_permutation_approximator_accepts_single_coalitions():
    """Permutation sampling passes both individual masks and batched masks to the game."""
    explainer = TabularExplainer(
        _one_hot_model, BACKGROUND, feature_groups=[[0, 1, 2]],
        approximator="permutation", random_state=42,
    )
    result = explainer.explain(POINT, budget=100)
    assert result.n_players == 2
    assert result.estimation_budget <= 100
    assert result.values.sum() == pytest.approx(32, abs=1e-5)


def test_group_interaction_matches_quotient_game():
    """Pairwise SII is the second difference of the two-player grouped game."""
    explainer = TabularExplainer(
        _one_hot_model, BACKGROUND, feature_groups=[[0, 1, 2]],
        approximator="exact", index="SII", max_order=2,
    )
    result = explainer.explain(POINT, budget=1)
    assert result.n_players == 2
    assert result[(0, 1)] == pytest.approx(2)


def test_unspecified_columns_and_group_order():
    """Explicit order, singleton completion and integer NumPy indices are supported."""
    groups = [[np.int64(3), 1], [2]]
    explainer = TabularExplainer(
        _sum_model, BACKGROUND, feature_groups=groups, approximator="exact",
    )
    groups[0].append(0)  # caller mutation must not affect configuration
    assert explainer.feature_groups == ((3, 1), (2,), (0,))
    result = explainer.explain(POINT, budget=1)
    expected = POINT - BACKGROUND.mean(axis=0)
    assert result[(0,)] == pytest.approx(expected[3] + expected[1])
    assert result[(1,)] == pytest.approx(expected[2])
    assert result[(2,)] == pytest.approx(expected[0])


@pytest.mark.parametrize("groups", [None, []])
def test_identity_partition_preserves_default_behavior(groups):
    """Grouping is opt-in and an empty grouping has one player per original column."""
    args = dict(model=_sum_model, data=BACKGROUND, approximator="exact")
    original = TabularExplainer(**args).explain(POINT, budget=1)
    explainer = TabularExplainer(**args, feature_groups=groups)
    result = explainer.explain(POINT, budget=1)
    assert explainer.feature_groups == ((0,), (1,), (2,), (3,))
    np.testing.assert_allclose(result.values, original.values)


@pytest.mark.parametrize(
    "groups", [[[0, 1], [1]], [[0, 0]], [[-1]], [[4]], [[]], [[True]], [[1.0]], [1]],
)
def test_invalid_feature_groups(groups):
    """Reject overlapping, empty, noninteger and invalid column groups."""
    with pytest.raises(ValueError, match="[Ff]eature"):
        TabularExplainer(_sum_model, BACKGROUND, feature_groups=groups)


def test_group_dimension_and_order_validation():
    """Custom approximators and interaction order must agree with the grouped player count."""
    with pytest.raises(ValueError, match="2 players"):
        TabularExplainer(
            _sum_model, BACKGROUND, feature_groups=[[0, 1, 2]], approximator=KernelSHAP(n=4),
        )
    with pytest.raises(ValueError, match="max_order"):
        TabularExplainer(
            _sum_model, BACKGROUND, feature_groups=[[0, 1, 2]], index="SII", max_order=3,
        )


@pytest.mark.parametrize("approximator", ["exact", "auto"])
def test_all_columns_one_group(approximator):
    """The grand and empty coalitions suffice when all columns form one player."""
    explainer = TabularExplainer(
        _sum_model, BACKGROUND, feature_groups=[[0, 1, 2, 3]], approximator=approximator,
    )
    result = explainer.explain(POINT, budget=2)
    assert result.n_players == 1
    assert result[(0,)] == pytest.approx(POINT.sum() - BACKGROUND.sum(axis=1).mean())


def test_direct_dispatch_and_repeated_explanation():
    """Generic Explainer dispatch and explain_X preserve grouping while refitting the point."""
    explainer = Explainer(
        _one_hot_model, BACKGROUND, feature_groups=[[0, 1, 2]], approximator="exact",
    )
    points = np.vstack([POINT, BACKGROUND[0]])
    results = explainer.explain_X(points, budget=1)
    assert len(results) == 2
    for point, result in zip(points, results, strict=True):
        assert result.n_players == 2
        assert result.values.sum() == pytest.approx(_one_hot_model(point[None])[0])


def test_custom_valid_baseline_imputer():
    """A fixed valid reference row also preserves whole one-hot categories."""
    imputer = BaselineImputer(_one_hot_model, BACKGROUND[0])
    explainer = TabularExplainer(
        _one_hot_model, BACKGROUND, feature_groups=[[0, 1, 2]],
        approximator="exact", imputer=imputer,
    )
    result = explainer.explain(POINT, budget=1)
    assert result.baseline_value == pytest.approx(2)
    assert result.values.sum() == pytest.approx(32)


def test_grouped_real_classifier():
    """The binary classifier path retains the model's original feature dimension."""
    train = np.column_stack((np.eye(3).repeat(5, axis=0), np.tile(np.arange(5), 3)))
    targets = (train[:, 1] + train[:, 3] > 2).astype(int)
    model = LogisticRegression(random_state=42).fit(train, targets)
    point = np.array([0.0, 1.0, 0.0, 4.0])
    explainer = TabularExplainer(
        model, train, feature_groups=[[0, 1, 2]], approximator="exact", sample_size=None,
    )
    result = explainer.explain(point, budget=4)
    assert result.n_players == 2
    assert result.baseline_value == pytest.approx(model.predict_proba(train)[:, 1].mean())
    assert result.values.sum() == pytest.approx(model.predict_proba(point[None])[0, 1])

"""End-to-end integration of contextual imputation with the public explainer."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression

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

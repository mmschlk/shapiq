"""Opt-in real-checkpoint tests for model-agnostic contextualization.

Install the relevant external library and its PyTorch dependencies, and supply a
compatible local classification checkpoint using one or both environment variables:

    TABPFN_CHECKPOINT=/path/to/tabpfn-v2-classifier.ckpt
    TABICL_CHECKPOINT=/path/to/tabicl-classifier-v2-20260212.ckpt

Run this file with pytest. Each backend is skipped unless its checkpoint is configured.
A configured but missing checkpoint, failed import, or inference error fails the test.
No model download is requested by the test.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from shapiq import ContextualImputer, TabularExplainer


@pytest.mark.external_libraries
@pytest.mark.parametrize("backend", ["tabpfn", "tabicl"])
def test_contextual_real_checkpoint(backend):
    """Match independently contextualized classifiers and conserve the predicted score."""
    checkpoint = os.environ.get(f"{backend.upper()}_CHECKPOINT")
    if not checkpoint:
        pytest.skip(f"Set {backend.upper()}_CHECKPOINT to a compatible local checkpoint.")
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        pytest.fail(f"{backend.upper()}_CHECKPOINT is not an existing file: {path}")

    if backend == "tabpfn":
        from tabpfn import TabPFNClassifier

        def factory():
            return TabPFNClassifier(
                model_path=path,
                device="cpu",
                n_estimators=1,
                fit_mode="low_memory",
                random_state=42,
            )

        def configure(model, features):
            # Column 1 is categorical in the full training array. Its local index
            # becomes 0 when column 0 is removed.
            model.categorical_features_indices = [
                i for i, original in enumerate(features) if original == 1
            ]

    else:
        from tabicl import TabICLClassifier

        def factory():
            return TabICLClassifier(
                model_path=path,
                allow_auto_download=False,
                device="cpu",
                n_estimators=1,
                random_state=42,
                n_jobs=1,
            )

        configure = None

    def predict(model, x):
        return model.predict_proba(x)[:, 1]

    data = np.array([[x, category] for x in range(-3, 3) for category in (0, 1)], dtype=float)
    labels = (data[:, 0] + 2 * data[:, 1] > 0).astype(int)
    reference = data[[0, 3, 8, 11]]
    points = np.array([[-2, 1], [2, 0]], dtype=float)
    masks = np.array([[False, False], [True, False], [False, True], [True, True]])

    imputer = ContextualImputer(
        factory,
        data,
        labels,
        x_test=reference,
        predict_function=predict,
        configure_model=configure,
        max_cached_models=2,
    )
    explainer = TabularExplainer(
        imputer.model, reference, imputer=imputer, approximator="exact", index="SV"
    )

    reference_predictions = predict(imputer.model, reference)
    baseline = reference_predictions.mean()
    full_predictions = np.array(
        [predict(imputer.model, point[None, :])[0] for point in points]
    )
    expected = np.tile(baseline, (len(points), len(masks)))
    expected[:, -1] = full_predictions
    for i, mask in enumerate(masks[1:3], start=1):
        direct = factory()
        if configure is not None:
            configure(direct, tuple(int(feature) for feature in np.flatnonzero(mask)))
        direct.fit(data[:, mask], labels)
        expected[:, i] = [predict(direct, point[None, mask])[0] for point in points]
        del direct

    # Match the game's single-row prediction calls, without assuming that predictions
    # from a tabular foundation model are invariant to the test batch.
    for i, point in enumerate(points):
        values = imputer.fit(point)(masks)
        np.testing.assert_allclose(values, expected[i], rtol=1e-4, atol=1e-5)
        explanation = explainer.explain(point, budget=4)
        np.testing.assert_allclose(
            explanation.baseline_value + explanation[(0,)] + explanation[(1,)],
            values[-1],
            rtol=1e-4,
            atol=1e-5,
        )

    np.testing.assert_allclose(
        predict(imputer.model, reference), reference_predictions, rtol=1e-4, atol=1e-5
    )
    assert imputer.model.n_features_in_ == data.shape[1]

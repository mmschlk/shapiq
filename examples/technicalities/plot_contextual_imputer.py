"""
Contextualizing Tabular Models
=============================

The :class:`~shapiq.imputer.ContextualImputer` trains a model for each feature subset, rather
than imputing missing feature values into a fixed model. This defines a retraining-based game.
For repeated explanations of deterministic models, fitted subset estimators can be reused
while their predictions are recomputed for each explanation point.

This small benchmark uses a random forest and exact Shapley values. Actual runtime and
memory costs depend on the estimator, data, feature count and coalition budget.
"""

from __future__ import annotations

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from shapiq import ContextualImputer, TabularExplainer

rng = np.random.default_rng(42)
data = rng.normal(size=(240, 5))
labels = data[:, 0] * data[:, 1] + 2 * data[:, 2] - data[:, 3] + 0.3 * data[:, 4]
points = rng.normal(size=(10, 5))

# %%
# Define a deterministic model factory. Each invocation returns an independent estimator.
# Cache sizes count estimators, not memory in bytes; the full reference model is separate.


def run_experiment(cache_size: int) -> tuple[np.ndarray, int, float]:
    """Explain ten predictions and return their attributions, fit count and runtime."""
    fit_count = 0

    def factory() -> RandomForestRegressor:
        nonlocal fit_count
        fit_count += 1
        return RandomForestRegressor(
            n_estimators=12, max_depth=5, random_state=42, n_jobs=1
        )

    start = perf_counter()
    imputer = ContextualImputer(
        factory, data, labels, x_test=data, max_cached_models=cache_size
    )
    explainer = TabularExplainer(
        imputer.model, data, imputer=imputer, approximator="exact", index="SV"
    )
    explanations = [explainer.explain(point, budget=32) for point in points]
    values = np.array([[value[(i,)] for i in range(5)] for value in explanations])
    return values, fit_count, perf_counter() - start


# %%
# With five features there are 30 proper nonempty coalitions. A cache of this size can
# reuse all their fits across the ten explanation points. The empty coalition needs no
# model and the grand coalition reuses the full reference estimator in both modes.

uncached_values, uncached_fits, uncached_seconds = run_experiment(0)
cached_values, cached_fits, cached_seconds = run_experiment(30)

np.testing.assert_allclose(uncached_values, cached_values, rtol=0, atol=1e-12)

fig, ax = plt.subplots(figsize=(6, 3))
bars = ax.bar(["Without cache", "30 cached models"], [uncached_fits, cached_fits])
ax.bar_label(bars)
ax.set_ylabel("Estimator fits")
ax.set_title("Ten exact explanations, five features")
fig.tight_layout()
plt.show()

print(f"Uncached: {uncached_seconds:.3f}s; cached: {cached_seconds:.3f}s")

# %%
# Models with Feature-Dependent Configuration
# -------------------------------------------
# Some estimators take column positions as parameters. For example, TabPFN accepts
# ``categorical_features_indices`` relative to the data passed to its fit method.
# When a preceding column is dropped, an original index of 3 can become 1. The
# ``configure_model`` hook receives the retained *original* indices in their original
# order, so parameters can be remapped before each new fit. It also runs before the
# full reference fit and is not called again for cache hits.
#
# The following illustrates a binary classifier, assuming columns 1 and 3 are
# categorical and ``train_x``, ``train_y``, and ``reference_x`` are prepared arrays.
# Set a compatible local TabPFN checkpoint to avoid a weight download.
#
# .. code-block:: python
#
#    from tabpfn import TabPFNClassifier
#
#    categorical = {1, 3}
#
#    def factory():
#        return TabPFNClassifier(
#            model_path="/path/to/tabpfn-v2-classifier.ckpt",
#            n_estimators=1,
#            device="cpu",
#            random_state=42,
#        )
#
#    def configure(model, features):
#        model.categorical_features_indices = [
#            i for i, original in enumerate(features) if original in categorical
#        ]
#
#    imputer = ContextualImputer(
#        factory, train_x, train_y,
#        x_test=reference_x,
#        configure_model=configure,
#        predict_function=lambda model, x: model.predict_proba(x)[:, 1],
#    )
#    explainer = TabularExplainer(imputer.model, reference_x, imputer=imputer)
#    values = explainer.explain(reference_x[0], budget=128)
#
# For TabICL, a factory can instead construct a ``TabICLClassifier`` with a compatible
# local checkpoint and ``allow_auto_download=False``. Numerical inputs can usually be
# passed without a column-configuration hook. In both cases the prediction callback
# selects the same class-probability column for every coalition.
#
# Opt-in integration tests in
# ``tests/shapiq/tests_unit/tests_imputer/test_contextual_foundation_models.py``
# compare each coalition against direct fits. With the model libraries installed,
# set ``TABPFN_CHECKPOINT`` and/or ``TABICL_CHECKPOINT`` to existing compatible classifier
# checkpoints, then run that test file with pytest. This allows CPU smoke tests without
# automatically retrieving model weights during the test run.

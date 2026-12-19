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

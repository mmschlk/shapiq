"""\
Explain one-hot-encoded features as groups
==========================================

One categorical variable can become several columns after one-hot encoding. Treating
those columns as independent players can expose invalid combinations to the model.
Group them so each category is observed or missing as a whole; the model still receives
its original input columns. This computes Shapley values on a quotient game, not a
post-hoc sum of individual column explanations.
"""

from __future__ import annotations

import numpy as np

import shapiq

# %%
# A simple prediction function with three one-hot columns for a category and one
# numeric feature. The background contains one valid row for each category.

background = np.array([[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 3.0], [0.0, 0.0, 1.0, 5.0]])
x = np.array([0.0, 1.0, 0.0, 8.0])


def model(rows: np.ndarray) -> np.ndarray:
    return (rows[:, :3] @ np.array([1.0, 4.0, 8.0])) * rows[:, 3]


# %%
# Explain the category and the numeric feature
# -------------------------------------------
# With joint marginal imputation, an absent category takes all three columns from
# a single valid background row. The listed columns form player 0; the unlisted
# numeric column becomes player 1. Exact evaluation now requires four coalitions
# rather than sixteen, and a standard approximator can also operate on these groups.

explainer = shapiq.TabularExplainer(
    model=model,
    data=background,
    feature_groups=[[0, 1, 2]],
    imputer="marginal",
    joint_marginal_distribution=True,
    sample_size=None,
    approximator="exact",
)
values = explainer.explain(x, budget=4)
print(explainer.feature_groups)  # ((0, 1, 2), (3,))
print(values)
values.plot_waterfall(feature_names=["Category", "Quantity"])

# %%
# Grouping applies to coalition masks, not the imputation distribution. Independent
# marginal draws or a column-wise mean baseline can still produce invalid one-hot
# rows. Use joint marginal draws with valid background rows, or provide a valid
# reference row with a baseline imputer. Groups must be disjoint; this also works
# for any collection of columns that should always be treated together.

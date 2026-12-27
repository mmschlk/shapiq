"""Conversion utilities for XGBoost and LightGBM models to the unified internal tree format."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

from xgboost import Booster, XGBClassifier, XGBModel, XGBRegressor

from .cext import (
    parse_xgboost_ubjson_treemodels,  # ty: ignore[unresolved-import]
)
from .common import register

if TYPE_CHECKING:
    from shapiq.tree.base import TreeModel


# Objectives that store `base_score` in probability space. TreeSHAP-IQ models
# the margin (raw) output, so the parser needs `logit(base_score)` instead of
# the stored value for these objectives.
_LOGIT_OBJECTIVES = frozenset({"binary:logistic", "reg:logistic"})


def _xgboost_margin_base_score(cfg: dict, class_label: int) -> float:
    """Return the XGBoost base score in margin (raw) space.

    Reads ``base_score`` and ``objective`` from the booster config and applies
    the link function for objectives that store ``base_score`` in probability
    space.  A negative ``class_label`` means "unspecified" and resolves to class ``1``
    for multiclass models and ``0`` otherwise — the same default the C parser applies
    when filtering trees, so the base score always matches the selected class.
    """
    learner = cfg["learner"]
    objective = learner["learner_train_param"]["objective"]
    raw_field = learner["learner_model_param"]["base_score"].strip("[]")
    tokens = [tok for tok in raw_field.split(",") if tok]
    if class_label < 0:
        num_class = int(learner["learner_model_param"].get("num_class", "0") or 0)
        class_label = 1 if num_class > 1 else 0
    base = float(tokens[min(class_label, len(tokens) - 1)])

    if objective in _LOGIT_OBJECTIVES:
        eps = 1e-15
        p = min(max(base, eps), 1.0 - eps)
        return math.log(p / (1.0 - p))
    return base


def prediction_booster(model: XGBModel | Booster) -> Booster:
    """Return the boosting rounds used by the model's default prediction."""
    if isinstance(model, Booster):
        return model
    booster = model.get_booster()
    best_iteration = getattr(model, "best_iteration", None)
    if best_iteration is None or best_iteration + 1 == booster.num_boosted_rounds():
        return booster
    # Slice by round before parsing so each round keeps all of its trees and the
    # parser distributes the base score over only the selected trees.
    return booster[: best_iteration + 1]


def convert_xgboost_model(
    model: XGBRegressor | XGBClassifier | Booster, class_label: int | None = None
) -> list[TreeModel]:
    """Convert an XGBoost model to the unified internal tree format used by shapiq.

    Scikit-learn estimators use the rounds through ``best_iteration`` when present.
    A native ``Booster`` uses all rounds, matching its default ``predict`` behavior.
    For multiclass models, all trees for ``class_label`` in those rounds are returned,
    including parallel trees. ``class_label=None`` defaults to class ``1``,
    consistent with the other converters. For binary classifiers, which model the class-``1``
    log-odds, ``class_label=0`` negates the trees to model the class-``0`` log-odds.
    Regression models are returned unchanged.

    Args:
        model: The XGBoost regressor or classifier to convert.
        class_label: For classifiers, the class index to explain. Defaults to ``None``,
            which selects class ``1``. Ignored for regression models.

    Returns:
        A list of ``TreeModel`` instances, one per selected tree.
    """
    booster = prediction_booster(model)
    cfg = json.loads(booster.save_config())
    if class_label is None:
        class_label = -1  # sentinel: the parser defaults to class 1
    margin_base_score = _xgboost_margin_base_score(cfg, class_label)
    trees = parse_xgboost_ubjson_treemodels(
        booster.save_raw(),
        class_label,
        margin_base_score,
        isinstance(model, XGBClassifier),
    )
    for tree in trees:
        # XGBoost casts prediction inputs to float32 before comparing against its float32
        # thresholds; the explainers must route the same way (see TreeModel.cast_input)
        tree.input_precision = "float32"
    return trees


register(XGBRegressor, convert_xgboost_model)
register(XGBClassifier, convert_xgboost_model)
register(Booster, convert_xgboost_model)

"""Tabular Explainer class for the shapiq package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast
from warnings import warn

import numpy as np

from shapiq.approximator.base import Approximator
from shapiq.explainer.base import Explainer
from shapiq.game_theory.indices import is_empty_value_the_baseline

from .configuration import ValidApproximatorTypes, setup_approximator
from .custom_types import ValidApproximationExplainerIndices

if TYPE_CHECKING:
    from collections.abc import Sequence

    from shapiq.imputer.base import Imputer
    from shapiq.interaction_values import InteractionValues
    from shapiq.typing import Model


TabularExplainerApproximators = Literal[ValidApproximatorTypes, "exact"]
TabularExplainerImputers = Literal["marginal", "baseline", "conditional"]
TabularExplainerIndices = ValidApproximationExplainerIndices


class TabularExplainer(Explainer):
    """The tabular explainer as the main interface for the shapiq package.

    The ``TabularExplainer`` class is the main interface for the ``shapiq`` package and tabular
    data. It can be used to explain the predictions of any model by estimating the Shapley
    interaction values.

    Attributes:
        index: Type of Shapley interaction index to use.
        data: A background data to use for the explainer.

    Properties:
        baseline_value: A baseline value of the explainer.

    """

    def __init__(
        self,
        model: Model,
        data: np.ndarray,
        *,
        class_index: int | None = None,
        imputer: Imputer | TabularExplainerImputers = "marginal",
        approximator: (
            Literal["auto"] | TabularExplainerApproximators | Approximator[TabularExplainerIndices]
        ) = "auto",
        index: TabularExplainerIndices = "SV",
        max_order: int = 1,
        random_state: int | None = None,
        verbose: bool = False,
        feature_groups: Sequence[Sequence[int]] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initializes the TabularExplainer.

        Args:
            model: The model to be explained as a callable function expecting data points as input
                and returning 1-dimensional predictions.

            data: A background dataset to be used for imputation.

            class_index: The class index of the model to explain. Defaults to ``None``, which will
                set the class index to ``1`` per default for classification models and is ignored
                for regression models.

            imputer: Either an :class:`~shapiq.games.imputer.Imputer` as implemented in the
                :mod:`~shapiq.games.imputer` module, or a literal string from
                ``["marginal", "baseline", "conditional"]``. Defaults to ``"marginal"``, which
                initializes the default
                :class:`~shapiq.games.imputer.marginal_imputer.MarginalImputer` with its default
                parameters or as provided in ``kwargs``.

            approximator: An :class:`~shapiq.approximator.Approximator` object to use for the
                explainer or a literal string from
                ``["auto", "spex", "montecarlo", "svarm", "permutation", "regression",
                "proxyshap", "proxyspex", "exact"]``. Defaults to ``"auto"``
                which automatically selects: :class:`~shapiq.approximator.KernelSHAP` for ``"SV"``,
                :class:`~shapiq.approximator.KernelSHAPIQ` for ``"SII"``/``"k-SII"``,
                :class:`~shapiq.approximator.RegressionFSII` for ``"FSII"``,
                :class:`~shapiq.approximator.RegressionFBII` for ``"FBII"``, and
                :class:`~shapiq.approximator.SVARMIQ` for ``"STII"``. ``"exact"`` computes the
                exact values with :class:`~shapiq.game_theory.exact.ExactComputer` and ignores the
                ``budget``. It costs ``2**n_features`` coalition evaluations per explanation, so it
                is only feasible for a small number of features (or feature groups).

            index: The index to explain the model with. Defaults to ``"SV"`` which computes the
                Shapley value. Options: ``"SV"`` (Shapley value), ``"k-SII"``
                (k-Shapley Interaction Index), ``"FSII"`` (Faithful Shapley Interaction Index),
                ``"FBII"`` (Faithful Banzhaf Interaction Index, becomes ``BV`` for order 1),
                ``"STII"`` (Shapley Taylor Interaction Index), ``"SII"`` (Shapley Interaction
                Index).

            max_order: The maximum order of interactions to be computed. Set to ``1`` for no
                interactions (i.e, for Shapley values ``"SV"`` or Banzhaf values ``"BV"``).

            random_state: The random state to initialize Imputer and Approximator with. Defaults to
                ``None``.

            verbose: Whether to show a progress bar during the computation. Defaults to ``False``.

            feature_groups: Optional disjoint groups of zero-based feature-column indices. Each
                group acts as a single player: all its columns are either observed or missing
                together. Any unlisted columns become singleton groups, appended in ascending
                column order. Returned interaction indices refer to ``feature_groups`` on the
                explainer (the completed partition), not the original column indices. The model,
                data and explanation points still use the original feature columns. For one-hot
                features, use the default joint marginal imputer with valid one-hot background
                rows; grouping alone cannot make independent or mean imputation preserve validity.
                ``None`` retains the standard one-player-per-feature behavior.

            **kwargs: Additional keyword-only arguments passed to the imputers implemented in
                :mod:`~shapiq.games.imputer`. For the default ``"marginal"`` imputer,
                ``sample_size`` sets the maximum number of background rows used for imputation
                and for the baseline value (defaults to ``100``, ``None`` uses all rows). If
                ``sample_size`` is not passed and ``data`` has more rows, a warning is raised.
        """
        from shapiq.imputer import (
            BaselineImputer,
            GenerativeConditionalImputer,
            MarginalImputer,
            TabPFNImputer,
        )

        super().__init__(model, data, class_index, index=index, max_order=max_order)

        # The imputer continues to operate in the original feature space. The approximator
        # samples coalitions in group space, reducing the number of players and preventing
        # a coalition from exposing only part of a group.
        self._n_features: int = self._data.shape[1]
        self._feature_groups = _complete_feature_groups(feature_groups, self._n_features)
        n_players = len(self._feature_groups)
        self._feature_to_group: np.ndarray | None = None
        if feature_groups is not None:
            if self._max_order > n_players:
                msg = f"max_order cannot exceed the number of feature groups ({n_players})."
                raise ValueError(msg)
            if isinstance(approximator, Approximator) and approximator.n != n_players:
                msg = f"The approximator must have {n_players} players (one per feature group)."
                raise ValueError(msg)
            self._feature_to_group = np.empty(self._n_features, dtype=int)
            for group_index, group in enumerate(self._feature_groups):
                self._feature_to_group[list(group)] = group_index

        # get class for self
        class_name = self.__class__.__name__
        if self._model_type == "tabpfn" and class_name == "TabularExplainer":
            warn(
                "You are using a TabPFN model with the ``shapiq.TabularExplainer`` directly. This "
                "is not recommended as it uses missing value imputation and not contextualization. "
                "Consider using the ``shapiq.TabPFNExplainer`` instead. For more information see "
                "the documentation and the example notebooks.",
                stacklevel=2,
            )

        if imputer == "marginal":
            self._imputer = MarginalImputer(
                self.predict,
                self._data,
                random_state=random_state,
                **kwargs,
            )
            n_rows, sample_size = self._data.shape[0], self._imputer.sample_size
            if "sample_size" not in kwargs and sample_size < n_rows:
                warn(
                    f"The background data has {n_rows} rows, but the marginal imputer only uses a "
                    f"random subsample of {sample_size} rows (default ``sample_size={sample_size}``"
                    "), also to compute the baseline value. Pass ``sample_size=None`` to use all "
                    "rows, or set ``sample_size`` explicitly to silence this warning.",
                    stacklevel=2,
                )
        elif imputer == "conditional":
            self._imputer = GenerativeConditionalImputer(
                self.predict,
                self._data,
                random_state=random_state,
                **kwargs,
            )
        elif imputer == "baseline":
            self._imputer = BaselineImputer(
                self.predict,
                self._data,
                random_state=random_state,
                **kwargs,
            )
        elif isinstance(
            imputer,
            MarginalImputer | GenerativeConditionalImputer | BaselineImputer | TabPFNImputer,
        ):
            self._imputer = imputer
        else:
            msg = (
                f"Invalid imputer {imputer}. "
                f'Must be one of ["marginal", "baseline", "conditional"], or a valid Imputer '
                f"object."
            )
            raise ValueError(msg)
        if feature_groups is not None and self.imputer.n_players != self._n_features:
            msg = "Feature grouping requires an imputer with one player per input column."
            raise ValueError(msg)
        self.imputer.verbose = verbose  # set the verbose flag for the imputer

        self._approximator = setup_approximator(
            approximator,
            # the constructor only accepts TabularExplainerIndices (no Moebius or Fourier)
            cast("TabularExplainerIndices", self.index),
            self._max_order,
            n_players,
            random_state,
        )

    def explain_function(  # type: ignore[override]
        self,
        x: np.ndarray,
        budget: int,
        *,
        random_state: int | None = None,
    ) -> InteractionValues:
        """Explains the model's predictions.

        Args:
            x: The data point to explain as a 2-dimensional array with shape
                (1, n_features).

            budget: The budget to use for the approximation. It indicates how many coalitions are
                sampled, thus high values indicate more accurate approximations, but induce higher
                computational costs. Ignored for ``approximator="exact"``.

            random_state: The random state to re-initialize Imputer and Approximator with.
                Defaults to ``None``, which will not set a random state.

        Returns:
            An object of class :class:`~shapiq.interaction_values.InteractionValues` containing
            the computed interaction values.
        """
        self.set_random_state(random_state)

        # initialize the imputer with the explanation point
        self.imputer.fit(x)

        # explain
        game = self.imputer if self._feature_to_group is None else self._grouped_game
        interaction_values = self.approximator(budget=budget, game=game)
        interaction_values.baseline_value = self.baseline_value
        # Adjust the Baseline Value if the empty value is the baseline
        if is_empty_value_the_baseline(interaction_values.index):
            interaction_values[()] = interaction_values.baseline_value
        return interaction_values

    @property
    def feature_groups(self) -> tuple[tuple[int, ...], ...]:
        """The feature columns represented by each player in the explanation."""
        return self._feature_groups

    def _grouped_game(self, coalitions: np.ndarray) -> np.ndarray:
        """Evaluate group coalitions using the imputer in the original feature space.

        Args:
            coalitions: Group-membership masks, either one mask or a matrix of masks.

        Returns:
            Values of the corresponding feature coalitions.
        """
        if self._feature_to_group is None:
            return self.imputer(coalitions)
        return self.imputer(np.atleast_2d(coalitions)[:, self._feature_to_group])

    @property
    def baseline_value(self) -> float:
        """Returns the baseline value of the explainer."""
        return self.imputer.empty_prediction


def _complete_feature_groups(
    groups: Sequence[Sequence[int]] | None, n_features: int
) -> tuple[tuple[int, ...], ...]:
    """Validate disjoint groups and append singleton groups for unlisted columns.

    Args:
        groups: Explicit groups of feature-column indices, or ``None``.
        n_features: Number of input columns.

    Returns:
        The immutable completed partition in player order.

    Raises:
        ValueError: If indices are not integers, out of range, repeated, or groups are empty.
    """
    partition: list[tuple[int, ...]] = []
    seen: set[int] = set()
    if groups is not None:
        for group in groups:
            try:
                group_columns = tuple(group)
            except TypeError as error:
                msg = "Each feature group must be a sequence of column indices."
                raise ValueError(msg) from error
            if not group_columns:
                msg = "Feature groups must not be empty."
                raise ValueError(msg)
            columns = []
            for feature in group_columns:
                if isinstance(feature, (bool, np.bool_)) or not isinstance(
                    feature, (int, np.integer)
                ):
                    msg = "Feature groups must contain integer column indices."
                    raise ValueError(msg)
                column = int(feature)
                if not 0 <= column < n_features:
                    msg = f"Feature column {column} is out of range for {n_features} columns."
                    raise ValueError(msg)
                if column in seen:
                    msg = f"Feature column {column} appears more than once in feature_groups."
                    raise ValueError(msg)
                seen.add(column)
                columns.append(column)
            partition.append(tuple(columns))
    partition.extend((column,) for column in range(n_features) if column not in seen)
    return tuple(partition)

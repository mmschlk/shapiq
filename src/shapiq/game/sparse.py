"""Sparse coefficient-list representations for finite games across discrete bases."""

import dataclasses
import math
from abc import abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast, override

import jax
import jax.numpy as jnp
from flextype import (
    CastUnavailable,
    cast as flex_cast,
    caster,
    castmethod,
)
from jax.core import Tracer
from jaxtyping import Bool, Float, Shaped
from ndlike import jax_functions as jf
from ndlike.protected_axis.jax import JaxAtMethod, JaxAxisProtected

from shapiq.basis import (
    COALITION,
    FOURIER,
    MOEBIUS,
    CoalitionBasis,
    FinitePlayerBasis,
    FourierBasis,
    MoebiusBasis,
    coefficients_for,
    order_coefficients_for,
)
from shapiq.basis.registry import (
    dense_transform_required_functions,
    has_dense_transform,
    lookup_sparse_transform,
    registered_sparse_singleton_targets,
    resolve_dense_transform,
)
from shapiq.players import FinitePlayers
from shapiq.typing import typechecked
from shapiq.value._dtype import cast_value, require_value_spec, resolve_weight_dtype
from shapiq.value.value import JaxValue

from ._transforms import (
    _additive_to_coalition_values,
    _check_dense_n_players,
    _exact_match_lookup,
    _moebius_contributions,
    _require_dense_values,
    _scatter_basis_coefficients,
    subset_patterns,
)
from .dense import (
    DenseCoalitionGame,
    DenseFourierGame,
    DenseGame,
    DenseMoebiusGame,
    _on_dense_game_registered,
)
from .finite import FinitePlayerGame, KnownAdditivity, _FiniteGame

if TYPE_CHECKING:
    from jax.sharding import Sharding
    from jax.typing import DTypeLike
    from numpy.typing import DTypeLike as NpDTypeLike

_SPARSE_DENSE_LAYOUT_COST = 2.0
_SPARSE_BASIS_DENSE_TRANSFORM_COST = 5.0


def _validate_sparse_additivity(
    additivity: object,
    interactions: Bool[jax.Array, "#*batch n_interactions n_players"],
    n_players: int,
) -> int:
    """Validate and normalize a declared static additivity bound for a sparse game.

    Raises:
        TypeError: ``additivity`` is a boolean or not an integer.
        ValueError: The bound is negative or an interaction exceeds it.
    """
    if additivity is None:
        if n_players == 0 or interactions.shape[-2] == 0:
            return 0
        sizes = jnp.sum(interactions, axis=-1)
        if isinstance(sizes, Tracer):
            return n_players
        return int(jnp.max(sizes)) if sizes.size else 0
    if isinstance(additivity, bool):
        msg = "Additivity must be an integer, not bool."
        raise TypeError(msg)
    if not isinstance(additivity, int):
        msg = f"Additivity must be an integer, got {type(additivity).__name__}."
        raise TypeError(msg)
    bound = int(additivity)
    if bound < 0:
        msg = "Additivity must be nonnegative."
        raise ValueError(msg)
    sizes = jnp.sum(interactions, axis=-1)
    # Inside jit the interactions are traced and cannot be checked.
    if not isinstance(sizes, Tracer) and sizes.size and int(jnp.max(sizes)) > bound:
        msg = "An interaction is larger than the declared additivity."
        raise ValueError(msg)
    return 0 if n_players == 0 else bound


@typechecked
@dataclass(frozen=True, slots=True, weakref_slot=True)
class SparseGame[
    P,
    V: JaxValue = JaxValue,
    OwnerT: "SparseGame[Any, Any, Any]" = "SparseGame[P, V, Any]",
](
    FinitePlayerGame[P, V],
    JaxAxisProtected[OwnerT, Any, _FiniteGame[P]],
):
    """Abstract base for finite games stored as coefficients on listed interaction sets.

    ``values[..., t]`` is the coefficient of ``interactions[..., t, :]`` in
    ``self.storage_basis``. Unlisted sets have coefficient zero; duplicate entries in
    ``interactions`` contribute additively. ``interactions`` may be shared across the
    batch or batched along axes that broadcast into the game batch without enlarging it.
    """

    values: Float[V, "*batch n_interactions"]
    # A required slot replaces the inherited abstract players property.
    players: Shaped[FinitePlayers[P], "#*batch"] = field()
    interactions: Bool[jax.Array, "#*batch n_interactions {players.n_players}"] = field()
    protected_axes: ClassVar[dict[str, int]] = {"values": 1, "players": 0, "interactions": 2}
    broadcasted_batch: ClassVar[set[str]] = {"players", "interactions"}

    @property
    @abstractmethod
    def storage_basis(self) -> FinitePlayerBasis:
        """Return the basis in which ``values`` are stored."""

    @property
    @override
    def default_coefficient_basis(self) -> FinitePlayerBasis:
        """Return the basis used by ``coefficients(...)`` when ``basis=None``."""
        return self.storage_basis

    @override
    def _direct_bases(self) -> tuple[FinitePlayerBasis, ...]:
        """Advertise ``storage_basis`` plus singleton targets with direct ``O(nnz)`` sparse transforms."""
        targets = registered_sparse_singleton_targets(type(self.storage_basis))
        result: list[FinitePlayerBasis] = [self.storage_basis]
        for target in targets:
            if not any(existing.matches(target) for existing in result):
                result.append(target)
        return tuple(result)

    @override
    def _known_additivity(self) -> int | None:
        """Return the stored additivity bound when ``storage_basis`` preserves additivity."""
        if self.n_players == 0:
            return 0
        if not self.storage_basis.preserves_additivity:
            return None
        return getattr(self, "_additivity", None)

    @classmethod
    @override
    def _combine_sequence_metadata(
        cls,
        items: Sequence["SparseGame[Any, Any, Any]"],
        *,
        func: Callable[..., Any] | None,
    ) -> dict[str, Any]:
        """Combine declared additivity bounds conservatively across stacked/concatenated sparse games."""
        del func
        if not any(f.name == "_additivity" for f in dataclasses.fields(cls)):
            return {}
        bounds = [getattr(item, "_additivity", None) for item in items]
        if any(bound is None for bound in bounds):
            return {"_additivity": None}
        return {"_additivity": max(cast("list[int]", bounds))}

    @classmethod
    def from_game(cls, game: FinitePlayerGame[Any, Any]) -> Self:
        """Convert ``game`` to this sparse game class via ``flextype.cast``."""
        return flex_cast(game, cls)

    @override
    def _value_spec(self) -> jax.ShapeDtypeStruct:
        """Return the evaluated value dtype reconciled with ``storage_basis`` evaluation."""
        val_spec = require_value_spec(self.values).update(weak_type=False)
        params = self.storage_basis.weight_parameters
        if params or (
            self.storage_basis.requires_inexact
            and not isinstance(self.storage_basis, FourierBasis)
            and not jnp.issubdtype(val_spec.dtype, jnp.inexact)
        ):
            return val_spec.update(dtype=resolve_weight_dtype(val_spec, *params))
        return val_spec

    @property
    @override
    def dtype(self) -> jnp.dtype:
        """Return the game's evaluated value dtype."""
        return self._value_spec().dtype

    @override
    def astype(
        self,
        dtype: "DTypeLike | NpDTypeLike | None",
        copy: bool = False,
        device: "jax.Device | Sharding | None" = None,
    ) -> Any:
        """Cast the stored coefficients."""
        game = self if device is None else self.to_device(device)
        target = None if dtype is None else jax.dtypes.canonicalize_dtype(jnp.dtype(dtype))
        values = cast_value(game.values, target, copy=copy, device=None)
        return game if values is game.values else replace(game, values=values)

    @override
    def _prepare_assignment_value(self, value: object, *, method: JaxAtMethod) -> object:
        """Require compatible sparse type (and bounded additivity when known) on assignment."""
        del method
        if isinstance(value, SparseGame):
            if not isinstance(value, type(self)):
                msg = f"Cannot assign {type(value).__name__} into {type(self).__name__}."
                raise TypeError(msg)
            if (
                isinstance(self, KnownAdditivity)
                and isinstance(value, KnownAdditivity)
                and value.additivity() > self.additivity()
            ):
                msg = (
                    f"Cannot assign {type(value).__name__} with additivity "
                    f"{value.additivity()} into {type(self).__name__} with additivity "
                    f"{self.additivity()}."
                )
                raise ValueError(msg)
        return value

    @override
    def _zeros_like_value(self, shape: tuple[int, ...]) -> Shaped[V, "..."]:
        """Return zeros of the game's evaluated value type and dtype without evaluating coalitions."""
        target_dtype = self.dtype
        if isinstance(self.values, jax.Array):
            return cast("Shaped[V, '...']", jnp.zeros(shape, dtype=target_dtype))
        zero = jf.jax_zeros_like(self.values, shape=shape, dtype=target_dtype)
        return cast("Shaped[V, '...']", zero)

    @coefficients_for(FinitePlayerBasis)
    def _sparse_coefficients(
        self,
        interaction: Bool[jax.Array, "#*batch {self.n_players}"],
        basis: FinitePlayerBasis,
    ) -> Any:  # noqa: ANN401 - returns Shaped[JaxValue, "..."] or NotImplemented
        """Evaluate matching-basis lookups and registered ``O(nnz)`` sparse transforms."""
        if self.storage_basis.matches(basis):
            out = _exact_match_lookup(
                self.values,
                self.interactions,
                interaction,
                dtype=basis.resolved_dtype(self.values),
            )
            target_batch = jnp.broadcast_shapes(self.shape, interaction.shape[:-1], basis.shape)
            if out.shape != target_batch:
                out = jf.jax_broadcast_to(out, target_batch)
            return out
        fn = lookup_sparse_transform(type(self.storage_basis), type(basis))
        if fn is not None:
            return fn(self, interaction, src_basis=self.storage_basis, dst_basis=basis)
        return NotImplemented


@typechecked
@dataclass(init=False, frozen=True, slots=True, weakref_slot=True)
class SparseBasisGame[P, V: JaxValue = JaxValue, B: FinitePlayerBasis = FinitePlayerBasis](
    SparseGame[P, V, "SparseBasisGame[P, V, B]"],
):
    """A concrete sparse finite game storing coefficients in an arbitrary ``FinitePlayerBasis``.

    Supports both parameter-free bases (such as ``BERNOULLI``) and parameterized bases
    with scalar or batched JAX parameters (such as ``WeightedBanzhafBasis(p)`` and
    ``BetaBasis(alpha, beta)``). ``storage_basis`` participates in batch broadcasting,
    slicing, and JAX PyTree tracing.
    """

    storage_basis: B = field()
    _additivity: int | None = field(default=None)
    protected_axes: ClassVar[dict[str, int]] = {
        "values": 1,
        "players": 0,
        "interactions": 2,
        "storage_basis": 0,
    }
    broadcasted_batch: ClassVar[set[str]] = {"players", "interactions", "storage_basis"}

    @typechecked
    def __init__(
        self,
        values: Float[V, "*batch n_interactions"],
        players: Shaped[FinitePlayers[P], "#*batch"],
        interactions: Bool[jax.Array, "#*batch n_interactions {players.n_players}"],
        *,
        basis: B | None = None,
        storage_basis: B | None = None,
        additivity: int | None = None,
        _additivity: int | None = None,
    ) -> None:
        """Initialize a sparse game in ``basis`` with an optional static additivity bound."""
        if (basis is None) == (storage_basis is None):
            msg = "Specify either basis or storage_basis, not both."
            raise TypeError(msg)
        resolved_basis = basis if basis is not None else storage_basis
        if not isinstance(resolved_basis, FinitePlayerBasis):
            msg = (
                f"basis must be a FinitePlayerBasis instance, got {type(resolved_basis).__name__}."
            )
            raise TypeError(msg)
        raw_bound = _additivity if _additivity is not None else additivity
        bound: int | None
        if resolved_basis.preserves_additivity:
            bound = _validate_sparse_additivity(raw_bound, interactions, players.n_players)
        elif raw_bound is not None:
            msg = f"{type(resolved_basis).__name__} does not preserve additivity."
            raise ValueError(msg)
        else:
            bound = None
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "players", players)
        object.__setattr__(self, "interactions", interactions)
        object.__setattr__(self, "storage_basis", resolved_basis)
        object.__setattr__(self, "_additivity", bound)
        self.validate()

    @override
    def astype(
        self,
        dtype: "DTypeLike | NpDTypeLike | None",
        copy: bool = False,
        device: "jax.Device | Sharding | None" = None,
    ) -> Any:
        """Cast stored coefficients and reconcile basis parameter precision."""
        if dtype is None:
            game = self if device is None else self.to_device(device)
            return game.copy() if copy else game
        target = jax.dtypes.canonicalize_dtype(jnp.dtype(dtype))
        needs_inexact = self.storage_basis.requires_inexact or bool(
            self.storage_basis.weight_parameters
        )
        if needs_inexact and not jnp.issubdtype(target, jnp.inexact):
            from .cast import CastGame  # noqa: PLC0415

            return CastGame(self.copy() if copy else self, target, device=device)

        game = self if device is None else self.to_device(device)
        values = cast_value(game.values, target, copy=copy, device=None)
        basis = game.storage_basis
        if basis.weight_parameters:
            promoted = resolve_weight_dtype(
                jax.ShapeDtypeStruct((), target), *basis.weight_parameters
            )
            if promoted != target:
                param_dtype = (
                    jnp.finfo(target).dtype
                    if jnp.issubdtype(target, jnp.complexfloating)
                    else target
                )
                basis = basis.astype(param_dtype)
        if values is game.values and basis is game.storage_basis:
            return game
        return replace(game, values=values, storage_basis=basis)


def _register_sparse_basis_to_dense(dense_cls: type[DenseGame[Any, Any, Any]]) -> None:
    """Register an ``O(n * 2**n)`` scatter+transform cast from ``SparseBasisGame`` to ``dense_cls``."""

    def _convert(game: SparseBasisGame[Any, Any, Any]) -> DenseGame[Any, Any, Any]:
        if not has_dense_transform(game.storage_basis, dense_cls.storage_basis):
            msg = (
                f"No dense transform from {type(game.storage_basis).__name__} "
                f"to {type(dense_cls.storage_basis).__name__}."
            )
            raise CastUnavailable(msg)
        reqs = set(dense_transform_required_functions(game.storage_basis, dense_cls.storage_basis))
        needs_scatter = game.n_players > 0 and game.values.shape[-1] > 0 and 0 not in game.shape
        if game.n_players == 0:
            reqs.add(jf.jax_sum)
        values = _require_dense_values(
            game.values,
            dense_cls.__name__,
            require_scatter_add=needs_scatter,
            required_functions=reqs,
        )
        target_dtype = game.storage_basis.resolved_dtype(values)
        if target_dtype is not None and values.dtype != target_dtype:
            values = cast_value(values, target_dtype, copy=False, device=None)
        table = _scatter_basis_coefficients(values, game.interactions, game.n_players)
        transformed = resolve_dense_transform(
            table, game.n_players, game.storage_basis, dense_cls.storage_basis
        )
        return dense_cls(transformed, game.players)

    caster(SparseBasisGame, dense_cls, _convert, cost=_SPARSE_BASIS_DENSE_TRANSFORM_COST)


_on_dense_game_registered(_register_sparse_basis_to_dense)


@typechecked
@dataclass(frozen=True, slots=True, weakref_slot=True)
class SparseCoalitionGame[P, V: JaxValue = JaxValue](
    SparseGame[P, V, "SparseCoalitionGame[P, V]"],
):
    """A batch of finite games stored as Coalition-basis values on listed subsets.

    ``values[..., t]`` is the value assigned to ``interactions[..., t, :]``; unlisted
    coalitions evaluate to zero and duplicates sum. Does not implement ``KnownAdditivity``
    because a sparse point-mass coalition function is in general ``n``-additive.
    """

    storage_basis: ClassVar[CoalitionBasis] = COALITION

    @property
    @override
    def default_coefficient_basis(self) -> FinitePlayerBasis:
        """Default ``coefficients(...)`` to ``MOEBIUS`` while ``eval(...)`` reads Coalition values."""
        return MOEBIUS

    @override
    def empty_value(self) -> Shaped[V, "..."]:
        """Read the empty-coalition value directly from storage."""
        is_empty = ~jnp.any(self.interactions, axis=-1)
        is_empty_b = jnp.broadcast_to(is_empty, self.values.shape)
        zero = jf.jax_zeros_like(self.values, shape=())
        return cast(
            "Shaped[V, '...']",
            jf.jax_sum(jf.jax_where(is_empty_b, self.values, zero), axis=-1),
        )

    @castmethod(DenseCoalitionGame, cost=_SPARSE_DENSE_LAYOUT_COST)
    def _as_dense_coalition(self) -> DenseCoalitionGame[P, V]:
        """Scatter stored coalition values into a ``DenseCoalitionGame``."""
        needs_scatter = self.n_players > 0 and self.values.shape[-1] > 0 and 0 not in self.shape
        values = _require_dense_values(
            self.values,
            "DenseCoalitionGame",
            require_scatter_add=needs_scatter,
            required_functions=(jf.jax_sum,) if self.n_players == 0 else (),
        )
        table = _scatter_basis_coefficients(values, self.interactions, self.n_players)
        return cast("DenseCoalitionGame[P, V]", DenseCoalitionGame(table, self.players))


@typechecked
@dataclass(init=False, frozen=True, slots=True, weakref_slot=True)
class SparseMoebiusGame[P, V: JaxValue = JaxValue](
    SparseGame[P, V, "SparseMoebiusGame[P, V]"],
    KnownAdditivity[P, V],
):
    """A batch of finite games stored as Möbius coefficients on explicitly listed sets.

    ``values[..., t]`` is the Möbius coefficient ``m(T_t)`` of ``interactions[..., t, :]``,
    and ``v(S) = sum_{T <= S} m(T)``. Sets not in ``interactions`` have coefficient zero.
    Implements ``KnownAdditivity`` via ``_additivity``.
    """

    storage_basis: ClassVar[MoebiusBasis] = MOEBIUS
    _additivity: int = field()

    @typechecked
    def __init__(
        self,
        values: Float[V, "*batch n_interactions"],
        players: Shaped[FinitePlayers[P], "#*batch"],
        interactions: Bool[jax.Array, "#*batch n_interactions {players.n_players}"],
        additivity: int | None = None,
        *,
        _additivity: int | None = None,
    ) -> None:
        """Initialize a sparse Möbius game with an optional static additivity bound."""
        raw_bound = _additivity if _additivity is not None else additivity
        bound = _validate_sparse_additivity(raw_bound, interactions, players.n_players)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "players", players)
        object.__setattr__(self, "interactions", interactions)
        object.__setattr__(self, "_additivity", bound)

    @override
    def _known_additivity(self) -> int:
        """Return the statically known Möbius additivity bound."""
        return self._additivity

    @override
    def empty_value(self) -> Shaped[V, "..."]:
        """Read the empty-coalition Möbius coefficient directly from storage."""
        is_empty = ~jnp.any(self.interactions, axis=-1)
        is_empty_b = jnp.broadcast_to(is_empty, self.values.shape)
        zero = jf.jax_zeros_like(self.values, shape=())
        return cast(
            "Shaped[V, '...']",
            jf.jax_sum(jf.jax_where(is_empty_b, self.values, zero), axis=-1),
        )

    @override
    def contributions(self) -> Shaped[V, "..."]:
        """Read singleton Möbius coefficients in canonical player order directly from storage."""
        if self.n_players == 0 or self._additivity == 0:
            return self._zeros_like_value((*self.shape, self.n_players))
        return cast(
            "Shaped[V, '...']",
            _moebius_contributions(self.values, self.interactions, self.n_players),
        )

    @order_coefficients_for(MoebiusBasis)
    def _moebius_by_order(self, order: int) -> Any:  # noqa: ANN401 - returns Value or NotImplemented
        """Use direct storage paths for Möbius order-0 and order-1 queries."""
        if order == 0:
            return cast("Shaped[V, '...']", jf.jax_expand_dims(self.empty_value(), -1))
        if order == 1:
            return self.contributions()
        return NotImplemented

    @castmethod(DenseMoebiusGame, cost=_SPARSE_DENSE_LAYOUT_COST)
    def _as_dense_moebius(self) -> DenseMoebiusGame[P, V]:
        """Scatter stored Möbius coefficients into a ``DenseMoebiusGame``."""
        needs_scatter = self.n_players > 0 and self.values.shape[-1] > 0 and 0 not in self.shape
        values = _require_dense_values(
            self.values,
            "DenseMoebiusGame",
            require_scatter_add=needs_scatter,
            required_functions=(jf.jax_sum,) if self.n_players == 0 else (),
        )
        table = _scatter_basis_coefficients(values, self.interactions, self.n_players)
        return cast("DenseMoebiusGame[P, V]", DenseMoebiusGame(table, self.players))

    @castmethod(DenseCoalitionGame, cost=_SPARSE_DENSE_LAYOUT_COST)
    def _as_dense_coalition_additive(self) -> DenseCoalitionGame[P, V]:
        """Materialize a 0- or 1-additive ``SparseMoebiusGame`` in ``O(2**n_players)``."""
        if self._additivity > 1:
            msg = "O(2**n) additive shortcut requires additivity <= 1."
            raise CastUnavailable(msg)
        n_players = self.n_players
        n_interactions = self.values.shape[-1]
        active = n_interactions > 0 and 0 not in self.shape
        reqs: list[Callable[..., Any]] = []
        if active:
            reqs.append(jf.jax_where)
            if n_players > 0 and self._additivity > 0:
                reqs.append(jf.jax_add)
        values = _require_dense_values(
            self.values,
            "DenseCoalitionGame",
            require_scatter_add=active,
            required_functions=reqs,
        )
        index_dtype = _check_dense_n_players(n_players)
        n_coalitions = 1 << n_players
        target_dtype = values.dtype
        if not active:
            return cast(
                "DenseCoalitionGame[P, V]",
                DenseCoalitionGame(
                    jf.jax_zeros_like(
                        values, shape=(*self.shape, n_coalitions), dtype=target_dtype
                    ),
                    self.players,
                ),
            )
        zero = jf.jax_zeros_like(values, shape=(), dtype=target_dtype)
        if n_players == 0 or self._additivity == 0:
            indices = jnp.zeros(self.interactions.shape[:-1], dtype=index_dtype)
            valid = (
                jnp.sum(self.interactions, axis=-1) == 0
                if n_players > 0
                else jnp.ones(self.interactions.shape[:-1], dtype=bool)
            )
            scatter_values = jf.jax_where(jnp.broadcast_to(valid, values.shape), values, zero)
            n_slots = 1
        else:
            sizes = jnp.sum(self.interactions, axis=-1)
            is_empty = sizes == 0
            valid = sizes <= 1
            player_idx = jnp.argmax(self.interactions, axis=-1).astype(index_dtype)
            indices = jnp.where(is_empty, jnp.asarray(0, dtype=index_dtype), player_idx + 1)
            scatter_values = jf.jax_where(jnp.broadcast_to(valid, values.shape), values, zero)
            n_slots = n_players + 1
        if math.prod(self.interactions.shape[:-2]) == 1:
            slots = jf.jax_zeros_like(values, shape=(*self.shape, n_slots), dtype=target_dtype)
            slots = slots.at[..., indices.reshape(n_interactions)].add(scatter_values)
        else:
            batch_size = math.prod(self.shape)
            batch_idx = jnp.arange(batch_size)[:, None]
            indices_flat = jnp.broadcast_to(indices, (*self.shape, n_interactions)).reshape(
                batch_size, n_interactions
            )
            values_flat = jf.jax_reshape(scatter_values, (batch_size, n_interactions))
            slots_flat = jf.jax_zeros_like(values, shape=(batch_size, n_slots), dtype=target_dtype)
            slots = jf.jax_reshape(
                slots_flat.at[batch_idx, indices_flat].add(values_flat),
                (*self.shape, n_slots),
            )
        empty = slots[..., 0]
        if n_players == 0 or self._additivity == 0:
            return cast(
                "DenseCoalitionGame[P, V]",
                DenseCoalitionGame(
                    jf.jax_broadcast_to(
                        jf.jax_expand_dims(empty, axis=-1), (*self.shape, n_coalitions)
                    ),
                    self.players,
                ),
            )
        table = _additive_to_coalition_values(empty, slots[..., 1:], n_players)
        return cast("DenseCoalitionGame[P, V]", DenseCoalitionGame(table, self.players))


@typechecked
@dataclass(init=False, frozen=True, slots=True, weakref_slot=True)
class SparseFourierGame[P, V: JaxValue = JaxValue](
    SparseGame[P, V, "SparseFourierGame[P, V]"],
    KnownAdditivity[P, V],
):
    """A batch of finite games stored as Fourier coefficients on explicitly listed sets.

    ``values[..., t]`` is the Fourier coefficient ``f(T_t)`` of ``interactions[..., t, :]``,
    and ``v(S) = sum_T f(T) * (-1)**|T & S|``. Unlisted sets have coefficient zero.
    Fourier and Möbius degrees coincide, so ``_additivity`` bounds both.
    """

    storage_basis: ClassVar[FourierBasis] = FOURIER
    _additivity: int = field()

    @typechecked
    def __init__(
        self,
        values: Float[V, "*batch n_interactions"],
        players: Shaped[FinitePlayers[P], "#*batch"],
        interactions: Bool[jax.Array, "#*batch n_interactions {players.n_players}"],
        additivity: int | None = None,
        *,
        _additivity: int | None = None,
    ) -> None:
        """Initialize a sparse Fourier game with an optional static additivity bound."""
        raw_bound = _additivity if _additivity is not None else additivity
        bound = _validate_sparse_additivity(raw_bound, interactions, players.n_players)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "players", players)
        object.__setattr__(self, "interactions", interactions)
        object.__setattr__(self, "_additivity", bound)

    @override
    def _known_additivity(self) -> int:
        """Return the statically known Möbius additivity bound."""
        return self._additivity

    @override
    def empty_value(self) -> Shaped[V, "..."]:
        """Sum stored Fourier coefficients directly."""
        return cast("Shaped[V, '...']", jf.jax_sum(self.values, axis=-1))

    @castmethod(DenseFourierGame, cost=_SPARSE_DENSE_LAYOUT_COST)
    def _as_dense_fourier(self) -> DenseFourierGame[P, V]:
        """Scatter stored Fourier coefficients into a ``DenseFourierGame``."""
        needs_scatter = self.n_players > 0 and self.values.shape[-1] > 0 and 0 not in self.shape
        values = _require_dense_values(
            self.values,
            "DenseFourierGame",
            require_scatter_add=needs_scatter,
            required_functions=(jf.jax_sum,) if self.n_players == 0 else (),
        )
        table = _scatter_basis_coefficients(values, self.interactions, self.n_players)
        return cast("DenseFourierGame[P, V]", DenseFourierGame(table, self.players))

    @castmethod(DenseCoalitionGame, cost=_SPARSE_DENSE_LAYOUT_COST)
    def _as_dense_coalition_constant(self) -> DenseCoalitionGame[P, V]:
        """Materialize a 0-additive ``SparseFourierGame`` by broadcasting its empty sum."""
        if self._additivity > 0:
            msg = "Constant shortcut requires additivity == 0."
            raise CastUnavailable(msg)
        active = self.values.shape[-1] > 0 and 0 not in self.shape
        values = _require_dense_values(
            self.values,
            "DenseCoalitionGame",
            required_functions=(jf.jax_sum,) if active else (),
        )
        n_players = self.n_players
        _check_dense_n_players(n_players)
        n_coalitions = 1 << n_players
        target_dtype = values.dtype
        if not active:
            return cast(
                "DenseCoalitionGame[P, V]",
                DenseCoalitionGame(
                    jf.jax_zeros_like(
                        values, shape=(*self.shape, n_coalitions), dtype=target_dtype
                    ),
                    self.players,
                ),
            )
        empty = jf.jax_sum(values, axis=-1, dtype=target_dtype)
        return cast(
            "DenseCoalitionGame[P, V]",
            DenseCoalitionGame(
                jf.jax_broadcast_to(
                    jf.jax_expand_dims(empty, axis=-1), (*self.shape, n_coalitions)
                ),
                self.players,
            ),
        )


# --- Dense -> Sparse layout casts ---


@caster(cost=_SPARSE_DENSE_LAYOUT_COST)
def _dense_coalition_to_sparse[P, V: JaxValue](
    game: DenseCoalitionGame[P, V],
) -> SparseCoalitionGame[P, V]:
    """Convert ``DenseCoalitionGame`` to ``SparseCoalitionGame`` over all subsets."""
    return SparseCoalitionGame(
        values=game.values,
        players=game.players,
        interactions=subset_patterns(game.n_players),
    )


@caster(cost=_SPARSE_DENSE_LAYOUT_COST)
def _dense_moebius_to_sparse[P, V: JaxValue](
    game: DenseMoebiusGame[P, V],
) -> SparseMoebiusGame[P, V]:
    """Convert ``DenseMoebiusGame`` to ``SparseMoebiusGame`` over all subsets."""
    return SparseMoebiusGame(
        values=game.values,
        players=game.players,
        interactions=subset_patterns(game.n_players),
        additivity=game.n_players,
    )


@caster(cost=_SPARSE_DENSE_LAYOUT_COST)
def _dense_fourier_to_sparse[P, V: JaxValue](
    game: DenseFourierGame[P, V],
) -> SparseFourierGame[P, V]:
    """Convert ``DenseFourierGame`` to ``SparseFourierGame`` over all subsets."""
    return SparseFourierGame(
        values=game.values,
        players=game.players,
        interactions=subset_patterns(game.n_players),
        additivity=game.n_players,
    )

"""Dense 2**n-entry representations for finite games across discrete bases."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast, override

import jax
import jax.numpy as jnp
import numpy as np
from beartype.door import is_bearable
from flextype import (
    CastUnavailable,
    cast as flex_cast,
    caster,
)
from jax.core import Tracer
from jaxtyping import Bool, Float, Shaped, TypeCheckError, UInt8
from ndlike import jax_functions as jf
from ndlike.protected_axis.jax import JaxAtMethod, JaxAxisProtected

from shapiq.basis import (
    COALITION,
    FOURIER,
    MOEBIUS,
    CoalitionBasis,
    FinitePlayerBasis,
    MoebiusBasis,
    order_coefficients_for,
    register_coefficients,
)
from shapiq.basis.registry import (
    dense_transform_required_functions,
    has_dense_transform,
    resolve_dense_transform,
)
from shapiq.coalition.coalition import pack_bool_coalition, subset_patterns
from shapiq.players import FinitePlayers
from shapiq.typing import typechecked
from shapiq.value._dtype import cast_value, require_value_spec, resolve_weight_dtype
from shapiq.value.value import JaxValue

from ._transforms import _require_dense_values, _supports_dense_functions
from .finite import FinitePlayerGame, _FiniteGame

if TYPE_CHECKING:
    from jax.sharding import Sharding
    from jax.typing import DTypeLike
    from numpy.typing import DTypeLike as NpDTypeLike

_DENSE_TRANSFORM_COST = 3.0
_DENSE_FALLBACK_COST = 1000.0

_DENSE_GAME_CLASSES: list[type["DenseGame[Any, Any, Any]"]] = []
_DENSE_REGISTRATION_HOOKS: list[Callable[[type["DenseGame[Any, Any, Any]"]], None]] = []


def _on_dense_game_registered(hook: Callable[[type["DenseGame[Any, Any, Any]"]], None]) -> None:
    """Register a callback invoked for every current and future ``@register_dense_game`` class."""
    _DENSE_REGISTRATION_HOOKS.append(hook)
    for dense_cls in _DENSE_GAME_CLASSES:
        hook(dense_cls)


@typechecked
@dataclass(slots=True, frozen=True, weakref_slot=True)
class DenseGame[
    P,
    V: JaxValue = JaxValue,
    OwnerT: "DenseGame[Any, Any, Any]" = "DenseGame[P, V, Any]",
](
    FinitePlayerGame[P, V],
    JaxAxisProtected[OwnerT, Any, _FiniteGame[P]],
):
    """Abstract base for finite games stored as dense ``(*batch, 2**n_players)`` tables.

    Entry ``i`` holds the coefficient in ``storage_basis`` for the subset whose
    membership bits form the little-endian binary representation of ``i``. Bit ``j``
    refers to local position ``j`` in the sorted player set, not its latent ID.

    Concrete subclasses parameterize ``DenseGame[P, V, OwnerT]`` (for example,
    ``class MyDenseGame[P, V: JaxValue = JaxValue](DenseGame[P, V, "MyDenseGame[P, V]"])``),
    declare ``storage_basis: ClassVar[FinitePlayerBasis]``, and decorate the final
    dataclass with ``@register_dense_game``.
    """

    storage_basis: ClassVar[FinitePlayerBasis]
    values: Float[V, "*batch 2**{players.n_players}"]
    # A required slot replaces the inherited abstract players property.
    players: Shaped[FinitePlayers[P], "#*batch"] = field()
    protected_axes: ClassVar[dict[str, int]] = {"values": 1, "players": 0}
    broadcasted_batch: ClassVar[set[str]] = {"players"}

    @property
    @override
    def default_coefficient_basis(self) -> FinitePlayerBasis:
        """Default to ``MOEBIUS`` for Coalition tables and ``storage_basis`` otherwise."""
        if isinstance(self.storage_basis, CoalitionBasis):
            return MOEBIUS
        return self.storage_basis

    @override
    def _direct_bases(self) -> tuple[FinitePlayerBasis, ...]:
        """Return this dense table's stored basis instance."""
        return (self.storage_basis,)

    @classmethod
    def from_game(cls, game: FinitePlayerGame[Any, Any]) -> Self:
        """Convert ``game`` to this dense game class via ``flextype.cast``."""
        return flex_cast(game, cls)

    @override
    def _prepare_assignment_value(self, value: object, *, method: JaxAtMethod) -> object:
        """Cast compatible finite-game replacements to ``type(self)`` before scattering."""
        if (
            method == "set"
            and isinstance(value, FinitePlayerGame)
            and not isinstance(value, type(self))
        ):
            return type(self).from_game(value)
        return value

    @override
    def _value_spec(self) -> jax.ShapeDtypeStruct:
        """Return lazy dtype metadata preserving ``weak_type``."""
        return require_value_spec(self.values)

    @property
    @override
    def dtype(self) -> jnp.dtype:
        """Return the stored table dtype."""
        return self._value_spec().dtype

    @override
    def _zeros_like_value(self, shape: tuple[int, ...]) -> Float[V, "..."]:
        """Return zeros of the stored value type and dtype without evaluating coalitions."""
        if isinstance(self.values, jax.Array):
            return cast("Float[V, '...']", jnp.zeros(shape, dtype=self.values.dtype))
        return cast(
            "Float[V, '...']", jf.jax_zeros_like(self.values, shape=shape, dtype=self.values.dtype)
        )

    @override
    def astype(
        self,
        dtype: "DTypeLike | NpDTypeLike | None",
        copy: bool = False,
        device: "jax.Device | Sharding | None" = None,
    ) -> Self:
        """Cast the stored table entries."""
        game = self if device is None else self.to_device(device)
        target = None if dtype is None else jax.dtypes.canonicalize_dtype(jnp.dtype(dtype))
        values = cast_value(game.values, target, copy=copy, device=None)
        return game if values is game.values else replace(game, values=values)

    @jax.jit
    @typechecked
    def _lookup_packed(
        self,
        coalition: UInt8[jax.Array, "#*batch ({self.n_players}+7)//8"],
    ) -> Float[V, "*batch"]:
        """Look up packed subsets in the dense table, ignoring unused padding bits.

        Raises:
            TypeCheckError: The game and coalition batch shapes are incompatible.
            ValueError: The player count exceeds the enabled index width.
        """
        if not is_bearable(self, Shaped[DenseGame[P, Any, Any], "#*batch"]):
            msg = "Incompatible game and coalition batch shapes."
            raise TypeCheckError(msg)
        n_players = self.players.n_players
        index_dtype = jnp.uint64 if jax.config.x64_enabled else jnp.uint32
        if n_players > jnp.iinfo(index_dtype).bits:
            msg = "Dense game indices exceed the enabled integer width."
            raise ValueError(msg)
        shifts = 8 * jnp.arange(coalition.shape[-1], dtype=index_dtype)
        index = jnp.sum(coalition.astype(index_dtype) << shifts, axis=-1, dtype=index_dtype)
        index &= jnp.array((1 << n_players) - 1, dtype=index_dtype)
        shape = jnp.broadcast_shapes(self.shape, index.shape)
        table = jf.jax_broadcast_to(self.values, (*shape, self.values.shape[-1]))
        index = jnp.broadcast_to(index, shape)
        return cast(
            "Float[V, '*batch']",
            jf.jax_take_along_axis(table, index[..., None], axis=-1, mode="clip")[..., 0],
        )

    def _lookup_bool(
        self,
        coalition: Bool[jax.Array, "... {self.n_players}"],
    ) -> Float[V, "..."]:
        """Pack boolean subsets and delegate to the JIT-compiled table lookup."""
        return self._lookup_packed(pack_bool_coalition(coalition))

    def _reconcile_lookup(
        self,
        out: Float[V, "..."],
        coalition: jax.Array,
        basis: FinitePlayerBasis,
    ) -> Float[V, "..."]:
        params = basis.weight_parameters
        if params or (basis.requires_inexact and not jnp.issubdtype(out.dtype, jnp.inexact)):
            target_dtype = resolve_weight_dtype(out, *params)
            if out.dtype != target_dtype:
                out = cast_value(out, target_dtype, copy=False, device=None)
        target_batch = jnp.broadcast_shapes(self.shape, coalition.shape[:-1], basis.shape)
        if out.shape != target_batch:
            out = cast("Float[V, '...']", jf.jax_broadcast_to(out, target_batch))
        return out

    def _dense_lookup_packed(
        self,
        coalition: UInt8[jax.Array, "#*batch ({self.n_players}+7)//8"],
        basis: FinitePlayerBasis,
    ) -> Any:  # noqa: ANN401 - returns Value or NotImplemented
        """Look up packed subsets only when ``basis`` matches ``self.storage_basis``."""
        if not self.storage_basis.matches(basis):
            return NotImplemented
        return self._reconcile_lookup(self._lookup_packed(coalition), coalition, basis)

    def _dense_lookup_bool(
        self,
        coalition: Bool[jax.Array, "... {self.n_players}"],
        basis: FinitePlayerBasis,
    ) -> Any:  # noqa: ANN401 - returns Value or NotImplemented
        """Look up boolean subsets only when ``basis`` matches ``self.storage_basis``."""
        if not self.storage_basis.matches(basis):
            return NotImplemented
        return self._reconcile_lookup(self._lookup_bool(coalition), coalition, basis)


def _evaluate_dense_table[P](
    game: FinitePlayerGame[P, Any],
    basis: FinitePlayerBasis,
    target_name: str,
) -> tuple[JaxValue, FinitePlayers[P]]:
    """Evaluate ``game`` on every subset in ``basis`` to build a ``(*batch, 2**n)`` table."""
    spec = game._value_spec()  # noqa: SLF001 - internal lazy abstract dtype hook
    if not spec.weak_type and not jnp.issubdtype(spec.dtype, jnp.floating):
        msg = f"{target_name} requires floating JaxValue values, got dtype={spec.dtype}."
        raise CastUnavailable(msg)
    n_players = game.n_players
    target_batch = jnp.broadcast_shapes(game.shape, basis.shape)
    patterns = subset_patterns(n_players).reshape(
        2**n_players, *(1,) * len(target_batch), n_players
    )
    raw_values = (
        game.eval(patterns)
        if isinstance(basis, CoalitionBasis)
        else game.coefficients(patterns, basis=basis)
    )
    checked = _require_dense_values(raw_values, target_name)
    values = cast("JaxValue", jf.jax_moveaxis(checked, 0, -1))
    players = game.players
    if not any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves(values)):
        devices = values.devices()
        if len(devices) == 1 and players.devices() != devices:
            players = players.to_device(next(iter(devices)))
    return values, players


def _materialize_dense[P, DenseT: DenseGame[Any, Any, Any]](
    game: FinitePlayerGame[P, Any],
    target_cls: type[DenseT],
) -> DenseT:
    """Materialize an arbitrary ``FinitePlayerGame`` into ``target_cls`` via the best basis path."""
    target_basis = target_cls.storage_basis
    target_name = target_cls.__name__
    direct_bases = game._direct_bases()  # noqa: SLF001 - internal direct-bases hook

    # 1. Direct match on target_basis -> evaluate directly in target_basis.
    for src in direct_bases:
        if src.matches(target_basis):
            values, players = _evaluate_dense_table(game, target_basis, target_name)
            return target_cls(values, players)

    # 2. Direct source with a bulk O(n * 2**n) dense transform to target_basis.
    for src in direct_bases:
        if has_dense_transform(src, target_basis):
            table, players = _evaluate_dense_table(game, src, target_name)
            reqs = dense_transform_required_functions(src, target_basis)
            if _supports_dense_functions(table, reqs):
                transformed = resolve_dense_transform(table, game.n_players, src, target_basis)
                return target_cls(transformed, players)

    # 3. Pointwise Coalition evaluation + bulk dense transform (e.g. BetaBasis -> DenseMoebiusGame).
    if not isinstance(target_basis, CoalitionBasis) and has_dense_transform(
        COALITION, target_basis
    ):
        table, players = _evaluate_dense_table(game, COALITION, target_name)
        reqs = dense_transform_required_functions(COALITION, target_basis)
        if _supports_dense_functions(table, reqs):
            transformed = resolve_dense_transform(table, game.n_players, COALITION, target_basis)
            return target_cls(transformed, players)

    # 4. General pointwise evaluation in target_basis.
    values, players = _evaluate_dense_table(game, target_basis, target_name)
    return target_cls(values, players)


def _wire_dense_pair(
    src_cls: type[DenseGame[Any, Any, Any]],
    dst_cls: type[DenseGame[Any, Any, Any]],
) -> None:
    if not has_dense_transform(src_cls.storage_basis, dst_cls.storage_basis):
        return

    def _convert(game: DenseGame[Any, Any, Any]) -> DenseGame[Any, Any, Any]:
        reqs = dense_transform_required_functions(src_cls.storage_basis, dst_cls.storage_basis)
        values = _require_dense_values(game.values, dst_cls.__name__, required_functions=reqs)
        transformed = resolve_dense_transform(
            values, game.n_players, src_cls.storage_basis, dst_cls.storage_basis
        )
        return dst_cls(transformed, game.players)

    caster(src_cls, dst_cls, _convert, cost=_DENSE_TRANSFORM_COST)


def register_dense_game[DenseT: type[DenseGame[Any, Any, Any]]](cls: DenseT) -> DenseT:
    """Register direct lookups, pairwise dense casts, and fallback materialization for ``cls``.

    Apply *outside* ``@dataclass(slots=True)`` so registrations bind to the final replacement class.
    """
    if not hasattr(cls, "storage_basis"):
        msg = f"{cls.__name__} must define a ClassVar storage_basis."
        raise TypeError(msg)

    basis_cls = type(cls.storage_basis)
    register_coefficients(cls, basis_cls, cls._dense_lookup_packed, encoding="packed")
    register_coefficients(cls, basis_cls, cls._dense_lookup_bool, encoding="bool")

    for other in _DENSE_GAME_CLASSES:
        _wire_dense_pair(cls, other)
        _wire_dense_pair(other, cls)

    def _fallback_materialize(game: FinitePlayerGame[Any, Any]) -> DenseGame[Any, Any, Any]:
        return _materialize_dense(game, cls)

    caster(FinitePlayerGame, cls, _fallback_materialize, cost=_DENSE_FALLBACK_COST)

    _DENSE_GAME_CLASSES.append(cls)
    for hook in _DENSE_REGISTRATION_HOOKS:
        hook(cls)
    return cls


@register_dense_game
@typechecked
@dataclass(slots=True, frozen=True, weakref_slot=True)
class DenseCoalitionGame[P, V: JaxValue = JaxValue](DenseGame[P, V, "DenseCoalitionGame[P, V]"]):
    """A batch of finite games stored as dense coalition-value tables.

    Entry ``i`` holds ``v(S_i)`` where ``S_i`` has little-endian membership bits ``i``.
    Entry zero is the empty coalition's value.
    """

    storage_basis: ClassVar[FinitePlayerBasis] = COALITION

    @override
    def empty_value(self) -> Float[V, "..."]:
        """Read the empty-coalition value directly from index zero."""
        return cast("Float[V, '...']", self.values[..., 0])


@register_dense_game
@typechecked
@dataclass(slots=True, frozen=True, weakref_slot=True)
class DenseMoebiusGame[P, V: JaxValue = JaxValue](DenseGame[P, V, "DenseMoebiusGame[P, V]"]):
    """A batch of finite games stored as dense Möbius-coefficient tables.

    Entry ``i`` holds ``m(T_i)`` where ``T_i`` has little-endian membership bits ``i``.
    """

    storage_basis: ClassVar[FinitePlayerBasis] = MOEBIUS

    @override
    def empty_value(self) -> Float[V, "..."]:
        """Read ``v(empty) = m(empty)`` directly from index zero."""
        return cast("Float[V, '...']", self.values[..., 0])

    @override
    def contributions(self) -> Float[V, "..."]:
        """Read singleton Möbius coefficients directly from power-of-two indices."""
        if self.n_players == 0:
            return self._zeros_like_value((*self.shape, 0))
        idx = jnp.asarray(1 << np.arange(self.n_players))
        return cast("Float[V, '...']", self.values[..., idx])

    @order_coefficients_for(MoebiusBasis)
    def _moebius_by_order(self, order: int) -> Any:  # noqa: ANN401 - returns Value or NotImplemented
        """Use direct O(1)/O(n) slices for order-0 and order-1 Möbius queries."""
        if order == 0:
            return self.values[..., :1]
        if order == 1:
            return self.contributions()
        return NotImplemented


@register_dense_game
@typechecked
@dataclass(slots=True, frozen=True, weakref_slot=True)
class DenseFourierGame[P, V: JaxValue = JaxValue](DenseGame[P, V, "DenseFourierGame[P, V]"]):
    """A batch of finite games stored as dense Fourier-coefficient tables.

    Entry ``i`` holds ``f(T_i)`` where ``T_i`` has little-endian membership bits ``i``.
    """

    storage_basis: ClassVar[FinitePlayerBasis] = FOURIER

    @override
    def empty_value(self) -> Float[V, "..."]:
        """Compute ``v(empty) = sum_T f(T)`` directly across the stored table."""
        return cast("Float[V, '...']", jf.jax_sum(self.values, axis=-1, dtype=self.dtype))

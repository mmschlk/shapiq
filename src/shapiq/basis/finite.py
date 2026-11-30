"""Discrete linear bases for finite-player cooperative games."""

from abc import abstractmethod
from dataclasses import dataclass, field
from math import comb
from typing import TYPE_CHECKING, Any, ClassVar, cast, override

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jaxtyping import Bool, Float, Shaped, UInt8
from ndlike import jax_functions as jf
from ndlike.jax_like import JaxLike
from ndlike.protected_axis.jax import JaxAxisProtected

from shapiq.coalition import FiniteCoalition
from shapiq.coalition.coalition import packed_is_empty
from shapiq.typing import typechecked
from shapiq.value import Value
from shapiq.value._dtype import (
    WeightParameter,
    as_weight_parameter,
    resolve_weight_dtype,
    weight_precision,
)

from .base import Basis

if TYPE_CHECKING:
    from jax.typing import DTypeLike

    from shapiq.game.finite import FinitePlayerGame

_BATCH = jnp.empty((0,), dtype=jnp.uint8)


def _safe_pow(base: jax.Array, exponent: jax.Array) -> jax.Array:
    """Compute ``base ** exponent`` with ``0**0 == 1`` and NaN-free JAX gradients."""
    is_zero = exponent == 0
    safe_base = jnp.where(is_zero, jnp.ones((), dtype=base.dtype), base)
    return jnp.where(is_zero, jnp.ones((), dtype=base.dtype), safe_base**exponent)


def _promote_zero_like[V: Value](zero: Shaped[V, "..."], dtype: jnp.dtype) -> Shaped[V, "..."]:
    """Promote a zero template to ``dtype`` while preserving structured ``JaxValue`` types."""
    if isinstance(zero, jax.Array):
        return cast("Shaped[V, '...']", jnp.zeros(zero.shape, dtype=dtype))
    return cast("Shaped[V, '...']", jf.jax_multiply(zero, jnp.ones((), dtype=dtype)))


def _is_empty_interaction(interaction: FiniteCoalition, n_players: int) -> Bool[jax.Array, "..."]:
    """Return a boolean mask indicating empty interactions for bool or packed encodings."""
    if interaction.dtype == jnp.uint8:
        return packed_is_empty(interaction, n_players)
    return jnp.sum(interaction, axis=-1) == 0


class FinitePlayerBasis(Basis, JaxLike[Any]):
    """A discrete linear basis for finite-player games (one coordinate per local subset).

    Subclasses inherit ``JaxAxisProtected`` with their own protected layout:
    parameter-free singleton bases carry a zero-byte ``_batch`` field (shape ``()``),
    while parameterized bases (such as ``WeightedBanzhafBasis`` and ``BetaBasis``)
    carry dynamic parameter leaves that broadcast into game and query batches.
    """

    preserves_additivity: ClassVar[bool] = False
    requires_inexact: ClassVar[bool] = True
    is_singleton: ClassVar[bool] = False
    _singleton_instance: ClassVar["FinitePlayerBasis | None"] = None

    @property
    def weight_parameters(self) -> tuple[jax.Array, ...]:
        """Return typed dynamic parameters of this basis, if any."""
        return ()

    def matches(self, other: "FinitePlayerBasis") -> bool:
        """Return whether ``self`` and ``other`` denote the same concrete basis (JIT-safe)."""
        if self is other:
            return True
        return type(self) is type(other) and type(self).is_singleton

    @abstractmethod
    def basis_value(
        self,
        interactions: Bool[jax.Array, "#*batch n_interactions n_players"],
        coalitions: Bool[jax.Array, "#*batch n_players"],
    ) -> jax.Array:
        """Evaluate basis elements ``b_T(S)`` for sparse coalition evaluation ``v(S) = sum_T c_T b_T(S)``."""

    def resolved_dtype(self, value: Value | jax.ShapeDtypeStruct) -> jnp.dtype | None:
        """Return the promoted dtype required by this basis for ``value``, or ``None`` if unchanged."""
        params = self.weight_parameters
        if params or (self.requires_inexact and not jnp.issubdtype(value.dtype, jnp.inexact)):
            return resolve_weight_dtype(value, *params)
        return None

    def zero_like[P, V: Value](
        self,
        game: "FinitePlayerGame[P, V]",
        shape: tuple[int, ...],
    ) -> Shaped[V, "..."]:
        """Return zero coefficients of ``shape`` matching ``game``'s value structure and basis dtype."""
        zero = game._zeros_like_value(shape)  # noqa: SLF001 - internal lazy zero hook
        target_dtype = self.resolved_dtype(zero)
        if target_dtype is not None:
            return _promote_zero_like(zero, target_dtype)
        return zero

    def apply_constant[V: Value](
        self,
        values: Shaped[V, "..."],
        bias: Value,
        interaction: FiniteCoalition,
        n_players: int,
    ) -> Shaped[V, "..."]:
        """Add the ``self``-basis coordinates of the constant game ``S -> bias`` to ``values``.

        Default applies to bases where every non-empty basis element has zero contribution to a
        constant game (Möbius, Fourier, Weighted Banzhaf, Beta, Bernoulli): ``bias`` is added only
        on the empty interaction.
        """
        is_empty = _is_empty_interaction(interaction, n_players)
        target_batch = jnp.broadcast_shapes(values.shape, bias.shape, is_empty.shape)
        values_b = jf.jax_broadcast_to(values, target_batch)
        bias_b = jf.jax_broadcast_to(bias, target_batch)
        is_empty_b = jnp.broadcast_to(is_empty, target_batch)
        return cast(
            "Shaped[V, '...']",
            jf.jax_where(is_empty_b, jf.jax_add(values_b, bias_b), values_b),
        )

    def apply_constant_by_order[V: Value](
        self,
        values: Shaped[V, "..."],
        bias: Value,
        order: int,
        n_players: int,
    ) -> Shaped[V, "..."]:
        """Add the order-``order`` ``self``-basis coordinates of ``S -> bias`` to ``values``."""
        del n_players
        if order == 0:
            return cast("Shaped[V, '...']", jf.jax_add(values, jf.jax_expand_dims(bias, axis=-1)))
        return values


@typechecked
@dataclass(frozen=True, slots=True, weakref_slot=True)
class CoalitionBasis(FinitePlayerBasis, JaxAxisProtected["CoalitionBasis"]):
    """The standard Coalition basis: coordinate ``S`` is the coalition value ``v(S)``."""

    _batch: UInt8[jax.Array, "*batch 0"] = field(
        default_factory=lambda: _BATCH, kw_only=True, repr=False
    )
    protected_axes: ClassVar[dict[str, int]] = {"_batch": 1}
    preserves_additivity: ClassVar[bool] = False
    requires_inexact: ClassVar[bool] = False
    is_singleton: ClassVar[bool] = True

    @override
    def basis_value(
        self,
        interactions: Bool[jax.Array, "#*batch n_interactions n_players"],
        coalitions: Bool[jax.Array, "#*batch n_players"],
    ) -> jax.Array:
        """Indicator ``1[T == S]`` for point-mass coalition basis elements."""
        return jnp.all(interactions == coalitions[..., None, :], axis=-1)

    @override
    def apply_constant[V: Value](
        self,
        values: Shaped[V, "..."],
        bias: Value,
        interaction: FiniteCoalition,
        n_players: int,
    ) -> Shaped[V, "..."]:
        """A constant game equals ``bias`` on every coalition."""
        del interaction, n_players
        return cast("Shaped[V, '...']", jf.jax_add(values, bias))

    @override
    def apply_constant_by_order[V: Value](
        self,
        values: Shaped[V, "..."],
        bias: Value,
        order: int,
        n_players: int,
    ) -> Shaped[V, "..."]:
        """A constant game equals ``bias`` at every order."""
        del order, n_players
        return cast("Shaped[V, '...']", jf.jax_add(values, jf.jax_expand_dims(bias, axis=-1)))


@typechecked
@dataclass(frozen=True, slots=True, weakref_slot=True)
class MoebiusBasis(FinitePlayerBasis, JaxAxisProtected["MoebiusBasis"]):
    """The Möbius (unanimity) basis: ``v(S) = sum_{T <= S} m(T)``."""

    _batch: UInt8[jax.Array, "*batch 0"] = field(
        default_factory=lambda: _BATCH, kw_only=True, repr=False
    )
    protected_axes: ClassVar[dict[str, int]] = {"_batch": 1}
    preserves_additivity: ClassVar[bool] = True
    requires_inexact: ClassVar[bool] = False
    is_singleton: ClassVar[bool] = True

    @override
    def basis_value(
        self,
        interactions: Bool[jax.Array, "#*batch n_interactions n_players"],
        coalitions: Bool[jax.Array, "#*batch n_players"],
    ) -> jax.Array:
        """Unanimity basis element ``u_T(S) = 1[T <= S]``."""
        return ~jnp.any(interactions & ~coalitions[..., None, :], axis=-1)

    @override
    def zero_like[P, V: Value](
        self,
        game: "FinitePlayerGame[P, V]",
        shape: tuple[int, ...],
    ) -> Shaped[V, "..."]:
        """Return zero Möbius coefficients matching subset-inversion integer promotion."""
        return cast(
            "Shaped[V, '...']",
            jf.jax_sum(game._zeros_like_value((0, *shape)), axis=0),  # noqa: SLF001 - internal lazy zero hook
        )


@typechecked
@dataclass(frozen=True, slots=True, weakref_slot=True)
class FourierBasis(FinitePlayerBasis, JaxAxisProtected["FourierBasis"]):
    """The unbiased Walsh-Hadamard Fourier basis: ``v(S) = sum_T f(T) * (-1)**|T & S|``."""

    _batch: UInt8[jax.Array, "*batch 0"] = field(
        default_factory=lambda: _BATCH, kw_only=True, repr=False
    )
    protected_axes: ClassVar[dict[str, int]] = {"_batch": 1}
    preserves_additivity: ClassVar[bool] = True
    requires_inexact: ClassVar[bool] = True
    is_singleton: ClassVar[bool] = True

    @override
    def basis_value(
        self,
        interactions: Bool[jax.Array, "#*batch n_interactions n_players"],
        coalitions: Bool[jax.Array, "#*batch n_players"],
    ) -> jax.Array:
        """Walsh character ``chi_T(S) = (-1)**|T & S|``."""
        parity = jnp.sum(interactions & coalitions[..., None, :], axis=-1)
        return jnp.where((parity & 1) == 0, jnp.int8(1), jnp.int8(-1))


@typechecked
@dataclass(frozen=True, slots=True, weakref_slot=True)
class WeightedBanzhafBasis(FinitePlayerBasis, JaxAxisProtected["WeightedBanzhafBasis"]):
    """The p-centered (Weighted Banzhaf) basis: ``psi_{p, T}(S) = prod_{i in T} (x_i - p)``.

    A game's coordinates in this basis are literally its Weighted Banzhaf interaction indices
    ``I^{WB(p)}(T)`` (with ``I^{WB(p)}(empty) = E_{mu_p}[v]``). Truncating at ``|T| <= k``
    yields the unique ``L^2(mu_p)``-optimal ``k``-additive approximation of the game.
    """

    p: WeightParameter
    protected_axes: ClassVar[dict[str, int]] = {"p": 0}
    broadcasted_batch: ClassVar[set[str]] = {"p"}
    preserves_additivity: ClassVar[bool] = True
    requires_inexact: ClassVar[bool] = True
    is_singleton: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Normalize ``p`` as a JAX array preserving weak Python scalars and strong array dtypes."""
        object.__setattr__(self, "p", as_weight_parameter(self.p))

    @property
    @override
    def weight_parameters(self) -> tuple[jax.Array, ...]:
        """Return the typed parameter ``(p,)``."""
        return (jnp.asarray(self.p),)

    @override
    def matches(self, other: FinitePlayerBasis) -> bool:
        """Return True only when ``other`` has the same concrete type and known-equal ``p`` (JIT-safe)."""
        if self is other:
            return True
        if type(other) is not type(self):
            return False
        if type(self).is_singleton:
            return True
        p_self = jnp.asarray(self.p)
        p_other = jnp.asarray(other.p)
        if isinstance(p_self, Tracer) or isinstance(p_other, Tracer):
            return False
        if p_self.shape != p_other.shape:
            return False
        with jax.ensure_compile_time_eval():
            return bool(jnp.all(p_self == p_other))

    @override
    def basis_value(
        self,
        interactions: Bool[jax.Array, "#*batch n_interactions n_players"],
        coalitions: Bool[jax.Array, "#*batch n_players"],
    ) -> jax.Array:
        """Evaluate ``psi_{p, T}(S) = (1 - p)**|T & S| * (-p)**|T - S|``."""
        (p_raw,) = self.weight_parameters
        dtype = weight_precision(p_raw)
        p = p_raw.astype(dtype)
        overlap = jnp.sum(interactions & coalitions[..., None, :], axis=-1)
        missing = jnp.sum(interactions & ~coalitions[..., None, :], axis=-1)
        p_exp = p[..., None]
        return _safe_pow(1 - p_exp, overlap) * _safe_pow(-p_exp, missing)


class _BetaFamilyBasis(FinitePlayerBasis):
    """Shared moment/table math for ``BetaBasis`` and its parameter-free ``BernoulliBasis``."""

    preserves_additivity: ClassVar[bool] = True
    requires_inexact: ClassVar[bool] = True

    @abstractmethod
    def moments(
        self, max_order: int, dtype: "DTypeLike"
    ) -> Float[jax.Array, "*batch {max_order}+1"]:
        """Return distribution moments ``mu_r = E[p**r]`` for ``r = 0..max_order``."""

    def inverse_moments(
        self, max_order: int, dtype: "DTypeLike"
    ) -> Float[jax.Array, "*batch {max_order}+1"]:
        """Return the binomial inverse sequence ``d_r`` satisfying ``sum_j C(r, j) mu_{r-j} d_j = delta_{r,0}``."""
        mu = self.moments(max_order, dtype)
        batch_shape = mu.shape[:-1]
        d_list: list[jax.Array] = [jnp.ones(batch_shape, dtype=dtype)]
        for r in range(1, max_order + 1):
            acc = jnp.zeros(batch_shape, dtype=dtype)
            for j in range(r):
                acc = acc + jnp.asarray(comb(r, j), dtype=dtype) * mu[..., r - j] * d_list[j]
            d_list.append(-acc)
        return jnp.stack(d_list, axis=-1)

    def basis_table(
        self, max_order: int, dtype: "DTypeLike"
    ) -> Float[jax.Array, "*batch {max_order}+1 {max_order}+1"]:
        """Return table ``B[..., t, k] = sum_{j=0}^k C(k, j) d_{t - j}`` for ``0 <= k <= t <= max_order``."""
        d = self.inverse_moments(max_order, dtype)
        size = max_order + 1
        t_idx = np.arange(size)[:, None]
        j_idx = np.arange(size)[None, :]
        valid = j_idx <= t_idx
        diff = np.where(valid, t_idx - j_idx, 0)
        d_mat = jnp.where(jnp.asarray(valid), d[..., diff], jnp.zeros((), dtype=dtype))
        pascal = np.zeros((size, size), dtype=float)
        for k in range(size):
            for j in range(k + 1):
                pascal[k, j] = comb(k, j)
        p_mat = jnp.asarray(pascal, dtype=dtype)
        return jnp.einsum("...tj,kj->...tk", d_mat, p_mat)

    @override
    def basis_value(
        self,
        interactions: Bool[jax.Array, "#*batch n_interactions n_players"],
        coalitions: Bool[jax.Array, "#*batch n_players"],
    ) -> jax.Array:
        """Evaluate ``b^{alpha, beta}_T(S)`` via the ``(|T|, |T & S|)`` basis table."""
        dtype = weight_precision(*self.weight_parameters)
        n_players = interactions.shape[-1]
        table = self.basis_table(n_players, dtype)
        t_sizes = jnp.sum(interactions, axis=-1)
        overlap = jnp.sum(interactions & coalitions[..., None, :], axis=-1)
        target_batch = jnp.broadcast_shapes(
            self.shape, interactions.shape[:-2], coalitions.shape[:-1]
        )
        n_interactions = interactions.shape[-2]
        table_b = jnp.broadcast_to(table, (*target_batch, n_players + 1, n_players + 1))
        t_b = jnp.broadcast_to(t_sizes, (*target_batch, n_interactions))
        k_b = jnp.broadcast_to(overlap, (*target_batch, n_interactions))
        batch_indices = jnp.ix_(*(jnp.arange(dim) for dim in target_batch)) if target_batch else ()
        expanded_batch = tuple(idx[..., None] for idx in batch_indices)
        return table_b[(*expanded_batch, t_b, k_b)]


@typechecked
@dataclass(frozen=True, slots=True, weakref_slot=True)
class BetaBasis[OwnerT: JaxLike[Any] = "BetaBasis[Any]"](
    _BetaFamilyBasis, JaxAxisProtected[OwnerT]
):
    """Dual basis of the Alpha-Beta interaction index for ``p ~ Beta(beta, alpha)``.

    A game's coordinates in this basis are its Alpha-Beta interaction indices
    ``I^{alpha, beta}(T) = sum_{U >= T} mu_{|U| - |T|} m(U)`` with
    ``mu_r = B(r + beta, alpha) / B(alpha, beta)``. Specializing ``alpha = beta = 1``
    yields ``BernoulliBasis`` (the dual basis of SII).
    """

    alpha: WeightParameter
    beta: WeightParameter
    protected_axes: ClassVar[dict[str, int]] = {"alpha": 0, "beta": 0}
    broadcasted_batch: ClassVar[set[str]] = {"alpha", "beta"}
    is_singleton: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Normalize ``alpha`` and ``beta`` as JAX arrays without expanding their batches."""
        object.__setattr__(self, "alpha", as_weight_parameter(self.alpha))
        object.__setattr__(self, "beta", as_weight_parameter(self.beta))

    @property
    @override
    def weight_parameters(self) -> tuple[jax.Array, ...]:
        """Return the typed parameters ``(alpha, beta)``."""
        return (jnp.asarray(self.alpha), jnp.asarray(self.beta))

    @override
    def matches(self, other: FinitePlayerBasis) -> bool:
        """Return True only when ``other`` has the same concrete type and known-equal parameters."""
        if self is other:
            return True
        if type(other) is not type(self):
            return False
        if type(self).is_singleton:
            return True
        a1, b1 = self.weight_parameters
        a2, b2 = other.weight_parameters
        if any(isinstance(x, Tracer) for x in (a1, b1, a2, b2)):
            return False
        if a1.shape != a2.shape or b1.shape != b2.shape:
            return False
        with jax.ensure_compile_time_eval():
            return bool(jnp.all(a1 == a2) and jnp.all(b1 == b2))

    @override
    def moments(
        self, max_order: int, dtype: "DTypeLike"
    ) -> Float[jax.Array, "*batch {max_order}+1"]:
        """Return Beta moments ``mu_r = E[p**r]`` for ``r = 0..max_order``."""
        alpha = jnp.asarray(self.alpha).astype(dtype)
        beta = jnp.asarray(self.beta).astype(dtype)
        alpha, beta = jnp.broadcast_arrays(alpha, beta)
        ones = jnp.ones((*alpha.shape, 1), dtype=dtype)
        if max_order == 0:
            return ones
        steps = jnp.arange(max_order, dtype=dtype)
        ratios = (beta[..., None] + steps) / (alpha[..., None] + beta[..., None] + steps)
        return jnp.concatenate((ones, jnp.cumprod(ratios, axis=-1)), axis=-1)


@typechecked
@dataclass(frozen=True, slots=True, weakref_slot=True)
class BernoulliBasis(_BetaFamilyBasis, JaxAxisProtected["BernoulliBasis"]):
    """The Bernoulli basis (dual basis of the Shapley Interaction Index, ``alpha = beta = 1``)."""

    alpha: ClassVar[float] = 1.0
    beta: ClassVar[float] = 1.0
    _batch: UInt8[jax.Array, "*batch 0"] = field(
        default_factory=lambda: _BATCH, kw_only=True, repr=False
    )
    protected_axes: ClassVar[dict[str, int]] = {"_batch": 1}
    is_singleton: ClassVar[bool] = True

    @property
    @override
    def weight_parameters(self) -> tuple[jax.Array, ...]:
        """Return empty tuple since BernoulliBasis has no dynamic parameters."""
        return ()

    @override
    def moments(
        self, max_order: int, dtype: "DTypeLike"
    ) -> Float[jax.Array, "*batch {max_order}+1"]:
        """Return uniform moments ``mu_r = 1 / (r + 1)``."""
        return jnp.broadcast_to(
            jnp.reciprocal(jnp.arange(1, max_order + 2, dtype=dtype)),
            (*self.shape, max_order + 1),
        )


COALITION = CoalitionBasis()
MOEBIUS = MoebiusBasis()
FOURIER = FourierBasis()
BERNOULLI = BernoulliBasis()

CoalitionBasis._singleton_instance = COALITION  # noqa: SLF001 - bind singleton registry hub
MoebiusBasis._singleton_instance = MOEBIUS  # noqa: SLF001 - bind singleton registry hub
FourierBasis._singleton_instance = FOURIER  # noqa: SLF001 - bind singleton registry hub
BernoulliBasis._singleton_instance = BERNOULLI  # noqa: SLF001 - bind singleton registry hub

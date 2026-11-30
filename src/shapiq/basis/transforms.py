"""Built-in pointwise, sparse, and dense transforms between finite-player game bases."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax.core import Tracer
from jaxtyping import Bool, Float, Shaped
from ndlike import jax_functions as jf

from shapiq.coalition.coalition import powerset, subset_patterns
from shapiq.value._dtype import default_float_dtype, resolve_weight_dtype, weight_precision
from shapiq.value.value import JaxValue

from .finite import (
    BernoulliBasis,
    CoalitionBasis,
    FinitePlayerBasis,
    FourierBasis,
    MoebiusBasis,
    WeightedBanzhafBasis,
    _BetaFamilyBasis,
    _safe_pow,
)
from .registry import (
    register_dense_transform,
    register_sparse_transform,
    register_transform,
)

if TYPE_CHECKING:
    from shapiq.game.finite import FinitePlayerGame
    from shapiq.game.sparse import SparseGame


def _align_leading_axis[V: JaxValue](
    values: Shaped[V, "..."],
    target_batch: tuple[int, ...],
) -> Shaped[V, "..."]:
    """Broadcast ``(n_lead, *batch)`` to ``(n_lead, *target_batch)`` while preserving axis 0."""
    n_lead = values.shape[0]
    extra = len(target_batch) - (values.ndim - 1)
    aligned = (
        jf.jax_reshape(values, (n_lead, *(1,) * extra, *values.shape[1:])) if extra > 0 else values
    )
    return cast("Shaped[V, '...']", jf.jax_broadcast_to(aligned, (n_lead, *target_batch)))


def _weight_cast_dtype(target_dtype: jnp.dtype) -> jnp.dtype:
    """Return the floating dtype compatible with ``target_dtype`` (real part for complex)."""
    if jnp.issubdtype(target_dtype, jnp.complexfloating):
        return jnp.finfo(target_dtype).dtype
    return target_dtype


def _scale_by_pow2[V: JaxValue](
    values: Shaped[V, "..."], exponent: int | jax.Array
) -> Shaped[V, "..."]:
    """Scale ``values`` by ``2**exponent`` using chunked exact power-of-2 factors.

    Splitting large exponents into safe normal power-of-2 steps (with an XLA optimization
    barrier between steps) preserves exact IEEE-754 range without overflowing ``2**exponent``
    (e.g. ``float16`` at ``n = 16``) while remaining purely linear for exact JAX derivatives
    at zero.
    """
    if jnp.issubdtype(values.dtype, jnp.complexfloating):
        scale_dtype = jnp.finfo(values.dtype).dtype
    elif jnp.issubdtype(values.dtype, jnp.floating):
        scale_dtype = values.dtype
    else:
        scale_dtype = default_float_dtype()

    finfo = jnp.finfo(scale_dtype)
    max_step = min(int(finfo.maxexp) - 1, -int(finfo.minexp))
    one = jnp.ones((), dtype=scale_dtype)

    out: Any = values
    if isinstance(values, jax.Array) and not (
        jnp.issubdtype(values.dtype, jnp.floating)
        or jnp.issubdtype(values.dtype, jnp.complexfloating)
    ):
        out = values.astype(scale_dtype)

    mul = (lambda a, b: a * b) if isinstance(out, jax.Array) else jf.jax_multiply
    if isinstance(exponent, int) and abs(exponent) <= max_step:
        return cast("Shaped[V, '...']", mul(out, jnp.ldexp(one, exponent)))
    rem = jnp.asarray(exponent, dtype=jnp.int32)
    for _ in range(3):
        step = jnp.clip(rem, -max_step, max_step)
        out = jax.lax.optimization_barrier(mul(out, jnp.ldexp(one, step)))
        rem = rem - step
    return cast("Shaped[V, '...']", out)


def _broadcast_basis_array(arr: jax.Array, target_batch: tuple[int, ...]) -> jax.Array:
    """Broadcast a basis parameter array with logical shape ``arr.shape`` to ``(1, *target_batch)``."""
    return jnp.broadcast_to(arr, target_batch)[None, ...]


# =============================================================================
# Dense O(n * 2**n) Kronecker transforms
# =============================================================================


@register_dense_transform(CoalitionBasis, MoebiusBasis, required_functions=(jf.jax_subtract,))
@jax.jit(static_argnames=("n_players",))
def _dense_coalition_to_moebius[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    *,
    src_basis: CoalitionBasis,
    dst_basis: MoebiusBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the fast Möbius transform (Coalition -> Möbius) in ``O(n * 2**n)``."""
    del src_basis, dst_basis
    batch_shape = table.shape[:-1]
    out: JaxValue = table
    for k in range(n_players):
        out = jf.jax_reshape(out, (*batch_shape, 1 << (n_players - 1 - k), 2, 1 << k))
        low = out[..., 0, :]
        high = out[..., 1, :]
        out = jf.jax_stack((low, jf.jax_subtract(high, low)), axis=-2)
    return cast(
        "Float[V, '*batch n_coalitions']", jf.jax_reshape(out, (*batch_shape, 1 << n_players))
    )


@register_dense_transform(MoebiusBasis, CoalitionBasis, required_functions=(jf.jax_add,))
@jax.jit(static_argnames=("n_players",))
def _dense_moebius_to_coalition[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    *,
    src_basis: MoebiusBasis,
    dst_basis: CoalitionBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the fast zeta transform (Möbius -> Coalition) in ``O(n * 2**n)``."""
    del src_basis, dst_basis
    batch_shape = table.shape[:-1]
    out: JaxValue = table
    for k in range(n_players):
        out = jf.jax_reshape(out, (*batch_shape, 1 << (n_players - 1 - k), 2, 1 << k))
        low = out[..., 0, :]
        high = out[..., 1, :]
        out = jf.jax_stack((low, jf.jax_add(low, high)), axis=-2)
    return cast(
        "Float[V, '*batch n_coalitions']", jf.jax_reshape(out, (*batch_shape, 1 << n_players))
    )


@register_dense_transform(
    CoalitionBasis,
    FourierBasis,
    required_functions=(jf.jax_add, jf.jax_subtract, jf.jax_multiply),
)
@jax.jit(static_argnames=("n_players",))
def _dense_coalition_to_fourier[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    *,
    src_basis: CoalitionBasis,
    dst_basis: FourierBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the normalized fast Walsh-Hadamard transform (Coalition -> Fourier)."""
    del src_basis, dst_basis
    batch_shape = table.shape[:-1]
    out: JaxValue = table
    half = jnp.asarray(0.5, dtype=table.dtype)
    for k in range(n_players):
        out = jf.jax_reshape(out, (*batch_shape, 1 << (n_players - 1 - k), 2, 1 << k))
        half_low = jf.jax_multiply(half, out[..., 0, :])
        half_high = jf.jax_multiply(half, out[..., 1, :])
        out = jf.jax_stack(
            (jf.jax_add(half_low, half_high), jf.jax_subtract(half_low, half_high)), axis=-2
        )
    return cast(
        "Float[V, '*batch n_coalitions']", jf.jax_reshape(out, (*batch_shape, 1 << n_players))
    )


@register_dense_transform(
    FourierBasis, CoalitionBasis, required_functions=(jf.jax_add, jf.jax_subtract)
)
@jax.jit(static_argnames=("n_players",))
def _dense_fourier_to_coalition[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    *,
    src_basis: FourierBasis,
    dst_basis: CoalitionBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the unnormalized fast Walsh-Hadamard transform (Fourier -> Coalition)."""
    del src_basis, dst_basis
    batch_shape = table.shape[:-1]
    out: JaxValue = table
    for k in range(n_players):
        out = jf.jax_reshape(out, (*batch_shape, 1 << (n_players - 1 - k), 2, 1 << k))
        low = out[..., 0, :]
        high = out[..., 1, :]
        out = jf.jax_stack((jf.jax_add(low, high), jf.jax_subtract(low, high)), axis=-2)
    return cast(
        "Float[V, '*batch n_coalitions']", jf.jax_reshape(out, (*batch_shape, 1 << n_players))
    )


@register_dense_transform(
    MoebiusBasis,
    FourierBasis,
    required_functions=(jf.jax_add, jf.jax_multiply, jf.jax_negative),
)
@jax.jit(static_argnames=("n_players",))
def _dense_moebius_to_fourier[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    *,
    src_basis: MoebiusBasis,
    dst_basis: FourierBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the direct Möbius -> Fourier Kronecker transform in ``O(n * 2**n)``."""
    del src_basis, dst_basis
    batch_shape = table.shape[:-1]
    out: JaxValue = table
    half = jnp.asarray(0.5, dtype=table.dtype)
    for k in range(n_players):
        out = jf.jax_reshape(out, (*batch_shape, 1 << (n_players - 1 - k), 2, 1 << k))
        low = out[..., 0, :]
        high = out[..., 1, :]
        half_high = jf.jax_multiply(half, high)
        out = jf.jax_stack((jf.jax_add(low, half_high), jf.jax_negative(half_high)), axis=-2)
    return cast(
        "Float[V, '*batch n_coalitions']", jf.jax_reshape(out, (*batch_shape, 1 << n_players))
    )


@register_dense_transform(
    FourierBasis, MoebiusBasis, required_functions=(jf.jax_add, jf.jax_multiply)
)
@jax.jit(static_argnames=("n_players",))
def _dense_fourier_to_moebius[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    *,
    src_basis: FourierBasis,
    dst_basis: MoebiusBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the direct Fourier -> Möbius Kronecker transform in ``O(n * 2**n)``."""
    del src_basis, dst_basis
    batch_shape = table.shape[:-1]
    out: JaxValue = table
    neg_two = jnp.asarray(-2.0, dtype=table.dtype)
    for k in range(n_players):
        out = jf.jax_reshape(out, (*batch_shape, 1 << (n_players - 1 - k), 2, 1 << k))
        low = out[..., 0, :]
        high = out[..., 1, :]
        out = jf.jax_stack((jf.jax_add(low, high), jf.jax_multiply(neg_two, high)), axis=-2)
    return cast(
        "Float[V, '*batch n_coalitions']", jf.jax_reshape(out, (*batch_shape, 1 << n_players))
    )


def _prepare_dense_wb[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    basis: WeightedBanzhafBasis,
) -> tuple[JaxValue, jax.Array, tuple[int, ...]]:
    (p_raw,) = basis.weight_parameters
    target_dtype = resolve_weight_dtype(table, p_raw)
    batch_shape = jnp.broadcast_shapes(table.shape[:-1], basis.shape)
    out = jf.jax_broadcast_to(table.astype(target_dtype), (*batch_shape, table.shape[-1]))
    p = jnp.broadcast_to(p_raw.astype(_weight_cast_dtype(target_dtype)), batch_shape)
    return out, p, batch_shape


@register_dense_transform(
    CoalitionBasis,
    WeightedBanzhafBasis,
    required_functions=(jf.jax_add, jf.jax_subtract, jf.jax_multiply),
)
@jax.jit(static_argnames=("n_players",))
def _dense_coalition_to_wb[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    *,
    src_basis: CoalitionBasis,
    dst_basis: WeightedBanzhafBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the ``O(n * 2**n)`` Kronecker pass ``[[1 - p, p], [-1, 1]]``."""
    del src_basis
    out, p, batch_shape = _prepare_dense_wb(table, dst_basis)
    p_step = p[..., None, None]
    one_minus_p = 1 - p_step
    for k in range(n_players):
        out = jf.jax_reshape(out, (*batch_shape, 1 << (n_players - 1 - k), 2, 1 << k))
        low = out[..., 0, :]
        high = out[..., 1, :]
        out = jf.jax_stack(
            (
                jf.jax_add(jf.jax_multiply(one_minus_p, low), jf.jax_multiply(p_step, high)),
                jf.jax_subtract(high, low),
            ),
            axis=-2,
        )
    return cast(
        "Float[V, '*batch n_coalitions']", jf.jax_reshape(out, (*batch_shape, 1 << n_players))
    )


@register_dense_transform(
    WeightedBanzhafBasis,
    CoalitionBasis,
    required_functions=(jf.jax_add, jf.jax_subtract, jf.jax_multiply),
)
@jax.jit(static_argnames=("n_players",))
def _dense_wb_to_coalition[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    *,
    src_basis: WeightedBanzhafBasis,
    dst_basis: CoalitionBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the ``O(n * 2**n)`` Kronecker pass ``[[1, -p], [1, 1 - p]]``."""
    del dst_basis
    out, p, batch_shape = _prepare_dense_wb(table, src_basis)
    p_step = p[..., None, None]
    one_minus_p = 1 - p_step
    for k in range(n_players):
        out = jf.jax_reshape(out, (*batch_shape, 1 << (n_players - 1 - k), 2, 1 << k))
        low = out[..., 0, :]
        high = out[..., 1, :]
        out = jf.jax_stack(
            (
                jf.jax_subtract(low, jf.jax_multiply(p_step, high)),
                jf.jax_add(low, jf.jax_multiply(one_minus_p, high)),
            ),
            axis=-2,
        )
    return cast(
        "Float[V, '*batch n_coalitions']", jf.jax_reshape(out, (*batch_shape, 1 << n_players))
    )


@register_dense_transform(
    MoebiusBasis, WeightedBanzhafBasis, required_functions=(jf.jax_add, jf.jax_multiply)
)
@jax.jit(static_argnames=("n_players",))
def _dense_moebius_to_wb[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    *,
    src_basis: MoebiusBasis,
    dst_basis: WeightedBanzhafBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the ``O(n * 2**n)`` Kronecker pass ``[[1, p], [0, 1]]``."""
    del src_basis
    out, p, batch_shape = _prepare_dense_wb(table, dst_basis)
    p_step = p[..., None, None]
    for k in range(n_players):
        out = jf.jax_reshape(out, (*batch_shape, 1 << (n_players - 1 - k), 2, 1 << k))
        low = out[..., 0, :]
        high = out[..., 1, :]
        out = jf.jax_stack((jf.jax_add(low, jf.jax_multiply(p_step, high)), high), axis=-2)
    return cast(
        "Float[V, '*batch n_coalitions']", jf.jax_reshape(out, (*batch_shape, 1 << n_players))
    )


@register_dense_transform(
    WeightedBanzhafBasis, MoebiusBasis, required_functions=(jf.jax_subtract, jf.jax_multiply)
)
@jax.jit(static_argnames=("n_players",))
def _dense_wb_to_moebius[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    *,
    src_basis: WeightedBanzhafBasis,
    dst_basis: MoebiusBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the ``O(n * 2**n)`` Kronecker pass ``[[1, -p], [0, 1]]``."""
    del dst_basis
    out, p, batch_shape = _prepare_dense_wb(table, src_basis)
    p_step = p[..., None, None]
    for k in range(n_players):
        out = jf.jax_reshape(out, (*batch_shape, 1 << (n_players - 1 - k), 2, 1 << k))
        low = out[..., 0, :]
        high = out[..., 1, :]
        out = jf.jax_stack((jf.jax_subtract(low, jf.jax_multiply(p_step, high)), high), axis=-2)
    return cast(
        "Float[V, '*batch n_coalitions']", jf.jax_reshape(out, (*batch_shape, 1 << n_players))
    )


# =============================================================================
# Pointwise basis-to-basis transforms
# =============================================================================


@register_transform(CoalitionBasis, MoebiusBasis)
def _coalition_to_moebius[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_coalition: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: CoalitionBasis,
    dst_basis: MoebiusBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Compute Möbius coefficients by subset inversion, zeroing above known additivity."""
    del src_basis
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001 - internal static bound hook
    effective_bound = n_players if bound is None else min(bound, n_players)
    sizes = jnp.sum(interactions, axis=-1)
    target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1])

    if max_order is not None:
        if max_order > effective_bound:
            return dst_basis.zero_like(game, target_batch)
        cap = max_order
    elif not isinstance(sizes, Tracer):
        if sizes.size == 0:
            return dst_basis.zero_like(game, target_batch)
        max_valid = int(jnp.max(jnp.where(sizes <= effective_bound, sizes, -1)))
        if max_valid < 0:
            return dst_basis.zero_like(game, target_batch)
        cap = max_valid
    else:
        cap = effective_bound

    in_bound = sizes <= cap
    clamped = interactions & in_bound[..., None]
    clamped_b = jnp.broadcast_to(clamped, (*target_batch, n_players))
    sizes_b = jnp.broadcast_to(sizes, target_batch)
    in_bound_b = jnp.broadcast_to(in_bound, target_batch)

    patterns = subset_patterns(cap)
    subsets = powerset(clamped_b, cap)
    pattern_sizes = jnp.sum(patterns, axis=-1, dtype=sizes_b.dtype)
    if cap == 0:
        required_sizes = jnp.zeros((1,), dtype=sizes_b.dtype)
    else:
        slot_index = jnp.arange(1, cap + 1, dtype=sizes_b.dtype)
        required_sizes = jnp.max(jnp.where(patterns, slot_index, 0), axis=-1)

    evals = eval_coalition(subsets)
    lead_shape = (subsets.shape[0], *(1,) * len(target_batch))
    pattern_sizes_b = pattern_sizes.reshape(lead_shape)
    required_sizes_b = required_sizes.reshape(lead_shape)
    valid = in_bound_b[None, ...] & (required_sizes_b <= sizes_b[None, ...])
    parity = ((sizes_b[None, ...] - pattern_sizes_b) & 1) == 0

    signs = jnp.where(parity, jnp.int8(1), jnp.int8(-1))
    signed_evals = jf.jax_multiply(evals, signs)
    zero = jf.jax_zeros_like(signed_evals, shape=())
    signed = jf.jax_where(valid, signed_evals, zero)
    return cast("Shaped[V, '...']", jf.jax_sum(signed, axis=0))


@register_transform(MoebiusBasis, CoalitionBasis)
def _moebius_to_coalition[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_moebius: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    coalitions: Bool[jax.Array, "..."],
    *,
    src_basis: MoebiusBasis,
    dst_basis: CoalitionBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Evaluate coalition values ``v(S) = sum_{T <= S, |T| <= bound} m(T)``."""
    del src_basis, dst_basis, max_order
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001 - internal static bound hook
    effective_bound = n_players if bound is None else min(bound, n_players)
    sizes = jnp.sum(coalitions, axis=-1)
    target_batch = jnp.broadcast_shapes(game.shape, coalitions.shape[:-1])

    if not isinstance(sizes, Tracer):
        if sizes.size == 0 or 0 in target_batch:
            empty_vals = eval_moebius(jnp.zeros((*target_batch, n_players), dtype=bool))
            return cast(
                "Shaped[V, '...']", jf.jax_sum(jf.jax_expand_dims(empty_vals, axis=0), axis=0)
            )
        cap = int(jnp.max(sizes))
    else:
        cap = n_players
    order_cap = min(effective_bound, cap)

    coalitions_b = jnp.broadcast_to(coalitions, (*target_batch, n_players))
    sizes_b = jnp.broadcast_to(sizes, target_batch)
    patterns = subset_patterns(cap, 0, order_cap)
    subsets = powerset(coalitions_b, cap, 0, order_cap)
    if cap == 0:
        required_sizes = jnp.zeros((1,), dtype=sizes_b.dtype)
    else:
        slot_index = jnp.arange(1, cap + 1, dtype=sizes_b.dtype)
        required_sizes = jnp.max(jnp.where(patterns, slot_index, 0), axis=-1)

    m_vals = eval_moebius(subsets)
    lead_shape = (subsets.shape[0], *(1,) * len(target_batch))
    required_sizes_b = required_sizes.reshape(lead_shape)
    valid = required_sizes_b <= sizes_b[None, ...]
    zero = jf.jax_zeros_like(m_vals, shape=())
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_where(valid, m_vals, zero), axis=0))


@register_transform(CoalitionBasis, FourierBasis)
def _coalition_to_fourier[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_coalition: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: CoalitionBasis,
    dst_basis: FourierBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Compute Fourier coefficients ``f(T) = 2**-n * sum_S (-1)**|T & S| v(S)``."""
    del src_basis, dst_basis, max_order
    n_players = game.n_players
    target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1])
    n_coalitions = 1 << n_players
    all_coalitions = subset_patterns(n_players)
    evals = eval_coalition(all_coalitions.reshape(n_coalitions, *(1,) * game.ndim, n_players))
    evals_b = _align_leading_axis(evals, target_batch)
    coalitions_b = all_coalitions.reshape(n_coalitions, *(1,) * (interactions.ndim - 1), n_players)
    parity = jnp.sum(coalitions_b & interactions[None, ...], axis=-1)
    signs = _align_leading_axis(
        jnp.where((parity & 1) == 0, jnp.int8(1), jnp.int8(-1)), target_batch
    )
    total = jf.jax_sum(jf.jax_multiply(evals_b, signs), axis=0)
    return cast("Shaped[V, '...']", _scale_by_pow2(total, -n_players))


@register_transform(FourierBasis, CoalitionBasis)
def _fourier_to_coalition[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_fourier: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    coalitions: Bool[jax.Array, "..."],
    *,
    src_basis: FourierBasis,
    dst_basis: CoalitionBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Evaluate coalition values ``v(S) = sum_{|T| <= bound} (-1)**|T & S| f(T)``."""
    del src_basis, dst_basis, max_order
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = n_players if bound is None else min(bound, n_players)
    target_batch = jnp.broadcast_shapes(game.shape, coalitions.shape[:-1])
    all_t = subset_patterns(n_players, 0, effective_bound)
    n_sets = all_t.shape[0]
    f_vals = eval_fourier(all_t.reshape(n_sets, *(1,) * game.ndim, n_players))
    f_vals_b = _align_leading_axis(f_vals, target_batch)
    all_t_b = all_t.reshape(n_sets, *(1,) * (coalitions.ndim - 1), n_players)
    parity = jnp.sum(all_t_b & coalitions[None, ...], axis=-1)
    signs = _align_leading_axis(
        jnp.where((parity & 1) == 0, jnp.int8(1), jnp.int8(-1)), target_batch
    )
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(f_vals_b, signs), axis=0))


@register_transform(MoebiusBasis, FourierBasis)
def _moebius_to_fourier[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_moebius: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: MoebiusBasis,
    dst_basis: FourierBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Compute Fourier coefficients ``f(T) = (-1)**|T| sum_{U >= T, |U| <= bound} 2**- |U| m(U)``."""
    del src_basis, dst_basis, max_order
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = n_players if bound is None else min(bound, n_players)
    target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1])
    all_u = subset_patterns(n_players, 0, effective_bound)
    n_sets = all_u.shape[0]
    m_vals = eval_moebius(all_u.reshape(n_sets, *(1,) * game.ndim, n_players))
    u_sizes = jnp.sum(all_u, axis=-1).reshape(n_sets, *(1,) * game.ndim)
    scaled = _scale_by_pow2(m_vals, -u_sizes)
    scaled_b = _align_leading_axis(scaled, target_batch)
    all_u_b = all_u.reshape(n_sets, *(1,) * (interactions.ndim - 1), n_players)
    contains = ~jnp.any(interactions[None, ...] & ~all_u_b, axis=-1)
    contains_b = _align_leading_axis(contains, target_batch)
    zero = jf.jax_zeros_like(scaled_b, shape=())
    total = jf.jax_sum(jf.jax_where(contains_b, scaled_b, zero), axis=0)
    t_sizes = jnp.broadcast_to(jnp.sum(interactions, axis=-1), target_batch)
    return cast("Shaped[V, '...']", jf.jax_where((t_sizes & 1) == 0, total, jf.jax_negative(total)))


@register_transform(FourierBasis, MoebiusBasis)
def _fourier_to_moebius[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_fourier: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: FourierBasis,
    dst_basis: MoebiusBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Compute Möbius coefficients ``m(U) = (-2)**|U| sum_{T >= U, |T| <= bound} f(T)``."""
    del src_basis, dst_basis, max_order
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = n_players if bound is None else min(bound, n_players)
    target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1])
    all_t = subset_patterns(n_players, 0, effective_bound)
    n_sets = all_t.shape[0]
    f_vals = eval_fourier(all_t.reshape(n_sets, *(1,) * game.ndim, n_players))
    f_vals_b = _align_leading_axis(f_vals, target_batch)
    all_t_b = all_t.reshape(n_sets, *(1,) * (interactions.ndim - 1), n_players)
    sizes = jnp.sum(interactions, axis=-1)
    in_bound = sizes <= effective_bound
    safe_sizes = jnp.broadcast_to(jnp.where(in_bound, sizes, 0), target_batch)
    contains = (~jnp.any(interactions[None, ...] & ~all_t_b, axis=-1)) & in_bound[None, ...]
    contains_b = _align_leading_axis(contains, target_batch)
    zero = jf.jax_zeros_like(f_vals_b, shape=())
    total = jf.jax_sum(jf.jax_where(contains_b, f_vals_b, zero), axis=0)
    scaled = _scale_by_pow2(total, safe_sizes)
    return cast(
        "Shaped[V, '...']", jf.jax_where((safe_sizes & 1) == 0, scaled, jf.jax_negative(scaled))
    )


# --- Weighted Banzhaf pointwise transforms ---


@register_transform(CoalitionBasis, WeightedBanzhafBasis)
def _coalition_to_wb[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_coalition: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: CoalitionBasis,
    dst_basis: WeightedBanzhafBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Compute Weighted Banzhaf coordinates via discrete-derivative expectation under ``mu_p``."""
    del src_basis, max_order
    n_players = game.n_players
    target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1], dst_basis.shape)
    n_coalitions = 1 << n_players
    all_s = subset_patterns(n_players)
    evals = eval_coalition(all_s.reshape(n_coalitions, *(1,) * game.ndim, n_players))
    evals_b = _align_leading_axis(evals, target_batch)

    (p_raw,) = dst_basis.weight_parameters
    compute_dtype = weight_precision(p_raw)
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(evals, p_raw))
    p_b = _broadcast_basis_array(p_raw.astype(compute_dtype), target_batch)

    all_s_b = all_s.reshape(n_coalitions, *(1,) * (interactions.ndim - 1), n_players)
    order = jnp.sum(interactions, axis=-1)[None, ...]
    overlap = jnp.sum(all_s_b & interactions[None, ...], axis=-1)
    outside = jnp.sum(all_s_b, axis=-1) - overlap
    missing_out = n_players - order - outside
    order_b = _align_leading_axis(order, target_batch)
    overlap_b = _align_leading_axis(overlap, target_batch)
    outside_b = _align_leading_axis(outside, target_batch)
    missing_b = _align_leading_axis(missing_out, target_batch)

    signs = jnp.where(((order_b - overlap_b) & 1) == 0, jnp.int8(1), jnp.int8(-1))
    weights = (
        signs.astype(compute_dtype) * _safe_pow(p_b, outside_b) * _safe_pow(1 - p_b, missing_b)
    )
    return cast(
        "Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(evals_b, weights.astype(out_dtype)), axis=0)
    )


@register_transform(WeightedBanzhafBasis, CoalitionBasis)
def _wb_to_coalition[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_wb: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    coalitions: Bool[jax.Array, "..."],
    *,
    src_basis: WeightedBanzhafBasis,
    dst_basis: CoalitionBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Evaluate coalition values ``v(S) = sum_{|T| <= bound} phi_p(T) prod_{i in T} (x_i - p)``."""
    del dst_basis, max_order
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = n_players if bound is None else min(bound, n_players)
    target_batch = jnp.broadcast_shapes(game.shape, coalitions.shape[:-1], src_basis.shape)
    all_t = subset_patterns(n_players, 0, effective_bound)
    n_sets = all_t.shape[0]
    wb_vals = eval_wb(all_t.reshape(n_sets, *(1,) * game.ndim, n_players))
    wb_vals_b = _align_leading_axis(wb_vals, target_batch)

    (p_raw,) = src_basis.weight_parameters
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(wb_vals, p_raw))
    b_vals = src_basis.basis_value(all_t, coalitions)  # (*batch, n_sets)
    b_vals_lead = jnp.moveaxis(b_vals, -1, 0)
    b_vals_b = _align_leading_axis(b_vals_lead, target_batch).astype(out_dtype)
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(wb_vals_b, b_vals_b), axis=0))


@register_transform(MoebiusBasis, WeightedBanzhafBasis)
def _moebius_to_wb[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_moebius: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: MoebiusBasis,
    dst_basis: WeightedBanzhafBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Compute Weighted Banzhaf coordinates ``phi_p(T) = sum_{U >= T} p**|U - T| m(U)``."""
    del src_basis, max_order
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = n_players if bound is None else min(bound, n_players)
    target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1], dst_basis.shape)
    all_u = subset_patterns(n_players, 0, effective_bound)
    n_sets = all_u.shape[0]
    m_vals = eval_moebius(all_u.reshape(n_sets, *(1,) * game.ndim, n_players))
    m_vals_b = _align_leading_axis(m_vals, target_batch)

    (p_raw,) = dst_basis.weight_parameters
    compute_dtype = weight_precision(p_raw)
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(m_vals, p_raw))
    p_b = _broadcast_basis_array(p_raw.astype(compute_dtype), target_batch)

    all_u_b = all_u.reshape(n_sets, *(1,) * (interactions.ndim - 1), n_players)
    contains = ~jnp.any(interactions[None, ...] & ~all_u_b, axis=-1)
    contains_b = _align_leading_axis(contains, target_batch)
    diff = jnp.sum(all_u_b, axis=-1) - jnp.sum(interactions[None, ...], axis=-1)
    diff_b = jnp.where(contains_b, _align_leading_axis(diff, target_batch), 0)
    weights = jnp.where(contains_b, _safe_pow(p_b, diff_b), jnp.zeros((), dtype=compute_dtype))
    return cast(
        "Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(m_vals_b, weights.astype(out_dtype)), axis=0)
    )


@register_transform(WeightedBanzhafBasis, MoebiusBasis)
def _wb_to_moebius[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_wb: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: WeightedBanzhafBasis,
    dst_basis: MoebiusBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Compute Möbius coordinates ``m(U) = sum_{T >= U} (-p)**|T - U| phi_p(T)``."""
    del dst_basis, max_order
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = n_players if bound is None else min(bound, n_players)
    target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1], src_basis.shape)
    all_t = subset_patterns(n_players, 0, effective_bound)
    n_sets = all_t.shape[0]
    wb_vals = eval_wb(all_t.reshape(n_sets, *(1,) * game.ndim, n_players))
    wb_vals_b = _align_leading_axis(wb_vals, target_batch)

    (p_raw,) = src_basis.weight_parameters
    compute_dtype = weight_precision(p_raw)
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(wb_vals, p_raw))
    neg_p_b = _broadcast_basis_array(-p_raw.astype(compute_dtype), target_batch)

    all_t_b = all_t.reshape(n_sets, *(1,) * (interactions.ndim - 1), n_players)
    contains = ~jnp.any(interactions[None, ...] & ~all_t_b, axis=-1)
    contains_b = _align_leading_axis(contains, target_batch)
    diff = jnp.sum(all_t_b, axis=-1) - jnp.sum(interactions[None, ...], axis=-1)
    diff_b = jnp.where(contains_b, _align_leading_axis(diff, target_batch), 0)
    weights = jnp.where(contains_b, _safe_pow(neg_p_b, diff_b), jnp.zeros((), dtype=compute_dtype))
    return cast(
        "Shaped[V, '...']",
        jf.jax_sum(jf.jax_multiply(wb_vals_b, weights.astype(out_dtype)), axis=0),
    )


# --- Beta / Bernoulli pointwise transforms ---


def _beta_derivative_weights(
    basis: _BetaFamilyBasis,
    outside: jax.Array,
    order: jax.Array,
    *,
    n_players: int,
    compute_dtype: jnp.dtype,
    target_batch: tuple[int, ...],
) -> jax.Array:
    """Compute Alpha-Beta (or Bernoulli/SII) discrete-derivative weights."""
    if isinstance(basis, BernoulliBasis):
        denom = (n_players - order + 1) * jsp.special.comb(n_players - order, outside)
        return jnp.reciprocal(denom.astype(compute_dtype))
    alpha_raw, beta_raw = basis.weight_parameters
    alpha = _broadcast_basis_array(alpha_raw.astype(compute_dtype), target_batch)
    beta = _broadcast_basis_array(beta_raw.astype(compute_dtype), target_batch)
    return jnp.exp(
        jsp.special.betaln(outside + beta, n_players - outside - order + alpha)
        - jsp.special.betaln(alpha, beta)
    )


@register_transform(CoalitionBasis, _BetaFamilyBasis)
def _coalition_to_beta[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_coalition: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: CoalitionBasis,
    dst_basis: _BetaFamilyBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Compute Alpha-Beta / Bernoulli (SII) coordinates via discrete derivatives."""
    del src_basis, max_order
    n_players = game.n_players
    target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1], dst_basis.shape)
    n_coalitions = 1 << n_players
    all_s = subset_patterns(n_players)
    evals = eval_coalition(all_s.reshape(n_coalitions, *(1,) * game.ndim, n_players))
    evals_b = _align_leading_axis(evals, target_batch)

    params = dst_basis.weight_parameters
    compute_dtype = weight_precision(*params)
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(evals, *params))

    all_s_b = all_s.reshape(n_coalitions, *(1,) * (interactions.ndim - 1), n_players)
    order = jnp.sum(interactions, axis=-1)[None, ...]
    overlap = jnp.sum(all_s_b & interactions[None, ...], axis=-1)
    outside = jnp.sum(all_s_b, axis=-1) - overlap
    order_b = _align_leading_axis(order, target_batch)
    overlap_b = _align_leading_axis(overlap, target_batch)
    outside_b = _align_leading_axis(outside, target_batch)

    signs = jnp.where(((order_b - overlap_b) & 1) == 0, jnp.int8(1), jnp.int8(-1))
    w = _beta_derivative_weights(
        dst_basis,
        outside_b,
        order_b,
        n_players=n_players,
        compute_dtype=compute_dtype,
        target_batch=target_batch,
    )
    weights = (signs.astype(compute_dtype) * w).astype(out_dtype)
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(evals_b, weights), axis=0))


@register_transform(_BetaFamilyBasis, CoalitionBasis)
def _beta_to_coalition[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_beta: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    coalitions: Bool[jax.Array, "..."],
    *,
    src_basis: _BetaFamilyBasis,
    dst_basis: CoalitionBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Evaluate coalition values ``v(S) = sum_{|T| <= bound} c_T b^{alpha, beta}_T(S)``."""
    del dst_basis, max_order
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = n_players if bound is None else min(bound, n_players)
    target_batch = jnp.broadcast_shapes(game.shape, coalitions.shape[:-1], src_basis.shape)
    all_t = subset_patterns(n_players, 0, effective_bound)
    n_sets = all_t.shape[0]
    beta_vals = eval_beta(all_t.reshape(n_sets, *(1,) * game.ndim, n_players))
    beta_vals_b = _align_leading_axis(beta_vals, target_batch)

    out_dtype = _weight_cast_dtype(resolve_weight_dtype(beta_vals, *src_basis.weight_parameters))
    b_vals = src_basis.basis_value(all_t, coalitions)
    b_vals_lead = jnp.moveaxis(b_vals, -1, 0)
    b_vals_b = _align_leading_axis(b_vals_lead, target_batch).astype(out_dtype)
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(beta_vals_b, b_vals_b), axis=0))


def _gather_moment_table(
    table: jax.Array,
    diff: jax.Array,
    target_batch: tuple[int, ...],
) -> jax.Array:
    """Gather ``table[..., diff]`` where ``table`` has shape ``(*basis_batch, L)`` and ``diff`` is ``(K, *target_batch)``."""
    n_lead = diff.shape[0]
    table_b = jnp.broadcast_to(table, (*target_batch, table.shape[-1]))
    table_lead = jnp.broadcast_to(table_b[None, ...], (n_lead, *target_batch, table.shape[-1]))
    return jnp.take_along_axis(table_lead, diff[..., None], axis=-1)[..., 0]


@register_transform(MoebiusBasis, _BetaFamilyBasis)
def _moebius_to_beta[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_moebius: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: MoebiusBasis,
    dst_basis: _BetaFamilyBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Compute Alpha-Beta / Bernoulli coordinates ``I(T) = sum_{U >= T} mu_{|U - T|} m(U)``."""
    del src_basis, max_order
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = n_players if bound is None else min(bound, n_players)
    target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1], dst_basis.shape)
    all_u = subset_patterns(n_players, 0, effective_bound)
    n_sets = all_u.shape[0]
    m_vals = eval_moebius(all_u.reshape(n_sets, *(1,) * game.ndim, n_players))
    m_vals_b = _align_leading_axis(m_vals, target_batch)

    params = dst_basis.weight_parameters
    compute_dtype = weight_precision(*params)
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(m_vals, *params))
    mu = dst_basis.moments(effective_bound, compute_dtype)

    all_u_b = all_u.reshape(n_sets, *(1,) * (interactions.ndim - 1), n_players)
    contains = ~jnp.any(interactions[None, ...] & ~all_u_b, axis=-1)
    contains_b = _align_leading_axis(contains, target_batch)
    diff = jnp.sum(all_u_b, axis=-1) - jnp.sum(interactions[None, ...], axis=-1)
    diff_b = jnp.where(contains_b, _align_leading_axis(diff, target_batch), 0)
    gathered = _gather_moment_table(mu, diff_b, target_batch)
    weights = jnp.where(contains_b, gathered, jnp.zeros((), dtype=compute_dtype)).astype(out_dtype)
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(m_vals_b, weights), axis=0))


@register_transform(_BetaFamilyBasis, MoebiusBasis)
def _beta_to_moebius[P, V: JaxValue](
    game: "FinitePlayerGame[P, V]",
    eval_beta: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: _BetaFamilyBasis,
    dst_basis: MoebiusBasis,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Compute Möbius coordinates ``m(U) = sum_{T >= U} d_{|T - U|} I(T)`` (k-SII for Bernoulli)."""
    del dst_basis, max_order
    n_players = game.n_players
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = n_players if bound is None else min(bound, n_players)
    target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1], src_basis.shape)
    all_t = subset_patterns(n_players, 0, effective_bound)
    n_sets = all_t.shape[0]
    beta_vals = eval_beta(all_t.reshape(n_sets, *(1,) * game.ndim, n_players))
    beta_vals_b = _align_leading_axis(beta_vals, target_batch)

    params = src_basis.weight_parameters
    compute_dtype = weight_precision(*params)
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(beta_vals, *params))
    inv_mu = src_basis.inverse_moments(effective_bound, compute_dtype)

    all_t_b = all_t.reshape(n_sets, *(1,) * (interactions.ndim - 1), n_players)
    contains = ~jnp.any(interactions[None, ...] & ~all_t_b, axis=-1)
    contains_b = _align_leading_axis(contains, target_batch)
    diff = jnp.sum(all_t_b, axis=-1) - jnp.sum(interactions[None, ...], axis=-1)
    diff_b = jnp.where(contains_b, _align_leading_axis(diff, target_batch), 0)
    gathered = _gather_moment_table(inv_mu, diff_b, target_batch)
    weights = jnp.where(contains_b, gathered, jnp.zeros((), dtype=compute_dtype)).astype(out_dtype)
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(beta_vals_b, weights), axis=0))


# =============================================================================
# Sparse O(nnz) transforms
# =============================================================================


@register_sparse_transform(FinitePlayerBasis, CoalitionBasis)
def _sparse_any_to_coalition[P, V: JaxValue](
    game: "SparseGame[P, V, Any]",
    coalitions: Bool[jax.Array, "..."],
    *,
    src_basis: FinitePlayerBasis,
    dst_basis: CoalitionBasis,
) -> Shaped[V, "..."]:
    """Universal ``O(nnz)`` coalition evaluator ``v(S) = sum_t c_t b_{T_t}(S)`` for any sparse game."""
    del dst_basis
    b_vals = src_basis.basis_value(game.interactions, coalitions)
    params = src_basis.weight_parameters
    if src_basis.requires_inexact or params:
        out_dtype = _weight_cast_dtype(resolve_weight_dtype(game.values, *params))
        b_vals = b_vals.astype(out_dtype)
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(game.values, b_vals), axis=-1))


@register_sparse_transform(MoebiusBasis, CoalitionBasis)
def _sparse_moebius_to_coalition[P, V: JaxValue](
    game: "SparseGame[P, V, Any]",
    coalitions: Bool[jax.Array, "..."],
    *,
    src_basis: MoebiusBasis,
    dst_basis: CoalitionBasis,
) -> Shaped[V, "..."]:
    """Sum stored Möbius coefficients for every listed interaction ``T <= S``."""
    del src_basis, dst_basis
    contains = ~jnp.any(game.interactions & ~coalitions[..., None, :], axis=-1)
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(game.values, contains), axis=-1))


@register_sparse_transform(FourierBasis, CoalitionBasis)
def _sparse_fourier_to_coalition[P, V: JaxValue](
    game: "SparseGame[P, V, Any]",
    coalitions: Bool[jax.Array, "..."],
    *,
    src_basis: FourierBasis,
    dst_basis: CoalitionBasis,
) -> Shaped[V, "..."]:
    """Sum stored Fourier coefficients weighted by ``(-1)**|T & S|``."""
    del src_basis, dst_basis
    parity = jnp.sum(game.interactions & coalitions[..., None, :], axis=-1)
    signs = jnp.where((parity & 1) == 0, 1, -1)
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(game.values, signs), axis=-1))


@register_sparse_transform(MoebiusBasis, FourierBasis)
def _sparse_moebius_to_fourier[P, V: JaxValue](
    game: "SparseGame[P, V, Any]",
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: MoebiusBasis,
    dst_basis: FourierBasis,
) -> Shaped[V, "..."]:
    """Compute Fourier coefficients directly from stored Möbius terms in ``O(nnz)``."""
    del src_basis, dst_basis
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = game.n_players if bound is None else min(bound, game.n_players)
    values = game.values
    stored = game.interactions
    target_batch = jnp.broadcast_shapes(
        values.shape[:-1], stored.shape[:-2], interactions.shape[:-1]
    )
    n_interactions = values.shape[-1]
    u_sizes = jnp.sum(stored, axis=-1)
    values_b = jf.jax_broadcast_to(values, (*target_batch, n_interactions))
    u_sizes_b = jnp.broadcast_to(u_sizes, (*target_batch, n_interactions))
    scaled_values = _scale_by_pow2(values_b, -u_sizes_b)

    t_sizes = jnp.sum(interactions, axis=-1)
    in_bound = t_sizes <= effective_bound
    contains = (~jnp.any(interactions[..., None, :] & ~stored, axis=-1)) & in_bound[..., None]
    contains_b = jnp.broadcast_to(contains, (*target_batch, n_interactions))
    zero = jf.jax_zeros_like(scaled_values, shape=())
    total = jf.jax_sum(jf.jax_where(contains_b, scaled_values, zero), axis=-1)
    t_sizes_b = jnp.broadcast_to(t_sizes, target_batch)
    return cast(
        "Shaped[V, '...']", jf.jax_where((t_sizes_b & 1) == 0, total, jf.jax_negative(total))
    )


@register_sparse_transform(FourierBasis, MoebiusBasis)
def _sparse_fourier_to_moebius[P, V: JaxValue](
    game: "SparseGame[P, V, Any]",
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: FourierBasis,
    dst_basis: MoebiusBasis,
) -> Shaped[V, "..."]:
    """Compute Möbius coefficients directly from stored Fourier terms in ``O(nnz)``."""
    del src_basis, dst_basis
    bound = game._known_additivity()  # noqa: SLF001
    effective_bound = game.n_players if bound is None else min(bound, game.n_players)
    values = game.values
    stored = game.interactions
    target_batch = jnp.broadcast_shapes(
        values.shape[:-1], stored.shape[:-2], interactions.shape[:-1]
    )
    n_interactions = values.shape[-1]
    sizes = jnp.sum(interactions, axis=-1)
    in_bound = sizes <= effective_bound
    safe_sizes = jnp.where(in_bound, sizes, 0)
    contains = (~jnp.any(interactions[..., None, :] & ~stored, axis=-1)) & in_bound[..., None]
    contains_b = jnp.broadcast_to(contains, (*target_batch, n_interactions))
    values_b = jf.jax_broadcast_to(values, (*target_batch, n_interactions))
    zero = jf.jax_zeros_like(values, shape=())
    total = jf.jax_sum(jf.jax_where(contains_b, values_b, zero), axis=-1)
    safe_sizes_b = jnp.broadcast_to(safe_sizes, target_batch)
    scaled = _scale_by_pow2(total, safe_sizes_b)
    return cast(
        "Shaped[V, '...']", jf.jax_where((safe_sizes_b & 1) == 0, scaled, jf.jax_negative(scaled))
    )


@register_sparse_transform(WeightedBanzhafBasis, MoebiusBasis)
def _sparse_wb_to_moebius[P, V: JaxValue](
    game: "SparseGame[P, V, Any]",
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: WeightedBanzhafBasis,
    dst_basis: MoebiusBasis,
) -> Shaped[V, "..."]:
    """Compute Möbius (``FBII_p``) coefficients directly from sparse Weighted Banzhaf terms in ``O(nnz)``."""
    del dst_basis
    values = game.values
    stored = game.interactions
    target_batch = jnp.broadcast_shapes(
        values.shape[:-1], stored.shape[:-2], interactions.shape[:-1], src_basis.shape
    )
    n_interactions = values.shape[-1]
    (p_raw,) = src_basis.weight_parameters
    compute_dtype = weight_precision(p_raw)
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(values, p_raw))
    neg_p = jnp.broadcast_to(-p_raw.astype(compute_dtype), target_batch)[..., None]

    contains = ~jnp.any(interactions[..., None, :] & ~stored, axis=-1)
    contains_b = jnp.broadcast_to(contains, (*target_batch, n_interactions))
    diff = jnp.sum(stored, axis=-1) - jnp.sum(interactions, axis=-1)[..., None]
    diff_b = jnp.where(contains_b, jnp.broadcast_to(diff, (*target_batch, n_interactions)), 0)
    weights = jnp.where(contains_b, _safe_pow(neg_p, diff_b), jnp.zeros((), dtype=compute_dtype))
    values_b = jf.jax_broadcast_to(values, (*target_batch, n_interactions))
    return cast(
        "Shaped[V, '...']",
        jf.jax_sum(jf.jax_multiply(values_b, weights.astype(out_dtype)), axis=-1),
    )


@register_sparse_transform(MoebiusBasis, WeightedBanzhafBasis)
def _sparse_moebius_to_wb[P, V: JaxValue](
    game: "SparseGame[P, V, Any]",
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: MoebiusBasis,
    dst_basis: WeightedBanzhafBasis,
) -> Shaped[V, "..."]:
    """Compute Weighted Banzhaf coefficients directly from sparse Möbius terms in ``O(nnz)``."""
    del src_basis
    values = game.values
    stored = game.interactions
    target_batch = jnp.broadcast_shapes(
        values.shape[:-1], stored.shape[:-2], interactions.shape[:-1], dst_basis.shape
    )
    n_interactions = values.shape[-1]
    (p_raw,) = dst_basis.weight_parameters
    compute_dtype = weight_precision(p_raw)
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(values, p_raw))
    p = jnp.broadcast_to(p_raw.astype(compute_dtype), target_batch)[..., None]

    contains = ~jnp.any(interactions[..., None, :] & ~stored, axis=-1)
    contains_b = jnp.broadcast_to(contains, (*target_batch, n_interactions))
    diff = jnp.sum(stored, axis=-1) - jnp.sum(interactions, axis=-1)[..., None]
    diff_b = jnp.where(contains_b, jnp.broadcast_to(diff, (*target_batch, n_interactions)), 0)
    weights = jnp.where(contains_b, _safe_pow(p, diff_b), jnp.zeros((), dtype=compute_dtype))
    values_b = jf.jax_broadcast_to(values, (*target_batch, n_interactions))
    return cast(
        "Shaped[V, '...']",
        jf.jax_sum(jf.jax_multiply(values_b, weights.astype(out_dtype)), axis=-1),
    )


@register_sparse_transform(_BetaFamilyBasis, MoebiusBasis)
def _sparse_beta_to_moebius[P, V: JaxValue](
    game: "SparseGame[P, V, Any]",
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: _BetaFamilyBasis,
    dst_basis: MoebiusBasis,
) -> Shaped[V, "..."]:
    """Compute Möbius (``k-SII`` for Bernoulli) coefficients directly from sparse Beta terms in ``O(nnz)``."""
    del dst_basis
    values = game.values
    stored = game.interactions
    target_batch = jnp.broadcast_shapes(
        values.shape[:-1], stored.shape[:-2], interactions.shape[:-1], src_basis.shape
    )
    n_interactions = values.shape[-1]
    bound = game._known_additivity()  # noqa: SLF001
    max_order = game.n_players if bound is None else min(bound, game.n_players)
    params = src_basis.weight_parameters
    compute_dtype = weight_precision(*params)
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(values, *params))
    inv_mu = src_basis.inverse_moments(max_order, compute_dtype)

    contains = ~jnp.any(interactions[..., None, :] & ~stored, axis=-1)
    contains_b = jnp.broadcast_to(contains, (*target_batch, n_interactions))
    diff = jnp.sum(stored, axis=-1) - jnp.sum(interactions, axis=-1)[..., None]
    diff_b = jnp.where(contains_b, jnp.broadcast_to(diff, (*target_batch, n_interactions)), 0)
    inv_mu_b = jnp.broadcast_to(inv_mu, (*target_batch, max_order + 1))
    gathered = jnp.take_along_axis(inv_mu_b, diff_b, axis=-1)
    weights = jnp.where(contains_b, gathered, jnp.zeros((), dtype=compute_dtype)).astype(out_dtype)
    values_b = jf.jax_broadcast_to(values, (*target_batch, n_interactions))
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(values_b, weights), axis=-1))


@register_sparse_transform(MoebiusBasis, _BetaFamilyBasis)
def _sparse_moebius_to_beta[P, V: JaxValue](
    game: "SparseGame[P, V, Any]",
    interactions: Bool[jax.Array, "..."],
    *,
    src_basis: MoebiusBasis,
    dst_basis: _BetaFamilyBasis,
) -> Shaped[V, "..."]:
    """Compute Alpha-Beta / Bernoulli coefficients directly from sparse Möbius terms in ``O(nnz)``."""
    del src_basis
    values = game.values
    stored = game.interactions
    target_batch = jnp.broadcast_shapes(
        values.shape[:-1], stored.shape[:-2], interactions.shape[:-1], dst_basis.shape
    )
    n_interactions = values.shape[-1]
    bound = game._known_additivity()  # noqa: SLF001
    max_order = game.n_players if bound is None else min(bound, game.n_players)
    params = dst_basis.weight_parameters
    compute_dtype = weight_precision(*params)
    out_dtype = _weight_cast_dtype(resolve_weight_dtype(values, *params))
    mu = dst_basis.moments(max_order, compute_dtype)

    contains = ~jnp.any(interactions[..., None, :] & ~stored, axis=-1)
    contains_b = jnp.broadcast_to(contains, (*target_batch, n_interactions))
    diff = jnp.sum(stored, axis=-1) - jnp.sum(interactions, axis=-1)[..., None]
    diff_b = jnp.where(contains_b, jnp.broadcast_to(diff, (*target_batch, n_interactions)), 0)
    mu_b = jnp.broadcast_to(mu, (*target_batch, max_order + 1))
    gathered = jnp.take_along_axis(mu_b, diff_b, axis=-1)
    weights = jnp.where(contains_b, gathered, jnp.zeros((), dtype=compute_dtype)).astype(out_dtype)
    values_b = jf.jax_broadcast_to(values, (*target_batch, n_interactions))
    return cast("Shaped[V, '...']", jf.jax_sum(jf.jax_multiply(values_b, weights), axis=-1))

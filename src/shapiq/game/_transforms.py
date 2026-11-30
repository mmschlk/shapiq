"""Shared scatter, dense-table, and sparse-lookup helpers for finite games."""

import math
from collections.abc import Callable, Collection
from typing import Any, cast

import jax
import jax.numpy as jnp
from flextype import CastUnavailable
from jaxtyping import Bool, Float
from ndlike import jax_functions as jf
from ndlike.jax_like import JaxLike
from ndlike.protected_axis.jax import JaxAxisProtected

from shapiq.coalition.coalition import order_interactions, powerset, subset_patterns
from shapiq.typing import typechecked
from shapiq.value._dtype import value_spec
from shapiq.value.value import JaxValue

__all__ = [
    "_additive_to_coalition_values",
    "_check_dense_n_players",
    "_exact_match_lookup",
    "_moebius_contributions",
    "_order_interactions",
    "_require_dense_values",
    "_scatter_basis_coefficients",
    "_supports_dense_functions",
    "powerset",
    "subset_patterns",
]

_order_interactions = order_interactions


def _supports_dense_functions(
    values: object,
    required_functions: Collection[Callable[..., Any]],
) -> bool:
    """Return whether ``values`` permits every ``ndlike`` function in ``required_functions``."""
    if not required_functions or not isinstance(values, JaxAxisProtected):
        return True
    return frozenset(required_functions).issubset(type(values).permitted_functions)


def _require_dense_values(
    values: object,
    target_name: str = "DenseGame",
    *,
    require_scatter_add: bool = False,
    required_functions: Collection[Callable[..., Any]] = (),
) -> JaxValue:
    """Validate that stored values are a floating ``JaxValue`` compatible with dense storage."""
    spec = value_spec(values)
    if (
        not isinstance(values, (jax.Array, JaxLike))
        or spec is None
        or not jnp.issubdtype(spec.dtype, jnp.floating)
    ):
        msg = (
            f"{target_name} requires floating JaxValue values, got {type(values).__name__} "
            f"(dtype={getattr(values, 'dtype', None)})."
        )
        raise CastUnavailable(msg)
    if isinstance(values, JaxAxisProtected):
        if require_scatter_add and "add" not in type(values).permitted_at_methods:
            msg = (
                f"{target_name} scatter requires 'add' in {type(values).__name__}."
                "permitted_at_methods."
            )
            raise CastUnavailable(msg)
        if required_functions and not _supports_dense_functions(values, required_functions):
            missing = ", ".join(
                sorted(
                    getattr(fn, "__name__", repr(fn))
                    for fn in required_functions
                    if fn not in type(values).permitted_functions
                )
            )
            msg = f"{target_name} requires {{{missing}}} on {type(values).__name__}."
            raise CastUnavailable(msg)
    return values


def _check_dense_n_players(n_players: int) -> jnp.dtype:
    """Validate that ``2**n_players`` fits in JAX's enabled signed index/dimension width."""
    index_dtype = jnp.dtype(jnp.int64 if jax.config.x64_enabled else jnp.int32)
    # Both coalition indices (up to 2**n - 1) and axis length 2**n must fit in signed index_dtype.
    max_players = jnp.iinfo(index_dtype).bits - 2
    if n_players > max_players:
        msg = "Dense game indices exceed the enabled integer width."
        raise ValueError(msg)
    return index_dtype


@jax.jit(static_argnames=("n_players",))
def _scatter_basis_coefficients[V: JaxValue](
    values: Float[V, "*batch n_interactions"],
    interactions: Bool[jax.Array, "#*batch n_interactions {n_players}"],
    n_players: int,
) -> Float[V, "*batch n_coalitions"]:
    """Scatter basis coefficients into a dense ``(*batch, 2**n_players)`` accumulation table.

    Coalition indices follow little-endian bit order where bit ``j`` corresponds to local
    player ``j``. Duplicate interactions are summed via additive scatter in ``values.dtype``.
    Accumulation buffers use an explicit strong ``dtype=values.dtype`` so scattered dense
    tables match sparse evaluation's strong dtype semantics.
    """
    index_dtype = _check_dense_n_players(n_players)
    batch_shape = values.shape[:-1]
    n_interactions = values.shape[-1]
    target_dtype = values.dtype
    if n_players == 0:
        return cast(
            "Float[V, '*batch n_coalitions']",
            jf.jax_sum(values, axis=-1, keepdims=True, dtype=target_dtype),
        )
    n_coalitions = 1 << n_players
    if n_interactions == 0 or 0 in batch_shape:
        return cast(
            "Float[V, '*batch n_coalitions']",
            jf.jax_zeros_like(values, shape=(*batch_shape, n_coalitions), dtype=target_dtype),
        )

    weights = jnp.left_shift(
        jnp.asarray(1, dtype=index_dtype),
        jnp.arange(n_players, dtype=index_dtype),
    )
    indices = jnp.sum(interactions.astype(index_dtype) * weights, axis=-1, dtype=index_dtype)

    if math.prod(interactions.shape[:-2]) == 1:
        table = jf.jax_zeros_like(values, shape=(*batch_shape, n_coalitions), dtype=target_dtype)
        return cast(
            "Float[V, '*batch n_coalitions']",
            table.at[..., indices.reshape(n_interactions)].add(values),
        )

    batch_size = math.prod(batch_shape)
    batch_idx = jnp.arange(batch_size)[:, None]
    indices_flat = jnp.broadcast_to(indices, (*batch_shape, n_interactions)).reshape(
        batch_size, n_interactions
    )
    values_flat = jf.jax_reshape(values, (batch_size, n_interactions))
    table_flat = jf.jax_zeros_like(values, shape=(batch_size, n_coalitions), dtype=target_dtype)
    table_flat = table_flat.at[batch_idx, indices_flat].add(values_flat)
    return cast(
        "Float[V, '*batch n_coalitions']",
        jf.jax_reshape(table_flat, (*batch_shape, n_coalitions)),
    )


@jax.jit(static_argnames=("n_players",))
def _additive_to_coalition_values[V: JaxValue](
    empty: Float[V, "*batch"],
    contributions: Float[V, "*batch {n_players}"],
    n_players: int,
) -> Float[V, "*batch n_coalitions"]:
    """Build coalition values for a 1-additive game in ``O(2**n_players)`` operations."""
    table: JaxValue = jf.jax_expand_dims(empty, axis=-1)
    for player in range(n_players):
        table = jf.jax_concatenate(
            (table, jf.jax_add(table, contributions[..., player : player + 1])),
            axis=-1,
        )
    return cast("Float[V, '*batch n_coalitions']", table)


@jax.jit(static_argnames=("dtype",))
@typechecked
def _exact_match_lookup(
    values: Float[JaxValue, "#*batch n_interactions"],
    stored_interactions: Bool[jax.Array, "#*batch n_interactions n_players"],
    query_interactions: Bool[jax.Array, "#*batch n_players"],
    *,
    dtype: jnp.dtype | None = None,
) -> Float[JaxValue, "*batch"]:
    """Look up stored basis coefficients directly by exact set match, summing duplicates."""
    target_batch = jnp.broadcast_shapes(
        values.shape[:-1], stored_interactions.shape[:-2], query_interactions.shape[:-1]
    )
    n_interactions = values.shape[-1]
    matches = jnp.all(stored_interactions == query_interactions[..., None, :], axis=-1)
    matches_b = jnp.broadcast_to(matches, (*target_batch, n_interactions))
    values_b = jf.jax_broadcast_to(values, (*target_batch, n_interactions))
    zero = jf.jax_zeros_like(values, shape=())
    matched = jf.jax_where(matches_b, values_b, zero)
    if dtype is not None and matched.dtype != dtype:
        matched = (
            matched.astype(dtype)
            if isinstance(matched, jax.Array)
            else jf.jax_multiply(matched, jnp.ones((), dtype=dtype))
        )
    return jf.jax_sum(matched, axis=-1, dtype=dtype)


@jax.jit(static_argnames=("n_players", "dtype"))
@typechecked
def _moebius_contributions(
    values: Float[JaxValue, "*batch n_interactions"],
    stored_interactions: Bool[jax.Array, "#*batch n_interactions {n_players}"],
    n_players: int,
    *,
    dtype: jnp.dtype | None = None,
) -> Float[JaxValue, "*batch {n_players}"]:
    """Extract singleton Möbius coefficients in canonical player order directly from storage."""
    game_shape = values.shape[:-1]
    if n_players == 0:
        return jf.jax_zeros_like(values, shape=(*game_shape, 0))
    n_interactions = values.shape[-1]
    is_singleton = jnp.sum(stored_interactions, axis=-1) == 1
    mask = stored_interactions & is_singleton[..., None]
    mask_b = jnp.broadcast_to(mask, (*game_shape, n_interactions, n_players))
    values_b = jf.jax_expand_dims(jf.jax_broadcast_to(values, (*game_shape, n_interactions)), -1)
    zero = jf.jax_zeros_like(values, shape=())
    return jf.jax_sum(jf.jax_where(mask_b, values_b, zero), axis=-2, dtype=dtype)

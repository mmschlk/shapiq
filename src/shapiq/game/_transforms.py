"""Shared scatter, dense-table, and sparse-lookup helpers for finite games."""

import math

import jax
import jax.numpy as jnp
from flextype import CastUnavailable
from jaxtyping import Bool, Float
from ndlike import jax_functions as jf

from shapiq.coalition.coalition import order_interactions, powerset, subset_patterns
from shapiq.typing import typechecked
from shapiq.value.value import JaxValue

__all__ = [
    "_additive_to_coalition_values",
    "_check_dense_n_players",
    "_exact_match_lookup",
    "_moebius_contributions",
    "_order_interactions",
    "_require_dense_values",
    "_scatter_basis_coefficients",
    "powerset",
    "subset_patterns",
]

_order_interactions = order_interactions


def _require_dense_values(values: object, target_name: str = "DenseGame") -> jax.Array:
    """Validate that stored values are a floating ``jax.Array`` for a dense game."""
    if not isinstance(values, jax.Array) or not jnp.issubdtype(values.dtype, jnp.floating):
        msg = (
            f"{target_name} requires floating jax.Array values, got {type(values).__name__} "
            f"(dtype={getattr(values, 'dtype', None)})."
        )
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


def _scatter_basis_coefficients(
    values: Float[jax.Array, "*batch n_interactions"],
    interactions: Bool[jax.Array, "#*batch n_interactions {n_players}"],
    n_players: int,
) -> Float[jax.Array, "*batch n_coalitions"]:
    """Scatter basis coefficients into a dense ``(*batch, 2**n_players)`` accumulation table.

    Coalition indices follow little-endian bit order where bit ``j`` corresponds to local
    player ``j``. Duplicate interactions are summed via additive scatter in ``values.dtype``.
    """
    index_dtype = _check_dense_n_players(n_players)
    batch_shape = values.shape[:-1]
    n_interactions = values.shape[-1]
    if n_players == 0:
        return jnp.sum(values, axis=-1, keepdims=True, dtype=values.dtype)
    n_coalitions = 1 << n_players
    if n_interactions == 0 or 0 in batch_shape:
        return jnp.zeros((*batch_shape, n_coalitions), dtype=values.dtype)

    weights = jnp.left_shift(
        jnp.asarray(1, dtype=index_dtype),
        jnp.arange(n_players, dtype=index_dtype),
    )
    indices = jnp.sum(interactions.astype(index_dtype) * weights, axis=-1, dtype=index_dtype)

    if math.prod(interactions.shape[:-2]) == 1:
        table = jnp.zeros((*batch_shape, n_coalitions), dtype=values.dtype)
        return table.at[..., indices.reshape(n_interactions)].add(values)

    batch_size = math.prod(batch_shape)
    batch_idx = jnp.arange(batch_size)[:, None]
    indices_flat = jnp.broadcast_to(indices, (*batch_shape, n_interactions)).reshape(
        batch_size, n_interactions
    )
    values_flat = values.reshape(batch_size, n_interactions)
    table_flat = jnp.zeros((batch_size, n_coalitions), dtype=values.dtype)
    table_flat = table_flat.at[batch_idx, indices_flat].add(values_flat)
    return table_flat.reshape(*batch_shape, n_coalitions)


def _additive_to_coalition_values(
    empty: Float[jax.Array, "*batch"],
    contributions: Float[jax.Array, "*batch {n_players}"],
    n_players: int,
) -> Float[jax.Array, "*batch n_coalitions"]:
    """Build coalition values for a 1-additive game in ``O(2**n_players)`` operations."""
    table = empty[..., None]
    for player in range(n_players):
        table = jnp.concatenate((table, table + contributions[..., player : player + 1]), axis=-1)
    return table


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

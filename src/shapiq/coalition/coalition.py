"""Data structure for representing a coalition in a game."""

from itertools import combinations

import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Bool, UInt8

from shapiq.typing import typechecked

# These describe individual representations without binding dimension names.
# Operations relate batch shapes and membership/byte widths in their signatures.
BoolCoalition = Bool[Array, "... _"]
PackedBoolCoalition = UInt8[Array, "... _"]
type FiniteCoalition = BoolCoalition | PackedBoolCoalition
type Coalition = FiniteCoalition


@typechecked
def pack_bool_coalition(
    coalition: Bool[Array, "*batch n_players"],
) -> UInt8[Array, "*batch (n_players+7)//8"]:
    """Pack a boolean coalition into the smallest possible unsigned integer type."""
    return jnp.packbits(coalition, axis=-1, bitorder="little")


@typechecked
def unpack_bool_coalition(
    packed: UInt8[Array, "*batch ({n_players}+7)//8"], n_players: int
) -> Bool[Array, "*batch {n_players}"]:
    """Unpack a boolean coalition from the smallest possible unsigned integer type."""
    if not packed.size:
        # JAX unpackbits reshapes with -1, which fails for zero-sized batches.
        return jnp.zeros((*packed.shape[:-1], n_players), dtype=jnp.bool_)
    return jnp.unpackbits(packed, axis=-1, bitorder="little", count=n_players).astype(jnp.bool_)


def packed_is_empty(
    packed: UInt8[Array, "... bytes"],
    n_players: int,
) -> Bool[Array, "..."]:
    """Return whether each packed coalition is empty, ignoring unused padding bits."""
    if n_players == 0:
        return jnp.ones(packed.shape[:-1], dtype=jnp.bool_)
    rem = n_players % 8
    if rem != 0:
        mask = jnp.uint8((1 << rem) - 1)
        packed = packed.at[..., -1].set(packed[..., -1] & mask)
    return jnp.all(packed == 0, axis=-1)


@typechecked
def subset_patterns(
    size: int, min_size: int = 0, max_size: int | None = None
) -> Bool[Array, "n_subsets {size}"]:
    """Return the subsets of a set of size ``size`` with ``min_size <= |T| <= max_size``.

    Row ``i`` of the unfiltered powerset is the little-endian bit pattern of ``i``; filtering keeps
    that order. Built with NumPy so the size filter stays static under ``jax.jit``.
    """
    low = max(0, min_size)
    high = size if max_size is None else min(size, max_size)
    if low > high:
        return jnp.zeros((0, size), dtype=bool)
    if low == 0 and high == size:
        patterns = (np.arange(1 << size)[:, None] >> np.arange(size)) & 1  # (2**size, size)
        return jnp.asarray(patterns, dtype=bool)
    if size <= 16:
        patterns = (np.arange(1 << size)[:, None] >> np.arange(size)) & 1
        sizes = patterns.sum(axis=-1)
        return jnp.asarray(patterns[(sizes >= low) & (sizes <= high)], dtype=bool)
    combos = [combo for order in range(low, high + 1) for combo in combinations(range(size), order)]
    combos.sort(key=lambda combo: combo[::-1])
    rows = np.zeros((len(combos), size), dtype=bool)
    for row_index, combo in enumerate(combos):
        if combo:
            rows[row_index, combo] = True
    return jnp.asarray(rows, dtype=bool)


def order_interactions(n_players: int, order: int) -> Bool[Array, "n_interactions {n_players}"]:
    """Return all interactions of size ``order`` in little-endian bitmask order."""
    if order == 0:
        return jnp.zeros((1, n_players), dtype=jnp.bool_)
    if order == 1:
        return jnp.eye(n_players, dtype=jnp.bool_)
    if order > n_players:
        return jnp.zeros((0, n_players), dtype=jnp.bool_)
    if order == n_players:
        return jnp.ones((1, n_players), dtype=jnp.bool_)
    # Reverse-lexicographic sorting matches little-endian bitmask order.
    combos = sorted(combinations(range(n_players), order), key=lambda combo: combo[::-1])
    rows = np.zeros((len(combos), n_players), dtype=bool)
    for row_index, combo in enumerate(combos):
        rows[row_index, combo] = True
    return jnp.asarray(rows)


@typechecked
def powerset(
    coalition: Bool[Array, "*batch n_players"],
    order: int,
    min_size: int = 0,
    max_size: int | None = None,
) -> Bool[Array, "n_subsets *batch n_players"]:
    """Generate the subsets of coalitions of size ``order`` with ``min_size <= |T| <= max_size``."""
    patterns = subset_patterns(order, min_size, max_size)  # (n_subsets, order)
    rank = jnp.cumsum(coalition, axis=-1) - 1  # (*batch n_players)
    pattern_columns_of_rank = (
        rank[..., None, :] == jnp.arange(order)[:, None]
    )  # (*batch, order, n_players)
    onehot = coalition[..., None, :] & pattern_columns_of_rank  # (*batch, order, n_players)
    patterns = patterns.reshape(
        patterns.shape[0], *(1,) * (coalition.ndim - 1), order, 1
    )  # (n_subsets, *batch, order, 1)
    return jnp.any(onehot & patterns, axis=-2)  # (n_subsets, *batch, n_players)

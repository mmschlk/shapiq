"""Check fast exact subset transforms against the definition of discrete derivatives."""

from itertools import product

import numpy as np
import pytest

from shapiq.game_theory.exact import ExactComputer
from shapiq.utils import powerset


@pytest.mark.parametrize("n_players,order", [(0, 0), (1, 0), (1, 1), (5, 0), (5, 2), (5, 5)])
@pytest.mark.parametrize("index", ["Moebius", "Co-Moebius"])
@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.uint64])
def test_transform_matches_definition(n_players, order, index, dtype):
    """The fast transform matches independently enumerated finite differences."""
    rng = np.random.default_rng(42)
    if np.issubdtype(dtype, np.integer):
        table = rng.integers(0, 100, size=2**n_players).astype(dtype)
    else:
        table = rng.normal(size=2**n_players).astype(dtype)
    table[0] = 17
    table.setflags(write=False)
    players = tuple(range(n_players))
    bits = 1 << np.arange(n_players)

    def game(coalitions):
        values = table[coalitions @ bits]
        values.setflags(write=False)
        return values

    computer = ExactComputer(game, n_players=n_players)
    expected = {}
    for interaction in powerset(players, max_size=order):
        outside = set(players) - set(interaction) if index == "Co-Moebius" else set()
        coefficient = 0.0
        for subset in powerset(interaction):
            mask = sum(1 << i for i in outside.union(subset))
            coefficient += (-1) ** (len(interaction) - len(subset)) * float(table[mask])
        expected[interaction] = coefficient
    # InteractionValues uses the game's baseline for the empty interaction.
    expected[()] = float(table[0])

    original_values = computer.game_values.copy()
    for result in (
        computer(index, order),
        computer.base_interaction(index, order),
        computer.shapley_base_interaction(index, order),
    ):
        assert result.index == index
        assert result.max_order == order
        assert result.min_order == 0
        assert result.n_players == n_players
        assert result.estimated is False
        assert result.baseline_value == table[0]
        assert list(result.interaction_lookup) == list(expected)
        assert result.dict_values == pytest.approx(expected, abs=1e-10)
    np.testing.assert_array_equal(computer.game_values, original_values)


def test_moebius_reconstructs_game_and_caches_independently():
    """Full coefficients reconstruct every game value; partial calls do not pollute the cache."""
    n_players = 5
    calls = 0

    def game(coalitions):
        nonlocal calls
        calls += 1
        return 2.5 + coalitions @ np.arange(n_players) + 4 * np.prod(coalitions[:, :3], axis=1)

    computer = ExactComputer(game, n_players=n_players)
    partial = computer("Moebius", 1)
    assert partial.max_order == 1
    full = computer.moebius_transform
    assert full.max_order == n_players
    assert full[(0, 1, 2)] == pytest.approx(4.0)
    coalitions = np.array(list(product([False, True], repeat=n_players)))
    for coalition in coalitions:
        members = tuple(np.flatnonzero(coalition))
        reconstructed = sum(full[subset] for subset in powerset(members))
        assert reconstructed == pytest.approx(game(coalition[None, :])[0])
    calls -= len(coalitions)  # exclude the explicit reconstruction checks above
    partial.interactions[(0,)] = 999.0
    full.interactions[(0, 1, 2)] = 999.0
    cached = computer.moebius_transform
    cached.interactions[(0, 1, 2)] = 123.0
    assert computer("Moebius", 1)[(0,)] == pytest.approx(0.0)
    assert computer.moebius_transform[(0, 1, 2)] == pytest.approx(4.0)
    assert calls == 1


@pytest.mark.parametrize("index", ["Moebius", "Co-Moebius"])
@pytest.mark.parametrize("order", [-1, 4])
def test_transform_rejects_invalid_order(index, order):
    """An out-of-range order cannot silently return a different interaction order."""
    computer = ExactComputer(lambda coalitions: coalitions.sum(axis=1), n_players=3)
    with pytest.raises(ValueError, match="order must be between 0 and 3"):
        computer(index, order)

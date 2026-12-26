"""This test module contains all tests for the base game class in the shapiq package."""

from __future__ import annotations

import typing

import numpy as np
import pytest

from shapiq.game import Game
from shapiq.utils.sets import powerset, transform_coalitions_to_array
from shapiq_games.synthetic import DummyGame  # used to test the base class

if typing.TYPE_CHECKING:
    from pathlib import Path


def test_call():
    """This test tests the call function of the base game class."""

    class TestGame(Game):
        """A simple test game that implements the value function."""

        def __init__(self, n, **kwargs):
            super().__init__(n_players=n, normalization_value=0, **kwargs)

        def value_function(self, coalition):
            return np.sum(coalition) / self.n_players

    n_players = 6
    test_game = TestGame(
        n=n_players,
        player_names=["Alice", "Bob", "Charlie", "David", "Eve", "Frank"],
    )

    # assert that player names are correctly stored
    assert test_game.player_name_lookup == {
        "Alice": 0,
        "Bob": 1,
        "Charlie": 2,
        "David": 3,
        "Eve": 4,
        "Frank": 5,
    }

    assert test_game([]) == 0.0

    # test coalition calls with wrong datatype
    with pytest.raises(TypeError):
        assert test_game([(0, 1), "Alice", "Charlie"])
    with pytest.raises(TypeError):
        assert test_game([(0, 1), ("Alice",), ("Bob",)])
    with pytest.raises(TypeError):
        assert test_game(("Alice", 1))

    # test wrong coalition size in call
    with pytest.raises(TypeError):
        assert test_game(np.array([True, False, True])) == 0.0
    with pytest.raises(TypeError):
        assert test_game(np.array([])) == 0.0

    # test wrong method for numpy array values
    with pytest.raises(TypeError):
        assert test_game(np.array([1, 2, 3, 4, 5, 6])) == 0.0

    # test wrong coalition size in shape[1]
    with pytest.raises(TypeError):
        assert test_game(np.array([[True, False, True]])) == 0.0

    # test with empty coalition all call variants
    test_coalition = test_game.empty_coalition
    assert test_game(test_coalition) == 0.0
    assert test_game(()) == 0.0
    assert test_game([()]) == 0.0

    # test with grand coalition all call variants
    test_coalition = test_game.grand_coalition
    assert test_game(test_coalition) == 1.0
    assert test_game(tuple(range(test_game.n_players))) == 1.0
    assert test_game([tuple(range(test_game.n_players))]) == 1.0
    assert test_game(tuple(test_game.player_name_lookup.values())) == 1.0
    assert test_game([tuple(test_game.player_name_lookup.values())]) == 1.0

    # test with single player coalition all call variants
    test_coalition = np.array([True] + [False for _ in range(test_game.n_players - 1)])
    assert test_game(test_coalition) - 1 / 6 < 10e-7
    assert test_game((0,)) - 1 / 6 < 10e-7
    assert test_game([(0,)]) - 1 / 6 < 10e-7
    assert test_game(("Alice",)) - 1 / 6 < 10e-7
    assert test_game([("Alice",)]) - 1 / 6 < 10e-7

    # test string calls with missing player names
    test_game2 = TestGame(n=n_players)
    with pytest.raises(ValueError):
        assert test_game2(("Bob",)) == 0.0
    with pytest.raises(ValueError):
        assert test_game2([("Charlie",)]) == 0.0


def test_precompute():
    """This test tests the precompute function of the base game class."""
    n_players = 6
    dummy_game = DummyGame(n=n_players, interaction=(0, 1))

    assert dummy_game.n_values_stored == 0
    assert len(dummy_game.game_values) == 0  # no precomputed values
    assert dummy_game.n_players == n_players  # base attribute

    dummy_game.precompute()

    assert len(dummy_game.game_values) != 0  # precomputed values
    assert len(dummy_game.game_values) == 2**n_players  # precomputed values
    assert dummy_game.n_values_stored == 2**n_players  # precomputed coalitions
    assert dummy_game.precomputed  # precomputed flag

    # test with coalitions param provided
    n_players = 6
    dummy_game = DummyGame(n=n_players, interaction=(0, 1))
    coalitions = np.array([[True for _ in range(n_players)]])
    dummy_game.precompute(coalitions=coalitions)

    assert dummy_game.n_values_stored == 1
    with pytest.raises(KeyError):  # test error case where not all values are precomputed
        _ = dummy_game(dummy_game.empty_coalition)

    # test with large number of players and see if it raises a warning
    with pytest.warns(UserWarning):
        n_players_large = 17
        dummy_game_large = DummyGame(n=n_players_large)
        dummy_game_large.precompute()
        assert dummy_game_large.n_values_stored == 2**n_players_large

    # test empty and grand coalition lookup
    dummy_game = DummyGame(n=4, interaction=(0, 1))
    dummy_game.precompute()
    assert dummy_game.empty_coalition_value == dummy_game(dummy_game.empty_coalition)
    assert dummy_game.grand_coalition_value == dummy_game(dummy_game.grand_coalition)
    assert dummy_game[(0, 1)] == dummy_game[(1, 0)] != 0.0
    with pytest.raises(KeyError):
        _ = dummy_game[(0, 9)]  # only 4 players


def test_core_functions():
    """This test tests the core functions of the base game class object."""
    n_players = 6
    dummy_game = DummyGame(n=n_players, interaction=(0, 1))

    # test repr and str
    string_game = str(dummy_game)
    assert isinstance(repr(dummy_game), str)
    assert isinstance(str(dummy_game), str)
    assert repr(dummy_game) == string_game
    assert dummy_game.game_name == "DummyGame_Game"

    dummy_game.normalization_value = 1.0
    assert dummy_game.normalize  # should be true if normalization_value is not 0.0


def test_lookup_vs_run():
    """Tests weather games are correctly evaluated by the lookup table or the value function."""
    dummy_game_precomputed = DummyGame(n=4, interaction=(0, 1))
    dummy_game_precomputed.precompute()

    dummy_game = DummyGame(n=4, interaction=(0, 1))

    test_coalition = dummy_game.empty_coalition
    assert np.allclose(dummy_game(test_coalition), dummy_game_precomputed(test_coalition))

    test_coalition = dummy_game.empty_coalition
    test_coalition[0] = True
    assert np.allclose(dummy_game(test_coalition), dummy_game_precomputed(test_coalition))

    test_coalition = dummy_game.grand_coalition
    assert np.allclose(dummy_game(test_coalition), dummy_game_precomputed(test_coalition))


def test_progress_bar():
    """Tests the progress bar of the game class."""
    dummy_game = DummyGame(n=5, interaction=(0, 1))

    test_coalitions = list(powerset(range(dummy_game.n_players)))
    test_coalitions = transform_coalitions_to_array(test_coalitions, dummy_game.n_players)

    # check if the progress bar is displayed

    values = dummy_game(test_coalitions, verbose=True)
    assert len(values) == len(test_coalitions)


def test_abstract_game():
    """Tests the abstract game class."""
    from tests.shapiq.utils import get_concrete_class

    n = 6
    game = get_concrete_class(Game)(n_players=n)
    with pytest.raises(NotImplementedError):
        game(np.array([[True for _ in range(n)]]))


def test_exact_computer_call():
    """Tests the call to the exact computer in the game class."""
    game = DummyGame(n=4, interaction=(0, 1))

    index = "SII"
    order = 2
    sv = game.exact_values(index=index, order=order)
    assert sv.index == index
    assert sv.max_order == order


def test_compute():
    """Tests the compute function with and without returned normalization."""
    normalization_value = 1.0  # not zero

    n_players = 3
    game = DummyGame(n=n_players, interaction=(0, 1))

    coalitions = np.array([[1, 0, 0], [0, 1, 1]])

    # Make sure normalization value is added
    game.normalization_value = normalization_value
    assert game.normalize

    result = game.compute(coalitions=coalitions)
    assert len(result[0]) == len(coalitions)  # number of coalitions is correct
    assert result[1] == {(0,): 0, (1, 2): 1}
    assert result[2] == normalization_value
    assert len(result) == 3  # game_values, normalization_value and coalition_lookup

    # check if the game values are correct and that they are not normalized from compute
    game_values = result[0]
    assert game(coalitions[0]) + normalization_value == pytest.approx(game_values[0])
    assert game(coalitions[1]) + normalization_value == pytest.approx(game_values[1])


class MaskedSumGame(Game):
    """An additive game which uses the coalitions as boolean masks on its player weights."""

    def __init__(self) -> None:
        self.weights = np.array([1.0, 10.0, 100.0])
        self.received_dtypes: list[np.dtype] = []
        super().__init__(3, normalize=False)

    def value_function(self, coalitions: np.ndarray) -> np.ndarray:
        self.received_dtypes.append(coalitions.dtype)
        return np.array([self.weights[coalition].sum() for coalition in coalitions])


COALITION_DTYPES = [bool, int, float]
COALITION_SHAPES = [pytest.param(False, id="1d"), pytest.param(True, id="2d")]


def _masked_sum_coalitions(dtype: type, *, two_dim: bool) -> np.ndarray:
    """Returns the coalition {0, 2} as a 1-D or 2-D array of the given dtype."""
    coalition = np.array([1, 0, 1], dtype=dtype)
    return coalition.reshape(1, -1) if two_dim else coalition


@pytest.mark.parametrize("two_dim", COALITION_SHAPES)
@pytest.mark.parametrize("dtype", COALITION_DTYPES)
@pytest.mark.parametrize("verbose", [False, True])
def test_call_casts_coalitions_to_bool(dtype: type, *, two_dim: bool, verbose: bool):
    """Tests that 0/1 coalitions of any dtype reach the value function as boolean masks."""
    game = MaskedSumGame()
    coalitions = _masked_sum_coalitions(dtype, two_dim=two_dim)

    values = game(coalitions, verbose=verbose)

    assert values == pytest.approx([101.0])
    assert game.received_dtypes
    assert all(received == np.dtype(bool) for received in game.received_dtypes)


@pytest.mark.parametrize("two_dim", COALITION_SHAPES)
@pytest.mark.parametrize("dtype", COALITION_DTYPES)
def test_precompute_casts_coalitions_to_bool(dtype: type, *, two_dim: bool):
    """Tests that precomputing and looking up 0/1 coalitions of any dtype uses boolean masks."""
    coalitions = _masked_sum_coalitions(dtype, two_dim=two_dim)

    # precompute all coalitions and look up the coalition afterwards
    game = MaskedSumGame()
    game.precompute()
    assert game.precomputed
    assert game(coalitions) == pytest.approx([101.0])
    assert game.received_dtypes == [np.dtype(bool)]

    # precompute only the given coalitions and look them up afterwards
    game = MaskedSumGame()
    game.precompute(coalitions=coalitions)
    assert game[(0, 2)] == pytest.approx(101.0)
    assert game(coalitions) == pytest.approx([101.0])
    assert game.received_dtypes == [np.dtype(bool)]


@pytest.mark.parametrize("precomputed", [False, True])
def test_compute_lookup_matches_requested_coalitions(precomputed: bool) -> None:
    """Compute reports row indices even with duplicates and unrelated cached coalitions."""
    game = MaskedSumGame()
    game.normalization_value = 7.0
    if precomputed:
        game.precompute(np.array([[0, 0, 0], [1, 1, 1]], dtype=bool))
    cached = game.game_values.copy()
    coalitions = np.array([[0, 0, 1], [1, 0, 0], [0, 0, 1], [0, 1, 1]], dtype=bool)

    values, lookup, baseline = game.compute(coalitions)

    np.testing.assert_array_equal(values, [100, 1, 100, 110])
    assert lookup == {(2,): 2, (0,): 1, (1, 2): 3}
    assert baseline == game.normalization_value == 7.0
    assert game.precomputed is precomputed
    assert game.game_values == cached


@pytest.mark.parametrize("dtype", COALITION_DTYPES)
def test_compute_lookup_for_single_coalition(dtype: type) -> None:
    """A single one-dimensional coalition has one value and one lookup entry."""
    game = MaskedSumGame()
    values, lookup, baseline = game.compute(_masked_sum_coalitions(dtype, two_dim=False))
    np.testing.assert_array_equal(values, [101.0])
    assert lookup == {(0, 2): 0}
    assert baseline == 0.0


@pytest.mark.parametrize("method", ["__call__", "compute", "precompute"])
@pytest.mark.parametrize(
    "coalitions",
    [np.array(True), np.array([[[1, 1], [0, 0], [1, 0]]], dtype=bool)],
    ids=["scalar", "3d"],
)
def test_invalid_coalition_rank_does_not_evaluate_or_cache(
    method: str, coalitions: np.ndarray
) -> None:
    """Reject non-vector/non-matrix masks before they can create invalid coalition keys."""

    class RankTolerantGame(Game):
        """A game whose model would otherwise silently accept higher-rank inputs."""

        def __init__(self) -> None:
            super().__init__(3, normalization_value=7.0)
            self.calls = 0

        def value_function(self, coalitions: np.ndarray) -> np.ndarray:
            self.calls += 1
            return 7.0 + coalitions.sum(axis=tuple(range(1, coalitions.ndim)))

    game = RankTolerantGame()
    with pytest.raises(TypeError, match="one- or two-dimensional"):
        getattr(game, method)(coalitions)

    assert game.calls == 0
    assert game.game_values == {}
    assert not game.precomputed
    assert game.normalization_value == 7.0


@pytest.mark.parametrize("dtype", COALITION_DTYPES)
@pytest.mark.parametrize("two_dim", COALITION_SHAPES)
def test_zero_player_single_coalition(dtype: type, *, two_dim: bool) -> None:
    """A single empty coalition is valid even when there are no players."""

    class ZeroPlayerGame(Game):
        """A game with just the empty coalition and a nonzero normalization value."""

        def value_function(self, coalitions: np.ndarray) -> np.ndarray:
            assert coalitions.shape == (1, 0)
            assert coalitions.dtype == np.dtype(bool)
            return np.full(len(coalitions), 5.0)

    game = ZeroPlayerGame(0, normalization_value=5.0)
    coalitions = np.empty((1, 0) if two_dim else (0,), dtype=dtype)

    np.testing.assert_array_equal(game(coalitions), [0.0])
    values, lookup, baseline = game.compute(coalitions)
    np.testing.assert_array_equal(values, [5.0])
    assert lookup == {(): 0}
    assert baseline == 5.0
    game.precompute(coalitions)
    assert game.game_values == {(): 5.0}
    assert game.precomputed
    np.testing.assert_array_equal(game(game.empty_coalition), [0.0])
    np.testing.assert_array_equal(game(game.grand_coalition), [0.0])


@pytest.mark.parametrize("n_players", [0, 3])
@pytest.mark.parametrize("method", ["__call__", "compute", "precompute"])
def test_empty_coalition_batch_is_rejected(n_players: int, method: str) -> None:
    """An empty batch is not a single coalition, including for zero-player games."""
    game = Game(n_players, normalize=False)
    with pytest.raises(TypeError, match="array of coalitions is empty"):
        getattr(game, method)(np.empty((0, n_players), dtype=bool))
    assert game.game_values == {}
    assert not game.precomputed


@pytest.mark.parametrize("verbose", [False, True])
def test_precompute_restores_normalization_after_model_error(verbose: bool) -> None:
    """A failed model evaluation must not change subsequent normalized results."""

    class FailingGame(Game):
        """A game that raises for a coalition containing the final player."""

        def value_function(self, coalitions: np.ndarray) -> np.ndarray:
            if coalitions[:, -1].any():
                raise RuntimeError("model evaluation failed")
            return 5.0 + coalitions.sum(axis=1)

    game = FailingGame(3, normalization_value=5.0, verbose=verbose)

    with pytest.raises(RuntimeError, match="model evaluation failed"):
        game.precompute()

    assert game.normalization_value == 5.0
    assert not game.precomputed
    assert game.game_values == {}
    np.testing.assert_array_equal(game(np.array([[0, 0, 0], [0, 1, 0]])), [0.0, 1.0])
    game.precompute(np.array([[0, 0, 0], [0, 1, 0]]))
    assert game.precomputed
    assert game.game_values == {(): 5.0, (1,): 6.0}
    np.testing.assert_array_equal(game(np.array([[0, 1, 0], [0, 0, 0]])), [1.0, 0.0])


def test_failed_precompute_preserves_existing_cache_and_normalization() -> None:
    """Trying to precompute an uncached coalition leaves the existing partial cache intact."""
    game = MaskedSumGame()
    game.normalization_value = 10.0
    game.precompute(np.array([[1, 0, 0], [0, 1, 0]]))
    cached = game.game_values.copy()

    with pytest.raises(KeyError, match="not stored"):
        game.precompute(np.array([[0, 0, 1]]))

    assert game.game_values == cached
    assert game.precomputed
    assert game.normalization_value == 10.0
    np.testing.assert_array_equal(game(np.array([[0, 1, 0], [1, 0, 0]])), [0.0, -9.0])


def check_game_equality(game1: Game, game2: Game):
    """Check if two games are equal."""
    assert game1.n_players == game2.n_players
    assert game1.normalize == game2.normalize
    assert game1.normalization_value == game2.normalization_value
    assert game1.n_values_stored == game2.n_values_stored
    assert game1.game_values == game2.game_values


class TestSavingGames:
    """Tests for saving and loading games."""

    @pytest.mark.parametrize("suffix", [".json", ".npz"])
    def test_init_from_saved_game(self, suffix, cooking_game_pre_computed: Game, tmp_path: Path):
        """Test loading a game from a saved file using load_values."""
        path = tmp_path / "dummy_game"
        path = path.with_suffix(suffix)
        cooking_game_pre_computed.save_values(path)
        loaded_game = Game(n_players=cooking_game_pre_computed.n_players)
        loaded_game.load_values(path, precomputed=True)
        check_game_equality(cooking_game_pre_computed, loaded_game)

    @pytest.mark.parametrize("suffix", [".json", ".npz"])
    def test_save_adds_suffix(self, cooking_game_pre_computed: Game, tmp_path: Path, suffix: str):
        """Test that saving a game adds the correct suffix."""
        path = tmp_path / "dummy_game"
        cooking_game_pre_computed.save_values(path, as_npz=(suffix == ".npz"))
        path_with_suffix = path.with_suffix(suffix)
        assert path_with_suffix.exists()

    def test_save_game_npz(self, cooking_game_pre_computed: Game, tmp_path: Path):
        """Test loading a game from a saved npz file using load_values."""
        path = tmp_path / "dummy_game.npz"
        cooking_game_pre_computed.save_values(path, as_npz=True)
        loaded_game = Game(n_players=cooking_game_pre_computed.n_players)
        loaded_game.load_values(path, precomputed=True)
        check_game_equality(cooking_game_pre_computed, loaded_game)

    def test_save_and_load_json(self, cooking_game_pre_computed: Game, tmp_path: Path):
        """Test saving and loading a game as JSON."""
        path = tmp_path / "dummy_game.json"
        assert not path.exists()
        cooking_game_pre_computed.save(path)
        assert path.exists()
        loaded_game = Game.load(path)
        check_game_equality(cooking_game_pre_computed, loaded_game)

    @pytest.mark.parametrize("suffix", [".json", ".npz"])
    def test_save_and_load_with_normalization(self, suffix, tmp_path: Path):
        """Tests weather games can be saved and loaded with normalization values correctly."""
        normalization_value = 0.25  # not zero
        dummy_game_empty_output = 0.0

        game = DummyGame(n=4, interaction=(0, 1))
        assert not game.normalize  # first not normalized
        game.normalization_value = normalization_value
        assert game.normalization_value == normalization_value
        assert game.normalize  # now normalized
        assert (
            not game.is_normalized
        )  # the game is being normalized but the empty coalition is not 0

        path = tmp_path / f"dummy_game.{suffix}"
        game.save_values(path)

        game_loaded = Game(n_players=4)
        game_loaded.load_values(path, precomputed=True)
        assert game_loaded.normalize  # should be normalized
        assert game_loaded.normalization_value == normalization_value
        empty_value = game_loaded(game_loaded.empty_coalition)
        # the output should be the same as the original game with normalization (-0.25)
        assert empty_value == dummy_game_empty_output - normalization_value

        # load without normalization by resetting normalization_value after loading
        game_loaded = Game(n_players=4)
        game_loaded.load_values(path, precomputed=True)
        game_loaded.normalization_value = 0.0
        assert not game_loaded.normalize  # should not be normalized
        assert game_loaded.normalization_value == 0.0
        empty_value = game_loaded(game_loaded.empty_coalition)
        # the output should be the same as the original game without normalization (0.0)
        assert empty_value == dummy_game_empty_output

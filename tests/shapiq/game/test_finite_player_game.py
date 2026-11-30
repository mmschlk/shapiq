"""Declarative basis registrations, packed/boolean adaptation, and additivity on FinitePlayerGame."""

import _py_abc
from abc import abstractmethod
from dataclasses import dataclass
from inspect import isabstract
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Float, Shaped, TypeCheckError
from ndlike.protected_axis.jax import JaxAxisProtected

from shapiq.basis import (
    COALITION,
    FOURIER,
    MOEBIUS,
    CoalitionBasis,
    coefficients_for,
    register_coefficients,
    registry as basis_registry,
)
from shapiq.coalition.coalition import pack_bool_coalition
from shapiq.game import (
    DenseCoalitionGame,
    FinitePlayerGame,
    KnownAdditivity,
    SparseMoebiusGame,
    subset_patterns,
)
from shapiq.players import FinitePlayers
from shapiq.typing import typechecked


class _BooleanGame(FinitePlayerGame[Any, jax.Array]):
    @coefficients_for(CoalitionBasis, encoding="bool")
    def _coalition_values(self, coalition):
        return self.values[..., 0] + jnp.sum(coalition, axis=-1)


class _PackedGame(FinitePlayerGame[Any, jax.Array]):
    @coefficients_for(CoalitionBasis, encoding="packed")
    def _coalition_packed(self, coalition):
        remainder = self.players.n_players % 8
        if remainder:
            coalition = coalition.at[..., -1].set(
                coalition[..., -1] & jnp.uint8((1 << remainder) - 1)
            )
        return self.values[..., 0] + jnp.sum(jax.lax.population_count(coalition), axis=-1)


class _BothGame(FinitePlayerGame[Any, jax.Array]):
    @coefficients_for(CoalitionBasis, encoding="bool")
    def _coalition_values(self, coalition):
        return self.values[..., 0] + jnp.sum(coalition, axis=-1)

    @coefficients_for(CoalitionBasis, encoding="packed")
    def _coalition_packed(self, coalition):
        remainder = self.players.n_players % 8
        if remainder:
            coalition = coalition.at[..., -1].set(
                coalition[..., -1] & jnp.uint8((1 << remainder) - 1)
            )
        return self.values[..., 0] + jnp.sum(jax.lax.population_count(coalition), axis=-1)


class _PureABCMeta(_py_abc.ABCMeta, type(FinitePlayerGame)):
    """Run the pure-Python ABC calculation after the normal metaclass hooks."""


def _array_game_class(base, *, metaclass=None):
    if metaclass is None:
        metaclass = type(base)

    @typechecked
    @dataclass
    class ArrayGame(base, JaxAxisProtected["ArrayGame"], metaclass=metaclass):
        values: Float[jax.Array, "*batch 1"]
        _players: Shaped[FinitePlayers, "#*batch"]
        protected_axes: ClassVar[dict[str, int]] = {"values": 1}

        @classmethod
        def _pytree_child_names(cls):
            return ("values", "_players")

        @property
        def players(self) -> FinitePlayers:
            return self._players

    return ArrayGame


@pytest.fixture(scope="module", params=[type(FinitePlayerGame), _PureABCMeta])
def game_metaclass(request):
    return request.param


@pytest.fixture(scope="module", params=[_BooleanGame, _PackedGame, _BothGame])
def game_class(request, game_metaclass):
    return _array_game_class(request.param, metaclass=game_metaclass)


def test_missing_basis_implementation_fails_on_instantiation(game_metaclass):
    cls = _array_game_class(FinitePlayerGame, metaclass=game_metaclass)
    with pytest.raises(TypeError, match="coefficients_for"):
        cls(jnp.zeros(1), FinitePlayers(3))


def test_external_registration_makes_game_instantiable(game_metaclass):
    cls = _array_game_class(FinitePlayerGame, metaclass=game_metaclass)
    with pytest.raises(TypeError, match="coefficients_for"):
        cls(jnp.zeros(1), FinitePlayers(3))

    @register_coefficients(cls, CoalitionBasis)
    def _ext_coalition(game, coalition):
        return game.values[..., 0] + jnp.sum(coalition, axis=-1)

    game = cls(jnp.array([2.0]), FinitePlayers(3))
    assert float(game(jnp.array([True, False, True]))) == 4.0


def test_implementing_a_basis_allows_concrete_games(game_class):
    assert not isabstract(game_class)
    assert not game_class.__abstractmethods__
    game_class(jnp.zeros(1), FinitePlayers(3))


def test_game_pytrees_include_player_ids_without_expanding_shared_players(game_class):
    metadata = ["a", "b", "c", "d"]
    players = FinitePlayers(jnp.array([1, 3]), players=metadata)
    game = game_class(jnp.zeros((2, 3, 1)), players)
    leaves = jax.tree.leaves(game)
    assert len(leaves) == 2
    assert leaves[0] is game.values
    assert leaves[1] is players.ids
    restored = jax.jit(lambda candidate: candidate)(game)
    assert restored.shape == (2, 3)
    assert restored.players.shape == ()
    assert restored.players.players is players.players
    assert restored.players.latent_n_players == 4


@pytest.mark.parametrize("base", [_BooleanGame, _PackedGame, _BothGame])
def test_inherited_basis_implementations_count(base, game_metaclass):
    class Inherited(base):
        pass

    cls = _array_game_class(Inherited, metaclass=game_metaclass)
    assert not isabstract(cls)
    game = cls(jnp.zeros(1), FinitePlayers(3))
    assert float(game(jnp.array([True, False, True]))) == 2


def test_other_abstract_requirements_are_not_cleared(game_metaclass):
    class ExtraRequirement(_BooleanGame):
        @abstractmethod
        def extra(self):
            pass

    cls = _array_game_class(ExtraRequirement, metaclass=game_metaclass)
    assert cls.__abstractmethods__ == {"extra"}


def test_overriding_only_eval_does_not_supply_a_basis_implementation(game_metaclass):
    class EvalOnly(FinitePlayerGame):
        def eval(self, coalition):
            return jnp.array(0)

    cls = _array_game_class(EvalOnly, metaclass=game_metaclass)
    with pytest.raises(TypeError, match="coefficients_for"):
        cls(jnp.zeros(1), FinitePlayers(3))


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("n_players", [0, 1, 7, 8, 9, 17])
def test_evaluation_broadcasts_and_converts_only_when_needed(
    game_class, packed, compiled, n_players
):
    players = FinitePlayers(2 * jnp.arange(n_players), latent_n_players=2 * n_players + 3)
    game = game_class(jnp.array([10.0, 20.0]).reshape((2, 1, 1)), players)
    membership = np.arange(3 * n_players).reshape((3, n_players)) % 2 == 0
    coalition = jnp.asarray(membership)
    if packed:
        coalition = pack_bool_coalition(coalition)
        if n_players % 8:
            padding = jnp.uint8(255 ^ ((1 << (n_players % 8)) - 1))
            coalition = coalition.at[..., -1].set(coalition[..., -1] | padding)

    def evaluate(g, c):
        return g(c)

    if compiled:
        evaluate = jax.jit(evaluate)
    expected = np.array([10.0, 20.0])[:, None] + membership.sum(axis=-1)[None, :]
    result = evaluate(game, coalition)
    assert result.shape == (2, 3)
    assert np.array_equal(result, expected)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_evaluation_handles_empty_batches(game_class, packed, compiled):
    game = game_class(jnp.zeros((0, 1, 1)), FinitePlayers(2))
    coalition = jnp.ones((3, 2), dtype=bool)
    if packed:
        coalition = pack_bool_coalition(coalition)

    def evaluate(g, c):
        return g(c)

    if compiled:
        evaluate = jax.jit(evaluate)
    assert evaluate(game, coalition).shape == (0, 3)


@pytest.mark.parametrize("packed", [False, True])
def test_two_native_encodings_do_not_convert_input(monkeypatch, packed):
    game = _array_game_class(_BothGame)(jnp.zeros(1), FinitePlayers(3))
    coalition = jnp.array([True, False, True])
    if packed:
        coalition = pack_bool_coalition(coalition)

    def unexpected_conversion(*args, **kwargs):
        msg = "A native representation must be evaluated without conversion"
        raise AssertionError(msg)

    monkeypatch.setattr(basis_registry, "unpack_bool_coalition", unexpected_conversion)
    monkeypatch.setattr(basis_registry, "pack_bool_coalition", unexpected_conversion)
    assert float(game(coalition)) == 2


def test_packed_fallback_unpacks_local_count_and_ignores_padding():
    received = []

    class RecordingGame(FinitePlayerGame[Any, jax.Array]):
        @coefficients_for(CoalitionBasis, encoding="bool")
        def _record(self, coalition):
            received.append(coalition)
            return jnp.array(9.0)

    game = _array_game_class(RecordingGame)(jnp.zeros(1), FinitePlayers(9, latent_n_players=100))
    assert float(game(jnp.array([255, 255], dtype=jnp.uint8))) == 9
    assert len(received) == 1
    assert received[0].dtype == jnp.bool_
    assert received[0].tolist() == [True] * 9


@typechecked
@dataclass
class _StructuredValue(JaxAxisProtected["_StructuredValue"]):
    count: Shaped[jax.Array, "*batch"]
    vector: Shaped[jax.Array, "*batch 2"]
    protected_axes: ClassVar[dict[str, int]] = {"count": 0, "vector": 1}


@pytest.mark.parametrize("compiled", [False, True])
def test_evaluation_preserves_shaped_structured_values(compiled):
    class StructuredGame(FinitePlayerGame[Any, _StructuredValue]):
        @coefficients_for(CoalitionBasis)
        def _coalition_values(self, coalition):
            count = self.values[..., 0] + jnp.sum(coalition, axis=-1)
            return _StructuredValue(count, jnp.stack((count, count + 1), axis=-1))

    game = _array_game_class(StructuredGame)(jnp.zeros((2, 1, 1)), FinitePlayers(3))

    def evaluate(g, c):
        return g(c)

    if compiled:
        evaluate = jax.jit(evaluate)
    result = evaluate(game, jnp.full((3, 1), 5, dtype=jnp.uint8))
    assert isinstance(result, _StructuredValue)
    assert result.shape == (2, 3)
    assert bool(jnp.all(result.count == 2))
    assert result.vector.shape == (2, 3, 2)
    assert bool(jnp.all(result.vector == jnp.array([2, 3])))


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("result_shape", [(), (1,), (2, 1), (2, 3, 4)])
def test_evaluation_rejects_wrong_logical_value_shape(packed, compiled, result_shape):
    class WrongShapeGame(FinitePlayerGame[Any, jax.Array]):
        @coefficients_for(CoalitionBasis, encoding="both")
        def _coalition_values(self, coalition):
            return jnp.zeros(result_shape)

    game = _array_game_class(WrongShapeGame)(jnp.zeros((2, 1, 1)), FinitePlayers(3))
    coalition = jnp.ones((3, 3), dtype=bool)
    if packed:
        coalition = pack_bool_coalition(coalition)

    def evaluate(g, c):
        return g(c)

    if compiled:
        evaluate = jax.jit(evaluate)
    with pytest.raises(TypeCheckError, match="return value"):
        evaluate(game, coalition)


@pytest.mark.parametrize("result", [{"count": jnp.array(2)}, 2, [2], np.zeros(())])
def test_evaluation_rejects_unshaped_values(result):
    class UnshapedGame(FinitePlayerGame[Any, Any]):
        @coefficients_for(CoalitionBasis)
        def _coalition_values(self, coalition):
            return result

    game = _array_game_class(UnshapedGame)(jnp.zeros(1), FinitePlayers(3))
    with pytest.raises(TypeCheckError, match="return value"):
        game(jnp.ones(3, dtype=bool))


def test_evaluation_rejects_values_without_dtype():
    class MissingDtype:
        shape = ()

    class InvalidValueGame(FinitePlayerGame[Any, Any]):
        @coefficients_for(CoalitionBasis)
        def _coalition_values(self, coalition):
            return MissingDtype()

    game = _array_game_class(InvalidValueGame)(jnp.zeros(1), FinitePlayers(3))
    with pytest.raises(TypeCheckError):
        game(jnp.ones(3, dtype=bool))


@pytest.mark.parametrize(
    ("coalition", "error"),
    [
        (jnp.ones(3), TypeCheckError),
        (jnp.ones(4, dtype=bool), TypeCheckError),
        (jnp.ones(2, dtype=jnp.uint8), TypeCheckError),
        (jnp.ones((), dtype=bool), TypeCheckError),
        ([True, False, True], TypeCheckError),
    ],
)
def test_evaluation_rejects_invalid_storage(game_class, coalition, error):
    game = game_class(jnp.zeros(1), FinitePlayers(3))
    assert not game.is_valid(coalition)
    with pytest.raises(error):
        game(coalition)


@pytest.mark.parametrize("packed", [False, True])
def test_validation_uses_game_batch_not_only_shared_players(game_class, packed):
    game = game_class(jnp.zeros((2, 1)), FinitePlayers(3))
    coalition = jnp.ones((3, 3), dtype=bool)
    if packed:
        coalition = pack_bool_coalition(coalition)
    assert game.players.is_valid(coalition)
    assert not game.is_valid(coalition)
    with pytest.raises(ValueError, match="Inadmissible coalition"):
        game(coalition)


def test_basis_router_and_additivity_fallback_vs_known():
    players = FinitePlayers(3)
    all_sets = subset_patterns(3)
    # 1-additive game stored as DenseCoalitionGame (not KnownAdditivity).
    dense_add = DenseCoalitionGame(
        jnp.array([2.0, 3.0, 5.0, 6.0, 9.0, 10.0, 12.0, 13.0], dtype=jnp.float32), players
    )
    assert not isinstance(dense_add, KnownAdditivity)
    assert dense_add.additivity() == 1
    assert jnp.allclose(dense_add.contributions(), jnp.array([1.0, 3.0, 7.0]))
    assert jnp.allclose(dense_add.coefficients(all_sets, basis=COALITION), dense_add.eval(all_sets))
    assert jnp.allclose(
        dense_add.coefficients(all_sets, basis=MOEBIUS),
        dense_add.moebius_coefficients(all_sets),
    )
    assert jnp.allclose(dense_add.coefficients(all_sets), dense_add.moebius_coefficients(all_sets))
    assert dense_add.coefficients(all_sets, basis=FOURIER).shape == (8,)

    # KnownAdditivity game returns its declared bound without evaluating coalitions.
    sparse_m = SparseMoebiusGame(
        values=jnp.array([2.0, 1.0, 3.0, 7.0], dtype=jnp.float32),
        players=players,
        interactions=jnp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=bool),
        additivity=2,
    )
    assert isinstance(sparse_m, KnownAdditivity)
    assert sparse_m.additivity() == 2

    # Constant dense game has exact additivity 0.
    const_dense = DenseCoalitionGame(jnp.full((8,), 5.0, dtype=jnp.float32), players)
    assert const_dense.additivity() == 0

    with pytest.raises(TypeError, match="FinitePlayerBasis"):
        dense_add.coefficients(all_sets, basis="moebius")  # type: ignore[arg-type]

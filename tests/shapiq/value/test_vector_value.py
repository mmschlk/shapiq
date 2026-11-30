"""Vector values across Dense/Sparse games, basis casts, ExactComputer, and SHAPIQ."""

from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flextype import cast as flex_cast
from ndlike import jax_functions as jf
from ndlike.protected_axis.jax import JaxAxisProtected
from ndlike.tuple.jax import JaxBroadcastTuple

from shapiq.approximator.base import SHAPIQ
from shapiq.basis import (
    BERNOULLI,
    COALITION,
    FOURIER,
    BetaBasis,
    WeightedBanzhafBasis,
)
from shapiq.coalition.coalition import pack_bool_coalition
from shapiq.game import (
    CastGame,
    DenseCoalitionGame,
    DenseFourierGame,
    DenseMoebiusGame,
    FinitePlayerGame,
    MappedGame,
    SparseBasisGame,
    SparseCoalitionGame,
    SparseFourierGame,
    SparseMoebiusGame,
    subset_patterns,
)
from shapiq.index import (
    AlphaBetaIndex,
    BanzhafIndex,
    ExactComputer,
    ShapleyInteractionIndex,
    ShapleyValueIndex,
    WeightedBanzhafIndex,
)
from shapiq.players import FinitePlayers
from shapiq.sampling._base import PairedSizeWithoutReplacement, SizeWithReplacement
from shapiq.value import VectorValue

N_PLAYERS = 5


@pytest.mark.parametrize(
    "sampler_type", [PairedSizeWithoutReplacement, SizeWithReplacement], ids=["draws", "estimates"]
)
@pytest.mark.parametrize(
    "index", [ShapleyInteractionIndex(max_order=2), ShapleyValueIndex()], ids=["sii", "sv"]
)
def test_outputs_match_scalar_games(sampler_type, index):
    """Does every output of a vector-valued game get the estimate of its scalar game, step by step?"""
    tables = [
        DenseCoalitionGame(
            jax.random.normal(jax.random.key(k), (2, 2**N_PLAYERS)), FinitePlayers(N_PLAYERS)
        )
        for k in range(3)
    ]
    # Stack the scalar tables into one vector-valued DenseCoalitionGame.
    vector = DenseCoalitionGame(
        VectorValue(jnp.stack([t.values for t in tables], axis=-1)),
        FinitePlayers(N_PLAYERS),
    )

    def approximator(game):
        sampler = sampler_type(keys=jax.random.key(7), weights=jnp.ones(N_PLAYERS + 1))
        return SHAPIQ(sampler=sampler, game=game, index=index)

    joint, singles = approximator(vector), [approximator(table) for table in tables]
    coalition = jnp.array([True, False, True, True, False])
    for _ in range(3):
        estimate, joint = joint(6)
        assert isinstance(estimate.values, VectorValue)
        for k, single in enumerate(singles):
            expected, singles[k] = single(6)
            np.testing.assert_allclose(estimate.values.values[..., k], expected.values, atol=1e-5)
            np.testing.assert_allclose(
                estimate(coalition).values[..., k], expected(coalition), atol=1e-5
            )


@pytest.mark.parametrize("n_players", [0, 1, 2, 3])
def test_vector_dense_and_sparse_round_trip_all_six_types(n_players: int):
    players = FinitePlayers(n_players)
    all_sets = subset_patterns(n_players)
    n_outputs = 3
    raw = jax.random.normal(
        jax.random.key(300 + n_players), (2, all_sets.shape[0], n_outputs), dtype=jnp.float32
    )
    vec_base = DenseCoalitionGame(VectorValue(raw), players)
    scalar_refs = [DenseCoalitionGame(raw[..., k], players) for k in range(n_outputs)]

    all_classes = (
        DenseCoalitionGame,
        DenseMoebiusGame,
        DenseFourierGame,
        SparseCoalitionGame,
        SparseMoebiusGame,
        SparseFourierGame,
    )
    instances = {cls: cls.from_game(vec_base) for cls in all_classes}
    packed_sets = pack_bool_coalition(all_sets)[:, None, :]

    for src_cls, src in instances.items():
        assert isinstance(src, src_cls)
        assert isinstance(src.values, VectorValue)
        assert src.shape == (2,)
        assert src.values.n_outputs == n_outputs

        eval_bool = src(all_sets[:, None])
        eval_packed = src(packed_sets)
        assert isinstance(eval_bool, VectorValue)
        assert isinstance(eval_packed, VectorValue)
        assert jnp.allclose(eval_bool.values, eval_packed.values, atol=1e-4)

        for k, ref in enumerate(scalar_refs):
            assert jnp.allclose(eval_bool.values[..., k], ref(all_sets[:, None]), atol=1e-4)
            assert jnp.allclose(src.empty_value().values[..., k], ref.empty_value(), atol=1e-4)
            assert jnp.allclose(src.contributions().values[..., k], ref.contributions(), atol=1e-4)
            assert jnp.allclose(
                src.moebius_coefficients(all_sets[:, None]).values[..., k],
                ref.moebius_coefficients(all_sets[:, None]),
                atol=1e-4,
            )
            assert jnp.allclose(
                src.coefficients(all_sets[:, None], basis=FOURIER).values[..., k],
                ref.coefficients(all_sets[:, None], basis=FOURIER),
                atol=1e-4,
            )

        for dst_cls in all_classes:
            converted = flex_cast(src, dst_cls)
            assert isinstance(converted, dst_cls)
            assert isinstance(converted.values, VectorValue)
            assert jnp.allclose(
                converted(all_sets[:, None]).values, vec_base(all_sets[:, None]).values, atol=1e-4
            )


def test_vector_dense_batch_ops_indexing_jit_astype_and_at_set():
    players = FinitePlayers(2)
    raw = jax.random.normal(jax.random.key(11), (2, 3, 4, 5), dtype=jnp.float32)
    game = DenseCoalitionGame(VectorValue(raw), players)
    all_sets = subset_patterns(2)

    assert game[1].shape == (3,)
    assert game.reshape(6).shape == (6,)
    assert game.T.shape == (3, 2)
    stacked = jf.jax_stack([game[0], game[1]])
    assert isinstance(stacked, DenseCoalitionGame)
    assert isinstance(stacked.values, VectorValue)
    assert jnp.allclose(stacked.values.values, raw)

    # Indexed replacement casts compatible SparseMoebiusGame[VectorValue] automatically.
    replacement = SparseMoebiusGame(
        values=VectorValue(jnp.ones((3, 2, 5), dtype=jnp.float32)),
        interactions=jnp.array([[False, False], [True, False]]),
        players=players,
        additivity=1,
    )
    updated = jax.jit(lambda g, r: g.at[1].set(r))(game, replacement)
    assert isinstance(updated.values, VectorValue)
    assert jnp.allclose(updated[0](all_sets[:, None]).values, game[0](all_sets[:, None]).values)
    assert jnp.allclose(
        updated[1](all_sets[:, None]).values, replacement(all_sets[:, None]).values, atol=1e-5
    )

    # Native astype and weak_type preservation.
    casted = jax.jit(lambda g: g.astype(jnp.float16))(game)
    assert isinstance(casted.values, VectorValue)
    assert casted.dtype == casted.empty_value().dtype == jnp.float16
    assert not casted.weak_type

    weak_game = DenseCoalitionGame(VectorValue(jnp.full((4, 3), 2.0)), players)
    assert weak_game.weak_type

    # Zero-player and empty-batch / zero-output edge cases.
    zero_p = DenseMoebiusGame(VectorValue(jnp.ones((2, 1, 4), dtype=jnp.float32)), FinitePlayers(0))
    assert zero_p.contributions().shape == (2, 0)
    assert zero_p.contributions().n_outputs == 4

    zero_out = DenseCoalitionGame(VectorValue(jnp.zeros((2, 4, 0), dtype=jnp.float32)), players)
    assert zero_out(all_sets[:, None]).shape == (4, 2)
    assert zero_out(all_sets[:, None]).n_outputs == 0
    assert zero_out.additivity() == 0


def test_vector_sparse_duplicates_shortcuts_and_parameterized_bases_to_dense():
    players = FinitePlayers(3)
    all_sets = subset_patterns(3)
    # Batched interactions with duplicates.
    interactions = jnp.array(
        [
            [[0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 0, 1]],
            [[0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 1, 0]],
        ],
        dtype=bool,
    )
    vec_vals = VectorValue(jax.random.normal(jax.random.key(42), (2, 4, 3), dtype=jnp.float32))

    # 1-additive SparseMoebiusGame shortcut (batched + duplicates), 0-additive SparseMoebiusGame & SparseFourierGame.
    add1 = SparseMoebiusGame(
        values=vec_vals, interactions=interactions, players=players, additivity=1
    )
    add0 = SparseMoebiusGame(
        values=VectorValue(jnp.ones((2, 2, 3), dtype=jnp.float32)),
        interactions=jnp.zeros((2, 3), dtype=bool),
        players=players,
        additivity=0,
    )
    four0 = SparseFourierGame(
        values=VectorValue(jnp.ones((2, 2, 3), dtype=jnp.float32)),
        interactions=jnp.zeros((2, 3), dtype=bool),
        players=players,
        additivity=0,
    )
    # Empty interactions & empty batch.
    empty_inter = SparseMoebiusGame(
        values=VectorValue(jnp.zeros((2, 0, 3), dtype=jnp.float32)),
        interactions=jnp.zeros((0, 3), dtype=bool),
        players=players,
        additivity=1,
    )
    # SparseBasisGame in WeightedBanzhafBasis (scalar & batched p), BERNOULLI, BetaBasis.
    wb_scalar = SparseBasisGame(
        values=vec_vals,
        interactions=interactions,
        players=players,
        basis=WeightedBanzhafBasis(0.3),
        additivity=1,
    )
    wb_batched = SparseBasisGame(
        values=vec_vals,
        interactions=interactions,
        players=players,
        basis=WeightedBanzhafBasis(jnp.array([0.2, 0.8])),
        additivity=1,
    )
    bernoulli = SparseBasisGame(
        values=vec_vals, interactions=interactions, players=players, basis=BERNOULLI, additivity=1
    )
    beta = SparseBasisGame(
        values=vec_vals,
        interactions=interactions,
        players=players,
        basis=BetaBasis(2.0, 3.0),
        additivity=1,
    )

    coal_basis = SparseBasisGame(
        values=vec_vals,
        interactions=interactions,
        players=players,
        basis=COALITION,
    )
    jit_to_dense = jax.jit(DenseCoalitionGame.from_game)
    for game in (
        add1,
        add0,
        four0,
        empty_inter,
        coal_basis,
        wb_scalar,
        wb_batched,
        bernoulli,
        beta,
    ):
        eager = DenseCoalitionGame.from_game(game)
        jitted = jit_to_dense(game)
        assert isinstance(eager.values, VectorValue)
        assert isinstance(jitted.values, VectorValue)
        assert jnp.allclose(eager.values.values, jitted.values.values, atol=1e-5)
        assert jnp.allclose(
            eager(all_sets[:, None]).values, game(all_sets[:, None]).values, atol=1e-4
        )

    # Also test WeightedBanzhafBasis dense transform to DenseMoebiusGame directly.
    wb_moebius = DenseMoebiusGame.from_game(wb_batched)
    assert isinstance(wb_moebius.values, VectorValue)
    assert jnp.allclose(
        wb_moebius.moebius_coefficients(all_sets[:, None]).values,
        wb_batched.moebius_coefficients(all_sets[:, None]).values,
        atol=1e-4,
    )


def test_vector_fast_arithmetic_reduction_and_cast_to_dense(monkeypatch):
    players = FinitePlayers(2)
    all_sets = subset_patterns(2)
    raw1 = jax.random.normal(jax.random.key(51), (2, 4, 3), dtype=jnp.float32)
    raw2 = jax.random.normal(jax.random.key(52), (4, 3), dtype=jnp.float32)
    t1 = DenseCoalitionGame(VectorValue(raw1), players)
    t2 = DenseCoalitionGame(VectorValue(raw2), players)

    aff = 2.0 * t1 + 3.0 * t2 - VectorValue(jnp.array([1.0, 2.0, 3.0]))
    summed = t1.sum(axis=0)
    casted = CastGame(t1, jnp.float16)
    mapped = MappedGame(JaxBroadcastTuple((t1, t2)), lambda vs: jf.jax_add(vs[0], vs[1]))

    def fail_eval(*args, **kwargs):
        msg = "Fast DenseCoalitionGame cast must not call eval()"
        raise AssertionError(msg)

    with monkeypatch.context() as mp:
        mp.setattr(FinitePlayerGame, "eval", fail_eval)
        fast_tables = [DenseCoalitionGame.from_game(expr) for expr in (aff, summed, casted, mapped)]

    for expr, tbl in zip((aff, summed, casted, mapped), fast_tables, strict=True):
        assert isinstance(tbl, DenseCoalitionGame)
        assert isinstance(tbl.values, VectorValue)
        assert tbl.dtype == expr.dtype
        query = all_sets[:, None] if expr.ndim == 1 else all_sets
        assert jnp.allclose(tbl(query).values, expr(query).values, atol=1e-4)


def test_vector_additivity_uses_max_order_across_outputs():
    players = FinitePlayers(3)
    # Channel 0: 1-additive (v(S) = x0 + 2*x1); Channel 1: 2-additive (+ 5*x0*x2)
    sets = subset_patterns(3)
    ch0 = sets[:, 0].astype(jnp.float32) + 2.0 * sets[:, 1].astype(jnp.float32)
    ch1 = ch0 + 5.0 * (sets[:, 0] & sets[:, 2]).astype(jnp.float32)
    game = DenseCoalitionGame(VectorValue(jnp.stack([ch0, ch1], axis=-1)), players)
    assert game.additivity() == 2

    add_only = DenseCoalitionGame(VectorValue(jnp.stack([ch0, 2.0 * ch0], axis=-1)), players)
    assert add_only.additivity() == 1

    zero_game = DenseCoalitionGame(VectorValue(jnp.zeros((8, 2), dtype=jnp.float32)), players)
    assert zero_game.additivity() == 0


@pytest.mark.parametrize(
    "index",
    [
        ShapleyValueIndex(),
        BanzhafIndex(max_order=2),
        WeightedBanzhafIndex(p=jnp.array([0.25, 0.75]), max_order=2),
        ShapleyInteractionIndex(max_order=2),
        AlphaBetaIndex(alpha=2.0, beta=1.0, max_order=2),
    ],
)
def test_exact_computer_with_vector_value_matches_scalar_channels(index):
    n_players = 3
    players = FinitePlayers(n_players)
    raw = jax.random.normal(jax.random.key(77), (2, 1 << n_players, 4), dtype=jnp.float32)
    vec_game = DenseCoalitionGame(VectorValue(raw), players)
    scalar_games = [DenseCoalitionGame(raw[..., k], players) for k in range(4)]

    vec_comp = ExactComputer.from_game(vec_game)
    aligned_vec = vec_comp.reshape(2, *(1,) * index.ndim)
    result = jax.jit(lambda c, i: c(i))(aligned_vec, index)
    assert isinstance(result.values, VectorValue)
    assert result.values.n_outputs == 4

    for k, sg in enumerate(scalar_games):
        sc_comp = ExactComputer.from_game(sg).reshape(2, *(1,) * index.ndim)
        expected = sc_comp(index)
        assert jnp.allclose(result.values.values[..., k], expected.values, atol=1e-5)

    # Also verify float16 VectorValue preserves precision under ExactComputer.
    f16_comp = ExactComputer.from_game(vec_game.astype(jnp.float16))
    f16_res = f16_comp(ShapleyValueIndex())
    assert isinstance(f16_res.values, VectorValue)
    assert f16_res.dtype == jnp.float16


def test_sparse_to_dense_preserves_strong_dtype_for_weak_scalar_and_vector_values():
    players = FinitePlayers(1)
    full = players.full_coalition()
    inter = full[None]
    weak_scalar = jnp.full((1,), 70000.0)
    weak_vector = VectorValue(jnp.full((1, 2), 70000.0))
    assert weak_scalar.weak_type
    assert weak_vector.weak_type

    for vals in (weak_scalar, weak_vector):
        for sparse in (
            SparseCoalitionGame(values=vals, interactions=inter, players=players),
            SparseMoebiusGame(values=vals, interactions=inter, players=players, additivity=1),
            SparseMoebiusGame(values=vals, interactions=inter, players=players, additivity=2),
            SparseFourierGame(
                values=vals,
                interactions=jnp.zeros((1, 1), dtype=bool),
                players=players,
                additivity=0,
            ),
        ):
            dense = DenseCoalitionGame.from_game(sparse)
            assert not dense.weak_type
            before = (sparse + jnp.float16(1))(full)
            after = (dense + jnp.float16(1))(full)
            assert before.dtype == after.dtype == jnp.float32
            before_arr = before.values if isinstance(before, VectorValue) else before
            after_arr = after.values if isinstance(after, VectorValue) else after
            assert jnp.all(jnp.isfinite(after_arr))
            assert jnp.array_equal(before_arr, after_arr)


def test_additivity_handles_broadcasted_fields_without_jax_not_equal():
    @dataclass(frozen=True, slots=True, weakref_slot=True)
    class _TwoFieldValue(JaxAxisProtected["_TwoFieldValue"]):
        a: jax.Array
        b: jax.Array
        protected_axes: ClassVar[dict[str, int]] = {"a": 1, "b": 1}
        broadcasted_batch: ClassVar[set[str]] = {"b"}
        permitted_functions: ClassVar[set[Any]] = set()

    players = FinitePlayers(2)
    for n_outputs in (2, 4):
        a = jnp.zeros((3, 4, n_outputs), dtype=jnp.float32)
        # Only coalition index 1 (singleton {0}, order 1) is nonzero in broadcasted field b.
        b = jnp.zeros((4, n_outputs), dtype=jnp.float32).at[1, n_outputs - 1].set(5.0)
        game = DenseMoebiusGame(_TwoFieldValue(a=a, b=b), players)
        assert game.additivity() == 1

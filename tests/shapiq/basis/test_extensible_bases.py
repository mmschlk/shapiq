"""Comprehensive tests for the extensible game basis system, index bases, and canonical interactions."""

from dataclasses import dataclass, field
from typing import ClassVar, override

import jax
import jax.numpy as jnp
import pytest
from flextype import cast as flex_cast
from ndlike import jax_functions as jf
from ndlike.protected_axis.jax import JaxAxisProtected

from shapiq.basis import (
    BERNOULLI,
    COALITION,
    FOURIER,
    MOEBIUS,
    Basis,
    BernoulliBasis,
    CoalitionBasis,
    FinitePlayerBasis,
    WeightedBanzhafBasis,
    coefficients_for,
    register_coefficients,
    register_transform,
)
from shapiq.game import (
    CastGame,
    DenseCoalitionGame,
    DenseFourierGame,
    DenseGame,
    DenseMoebiusGame,
    FinitePlayerGame,
    SparseBasisGame,
    SparseCoalitionGame,
    SparseFourierGame,
    SparseGame,
    SparseMoebiusGame,
    register_dense_game,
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


def test_finite_players_interactions_canonical_order_and_correspondence():
    players = FinitePlayers(4)
    pairs = players.interactions(order=2)
    pair_tuples = [tuple(int(i) for i in jnp.flatnonzero(row)) for row in pairs]
    assert pair_tuples == [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    assert players.interactions(order=0).shape == (1, 4)
    assert jnp.array_equal(players.interactions(order=1), jnp.eye(4, dtype=bool))
    assert players.interactions(order=5).shape == (0, 4)
    assert jnp.array_equal(players.interactions(min_order=1, max_order=2), subset_patterns(4, 1, 2))

    with pytest.raises(ValueError, match="nonnegative"):
        players.interactions(order=-1)
    with pytest.raises(TypeError, match="not both"):
        players.interactions(order=1, min_order=0)

    table = jax.random.normal(jax.random.key(7), (2, 16))
    game = DenseCoalitionGame(table, players)
    for basis in (COALITION, MOEBIUS, FOURIER, WeightedBanzhafBasis(0.3), BERNOULLI):
        for order in range(5):
            terms = players.interactions(order=order)
            order_vals = game.coefficients(order=order, basis=basis)
            assert order_vals.shape == (2, len(terms))
            pointwise = jnp.moveaxis(game.coefficients(terms[:, None], basis=basis), 0, -1)
            assert jnp.allclose(order_vals, pointwise, atol=1e-5)
            if order == 2:
                assert jnp.allclose(
                    order_vals[..., 0],
                    game.coefficients(terms[0], basis=basis),
                    atol=1e-5,
                )


def test_one_player_weighted_banzhaf_reconstruction_and_empty_vs_empty_value():
    players = FinitePlayers(1)
    source = DenseCoalitionGame(jnp.array([0.0, 1.0]), players)
    computer = ExactComputer.from_game(source)

    wb = computer(WeightedBanzhafIndex(p=0.3, max_order=1))
    assert isinstance(wb, SparseBasisGame)
    assert isinstance(wb.storage_basis, WeightedBanzhafBasis)
    assert wb.default_coefficient_basis is wb.storage_basis
    assert jnp.allclose(wb.values, jnp.array([0.3, 1.0]), atol=1e-6)
    assert jnp.allclose(wb.coefficients(order=0), jnp.array([0.3]), atol=1e-6)
    assert jnp.allclose(wb.coefficients(order=1), jnp.array([1.0]), atol=1e-6)
    assert jnp.allclose(wb.empty_value(), jnp.array(0.0), atol=1e-6)
    assert jnp.allclose(wb(subset_patterns(1)), jnp.array([0.0, 1.0]), atol=1e-6)


@pytest.mark.parametrize(
    "index",
    [
        WeightedBanzhafIndex(p=0.3, max_order=4),
        BanzhafIndex(max_order=4),
        ShapleyInteractionIndex(max_order=4),
        AlphaBetaIndex(alpha=2.0, beta=3.0, max_order=4),
    ],
)
def test_full_order_index_games_reconstruct_original_game(index):
    players = FinitePlayers(4)
    tables = jax.random.normal(jax.random.key(42), (2, 16))
    source = DenseCoalitionGame(tables, players)
    computer = ExactComputer.from_game(source)

    approx = computer(index)
    all_sets = subset_patterns(4)
    reconstructed = approx(all_sets[:, None])
    assert jnp.allclose(reconstructed, source(all_sets[:, None]), atol=1e-4)
    assert jnp.allclose(
        approx.moebius_coefficients(all_sets[:, None]),
        source.moebius_coefficients(all_sets[:, None]),
        atol=1e-4,
    )


def test_weighted_banzhaf_truncation_is_l2_optimal_fbii_and_sii_gives_ksii():
    # 3-player AND game v(x) = x1 * x2 * x3
    players = FinitePlayers(3)
    table = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    source = DenseCoalitionGame(table, players)
    computer = ExactComputer.from_game(source)
    all_sets = subset_patterns(3)

    # 1. Banzhaf (p=0.5, k=1): uniform L2-optimal 1-additive surrogate -> [-0.25, 0, 0.25, 0.5]
    bii1 = computer(BanzhafIndex(max_order=1))
    assert jnp.allclose(bii1.coefficients(order=0), jnp.array([0.125]), atol=1e-6)
    assert jnp.allclose(bii1.coefficients(order=1), jnp.array([0.25, 0.25, 0.25]), atol=1e-6)
    assert jnp.allclose(bii1.contributions(), jnp.array([0.25, 0.25, 0.25]), atol=1e-6)
    assert jnp.allclose(bii1.empty_value(), jnp.array(-0.25), atol=1e-6)
    assert jnp.allclose(bii1.full_value(), jnp.array(0.5), atol=1e-6)

    # 2. Weighted Banzhaf (p=0.3, k=2): residual v - g is mu_p-orthogonal to all |U| <= 2 unanimity games!
    p = 0.3
    wb2 = computer(WeightedBanzhafIndex(p=p, max_order=2))
    residual = source(all_sets) - wb2(all_sets)
    sizes = jnp.sum(all_sets, axis=-1)
    mu_p = (p**sizes) * ((1 - p) ** (3 - sizes))
    for u in subset_patterns(3, 0, 2):
        unanimity = (~jnp.any(u[None, :] & ~all_sets, axis=-1)).astype(jnp.float32)
        assert jnp.isclose(jnp.sum(mu_p * residual * unanimity), 0.0, atol=1e-5)

    # 3. SII (k=2) in Bernoulli basis: preserves v(N) - v(empty) and Möbius readout equals k-SII!
    sii2 = computer(ShapleyInteractionIndex(max_order=2))
    assert isinstance(sii2.default_coefficient_basis, BernoulliBasis)
    assert jnp.isclose(sii2.full_value() - sii2.empty_value(), 1.0, atol=1e-5)
    # For x1*x2*x3: I^SII({i}) = 1/3, I^SII({i,j}) = 1/2 -> k-SII m({i,j})=1/2, m({i})=1/3 - 2*(1/2)*(1/2) = -1/6
    assert jnp.allclose(sii2.coefficients(order=1), jnp.full((3,), 1.0 / 3.0), atol=1e-5)
    assert jnp.allclose(sii2.coefficients(order=2), jnp.full((3,), 0.5), atol=1e-5)
    assert jnp.allclose(sii2.moebius_coefficients(order=1), jnp.full((3,), -1.0 / 6.0), atol=1e-5)
    assert jnp.allclose(sii2.moebius_coefficients(order=2), jnp.full((3,), 0.5), atol=1e-5)

    # 4. ShapleyValueIndex stays zero-empty SparseMoebiusGame.
    sv = computer(ShapleyValueIndex())
    assert isinstance(sv, SparseMoebiusGame)
    assert sv.default_coefficient_basis.matches(MOEBIUS)
    assert jnp.isclose(sv.empty_value(), 0.0)
    assert jnp.isclose(sv.full_value(), 1.0)


def test_weighted_banzhaf_p_to_q_query_and_gradient():
    players = FinitePlayers(1)
    # 1-player game storing only singleton 1 in WB(p=0.25): v(x) = x - 0.25.
    # In WB(q): empty coeff = q - 0.25, singleton coeff = 1.
    wb_game = SparseBasisGame(
        values=jnp.array([1.0]),
        players=players,
        interactions=jnp.array([[True]]),
        basis=WeightedBanzhafBasis(0.25),
        additivity=1,
    )
    empty = jnp.array([False])
    assert jnp.isclose(wb_game.coefficients(empty, basis=WeightedBanzhafBasis(0.75)), 0.5)
    assert jnp.isclose(
        jax.jit(lambda g, q: g.coefficients(empty, basis=WeightedBanzhafBasis(q)))(wb_game, 0.75),
        0.5,
    )
    # Gradient wrt q must be 1.0 even when q == p!
    grad_fn = jax.grad(lambda q: wb_game.coefficients(empty, basis=WeightedBanzhafBasis(q)))
    assert jnp.isclose(grad_fn(0.75), 1.0)
    assert jnp.isclose(grad_fn(0.25), 1.0)

    # Same on a DenseGame storing WeightedBanzhafBasis(0.25):
    @register_dense_game
    @dataclass(slots=True, frozen=True, weakref_slot=True)
    class _DenseWB025(DenseGame[int, jax.Array, "_DenseWB025"]):
        storage_basis: ClassVar[FinitePlayerBasis] = WeightedBanzhafBasis(0.25)

    dense_wb = _DenseWB025(jnp.array([0.0, 1.0]), players)
    assert jnp.isclose(dense_wb.coefficients(empty, basis=WeightedBanzhafBasis(0.75)), 0.5)


def test_batched_bases_vmap_and_sum_reduction_default_basis():
    players = FinitePlayers(2)
    # 1. vmap over batched BERNOULLI works without rank errors.
    batched_bernoulli = jf.jax_broadcast_to(BERNOULLI, (3,))
    moments = jax.vmap(lambda b: b.moments(2, jnp.float32))(batched_bernoulli)
    assert moments.shape == (3, 3)

    # 2. Batched query basis enlarges scalar game cleanly for both explicit and order queries.
    table = DenseCoalitionGame(jnp.array([0.0, 1.0, 2.0, 5.0]), players)
    p_batch = WeightedBanzhafBasis(jnp.array([0.2, 0.5, 0.8]))
    assert table.coefficients(jnp.array([False, False]), basis=p_batch).shape == (3,)
    assert table.coefficients(order=1, basis=p_batch).shape == (3, 2)
    batched_coal = jf.jax_broadcast_to(COALITION, (3,))
    wrapped = 2.0 * table + 1.0
    assert wrapped.coefficients(jnp.array([True, False]), basis=batched_coal).shape == (3,)
    assert wrapped.coefficients(order=1, basis=batched_coal).shape == (3, 2)

    # 3. SumReductionGame preserves shared basis axis (including transposed size-1 axis)
    #    and falls back to MOEBIUS when p varies along the reduced axis.
    values = jnp.ones((2, 3, 2), dtype=jnp.float32)
    interactions = jnp.array([[True, False], [False, True]])
    wb_shared = SparseBasisGame(
        values=values,
        players=players,
        interactions=interactions,
        basis=WeightedBanzhafBasis(jnp.array([[0.2, 0.5, 0.8]])),  # shape (1, 3)
        additivity=1,
    )
    summed_axis0 = wb_shared.sum(axis=0)
    assert isinstance(summed_axis0.default_coefficient_basis, WeightedBanzhafBasis)
    assert summed_axis0.default_coefficient_basis.shape == (3,)
    assert jnp.allclose(summed_axis0.default_coefficient_basis.p, jnp.array([0.2, 0.5, 0.8]))

    summed_axis1 = wb_shared.sum(axis=1)
    assert summed_axis1.default_coefficient_basis.matches(MOEBIUS)


def test_regression_fourier_grad_duplicate_overflow_and_int8_wrappers():
    # 1. Fourier gradient at 0 must be 0.5 (not 1.0 from raw jax.grad(ldexp)).
    players = FinitePlayers(1)
    g_grad = jax.grad(
        lambda x: DenseCoalitionGame(jnp.array([x, -x]), players).coefficients(
            jnp.array([False]), basis=FOURIER
        )
    )
    assert jnp.isclose(g_grad(0.0), 0.0)
    g_grad1 = jax.grad(
        lambda x: DenseCoalitionGame(jnp.array([x, 0.0]), players).coefficients(
            jnp.array([False]), basis=FOURIER
        )
    )
    assert jnp.isclose(g_grad1(0.0), 0.5)

    # 1b. Dense Coalition->Fourier halves before adding (no float16 overflow on [40000, 40000]).
    f16_const = DenseCoalitionGame(jnp.array([40000.0, 40000.0], dtype=jnp.float16), players)
    assert jnp.array_equal(
        DenseFourierGame.from_game(f16_const).values,
        jnp.array([40000.0, 0.0], dtype=jnp.float16),
    )

    # 1c. JIT-compiled multi-step float16 pow2 scaling (exponent +/-16) preserves primal and grad at 0.
    p16 = FinitePlayers(16)
    full16 = jnp.ones((1, 16), dtype=bool)
    f16_sparse_m = SparseMoebiusGame(
        values=jnp.array([2.0**8], dtype=jnp.float16),
        interactions=full16,
        players=p16,
        additivity=16,
    )
    assert jnp.array_equal(
        jax.jit(lambda g: g.coefficients(full16[0], basis=FOURIER))(f16_sparse_m),
        jnp.array(2.0**-8, dtype=jnp.float16),
    )
    jit_grad16 = jax.jit(
        jax.grad(
            lambda x: SparseMoebiusGame(
                values=jnp.array([x], dtype=jnp.float16),
                interactions=full16,
                players=p16,
                additivity=16,
            ).coefficients(full16[0], basis=FOURIER)
        )
    )
    assert jnp.array_equal(jit_grad16(jnp.float16(0.0)), jnp.float16(2.0**-16))

    # 2. Duplicate float16 coeffs with float32 WB parameter accumulate without float16 overflow.
    dup = SparseBasisGame(
        values=jnp.array([40000.0, 40000.0], dtype=jnp.float16),
        players=players,
        interactions=jnp.array([[True], [True]]),
        basis=WeightedBanzhafBasis(jnp.float32(0.5)),
        additivity=1,
    )
    assert dup.dtype == jnp.float32
    assert jnp.isclose(dup.coefficients(jnp.array([True])), 80000.0)
    dense_dup = DenseCoalitionGame.from_game(dup)
    assert jnp.allclose(dense_dup.values, jnp.array([-40000.0, 40000.0]))

    # 3. int8 [-128, 127] wrapped in wider cast/affine/div does not overflow Möbius difference.
    @dataclass(frozen=True, slots=True, weakref_slot=True)
    class _Int8Game(FinitePlayerGame[int, jax.Array], JaxAxisProtected["_Int8Game"]):
        table: jax.Array
        _players: FinitePlayers[int]
        protected_axes: ClassVar[dict[str, int]] = {"table": 1}

        @property
        @override
        def players(self) -> FinitePlayers[int]:
            return self._players

        @property
        @override
        def dtype(self) -> jnp.dtype:
            return self.table.dtype

        @coefficients_for(CoalitionBasis)
        def _coalition(self, coalition: jax.Array) -> jax.Array:
            idx = coalition[..., 0].astype(jnp.int32)
            return self.table[idx]

    i8 = _Int8Game(jnp.array([-128, 127], dtype=jnp.int8), players)
    assert jnp.isclose(CastGame(i8, jnp.float32).moebius_coefficients(order=1)[0], 255.0)
    assert jnp.isclose((i8 + jnp.float32(0.5)).moebius_coefficients(order=1)[0], 255.0)
    assert jnp.isclose((i8 / 2).moebius_coefficients(order=1)[0], 127.5)


def test_sparse_basis_game_casts_validation_and_abstract_base():
    players = FinitePlayers(3)
    table = DenseCoalitionGame(
        jnp.array([1.0, 2.0, -1.0, 4.0, 0.5, 3.0, 2.5, 7.0], dtype=jnp.float32), players
    )
    computer = ExactComputer.from_game(table)
    wb = computer(WeightedBanzhafIndex(p=0.35, max_order=3))
    sii = computer(ShapleyInteractionIndex(max_order=3))
    all_sets = subset_patterns(3)

    for src in (wb, sii):
        for target_cls in (
            DenseCoalitionGame,
            DenseMoebiusGame,
            DenseFourierGame,
            SparseCoalitionGame,
            SparseMoebiusGame,
            SparseFourierGame,
        ):
            converted = flex_cast(src, target_cls)
            assert isinstance(converted, target_cls)
            assert jnp.allclose(converted(all_sets), table(all_sets), atol=1e-4)

    # Abstract SparseGame cannot be instantiated directly.
    with pytest.raises(TypeError):
        SparseGame(  # type: ignore[abstract]
            values=jnp.array([1.0]),
            players=FinitePlayers(1),
            interactions=jnp.array([[True]]),
        )

    # Enlarging basis batch is rejected at construction.
    with pytest.raises(ValueError, match="broadcast"):
        SparseBasisGame(
            values=jnp.array([1.0]),
            players=FinitePlayers(1),
            interactions=jnp.array([[True]]),
            basis=WeightedBanzhafBasis(jnp.array([0.2, 0.8])),
        )


def test_custom_user_defined_basis_and_external_registration():
    """A brand-new basis works across all games and wrappers with zero edits to shapiq.game."""
    _BATCH = jnp.empty((0,), dtype=jnp.uint8)

    @dataclass(frozen=True, slots=True, weakref_slot=True)
    class _CoMoebiusBasis(FinitePlayerBasis, JaxAxisProtected["_CoMoebiusBasis"]):
        """Dual/reverse-Möbius basis: v(S) = sum_T c(T) * 1[T & S == empty]."""

        _batch: jax.Array = field(default_factory=lambda: _BATCH, kw_only=True, repr=False)
        protected_axes: ClassVar[dict[str, int]] = {"_batch": 1}
        preserves_additivity: ClassVar[bool] = True
        requires_inexact: ClassVar[bool] = False
        is_singleton: ClassVar[bool] = True

        @override
        def basis_value(self, interactions: jax.Array, coalitions: jax.Array) -> jax.Array:
            return ~jnp.any(interactions & coalitions[..., None, :], axis=-1)

    COMOEBIUS = _CoMoebiusBasis()
    _CoMoebiusBasis._singleton_instance = COMOEBIUS

    assert isinstance(COMOEBIUS, Basis)
    assert isinstance(COMOEBIUS, FinitePlayerBasis)

    @register_transform(CoalitionBasis, _CoMoebiusBasis)
    def _coal_to_comoeb(game, eval_coal, interactions, *, src_basis, dst_basis, max_order=None):
        del src_basis, dst_basis, max_order
        n = game.n_players
        all_s = subset_patterns(n)
        # c(T) = sum_{S >= N \ T} (-1)**(|S| - (n - |T|)) v(S)
        evals = eval_coal(all_s.reshape(1 << n, *(1,) * game.ndim, n))
        target_batch = jnp.broadcast_shapes(game.shape, interactions.shape[:-1])
        comp = ~interactions  # N \ T
        sup = ~jnp.any(comp[None, ...] & ~all_s[:, *(None,) * (interactions.ndim - 1), :], axis=-1)
        diff = (
            jnp.sum(all_s, axis=-1)[:, *(None,) * (interactions.ndim - 1)]
            - jnp.sum(comp, axis=-1)[None, ...]
        )
        signs = jnp.where((diff & 1) == 0, 1, -1)
        weights = jnp.where(sup, signs, 0)
        return jf.jax_sum(
            jf.jax_multiply(
                jf.jax_broadcast_to(
                    evals.reshape(1 << n, *(1,) * (len(target_batch) - game.ndim), *game.shape),
                    (1 << n, *target_batch),
                ),
                jnp.broadcast_to(weights, (1 << n, *target_batch)),
            ),
            axis=0,
        )

    @register_transform(_CoMoebiusBasis, CoalitionBasis)
    def _comoeb_to_coal(game, eval_cm, coalitions, *, src_basis, dst_basis, max_order=None):
        del src_basis, dst_basis, max_order
        n = game.n_players
        all_t = subset_patterns(n)
        cm_vals = eval_cm(all_t.reshape(1 << n, *(1,) * game.ndim, n))
        cm_vals = cm_vals.reshape(1 << n, *(1,) * (coalitions.ndim - 1), *game.shape)
        disjoint = ~jnp.any(
            all_t[:, *(None,) * (coalitions.ndim - 1), :] & coalitions[None, ...], axis=-1
        )
        return jf.jax_sum(jf.jax_multiply(cm_vals, disjoint), axis=0)

    players = FinitePlayers(3)
    table = DenseCoalitionGame(jnp.array([1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 10.0]), players)
    all_sets = subset_patterns(3)

    # 1. Works on DenseCoalitionGame (1-hop) AND DenseMoebiusGame (2-hop MOEBIUS->COALITION->COMOEBIUS)!
    cm_from_coal = table.coefficients(all_sets, basis=COMOEBIUS)
    cm_from_moeb = DenseMoebiusGame.from_game(table).coefficients(all_sets, basis=COMOEBIUS)
    assert jnp.allclose(cm_from_coal, cm_from_moeb, atol=1e-5)

    # 2. SparseBasisGame in COMOEBIUS reconstructs the original game in O(nnz) via basis_value!
    sparse_cm = SparseBasisGame(
        values=cm_from_coal,
        players=players,
        interactions=all_sets,
        basis=COMOEBIUS,
        additivity=3,
    )
    assert sparse_cm.default_coefficient_basis.matches(COMOEBIUS)
    assert jnp.allclose(sparse_cm(all_sets), table(all_sets), atol=1e-5)
    assert jnp.allclose(
        sparse_cm.moebius_coefficients(all_sets), table.moebius_coefficients(all_sets), atol=1e-5
    )

    # 3. Wrappers (AffineGame, CastGame) forward COMOEBIUS with zero edits!
    shifted = 2.0 * sparse_cm + 5.0
    assert shifted.default_coefficient_basis.matches(COMOEBIUS)
    assert jnp.allclose(
        shifted.coefficients(all_sets),
        (2.0 * table + 5.0).coefficients(all_sets, basis=COMOEBIUS),
        atol=1e-5,
    )

    # 4. External @register_coefficients on a custom game class works seamlessly!
    @dataclass(frozen=True)
    class _ExternalCoMoebiusGame(FinitePlayerGame[int, jax.Array]):
        coeffs: jax.Array
        _players: FinitePlayers[int]

        @property
        @override
        def players(self) -> FinitePlayers[int]:
            return self._players

        @property
        @override
        def shape(self) -> tuple[int, ...]:
            return ()

    @register_coefficients(_ExternalCoMoebiusGame, _CoMoebiusBasis)
    def _ext_cm(game: _ExternalCoMoebiusGame, interaction: jax.Array) -> jax.Array:
        idx = jnp.sum(interaction.astype(jnp.int32) * (1 << jnp.arange(game.n_players)), axis=-1)
        return game.coeffs[idx]

    ext_game = _ExternalCoMoebiusGame(cm_from_coal, players)
    assert jnp.allclose(ext_game(all_sets), table(all_sets), atol=1e-5)

# Extensible Game Bases, Parameterized Basis Instances, and Per-Game Default Coefficient Bases

**Status: Accepted.** Refines [ADR 0012](0012-finite-game-bases-and-additivity.md) by replacing the closed `Basis` enum and fixed per-basis abstract hooks with an extensible `shapiq.basis` hierarchy, parameterized basis instances, declarative coefficient/transform registrations, and per-game `default_coefficient_basis`.

## Decision

### 1. `Basis` → `FinitePlayerBasis` Hierarchy and Parameterized Instances

Mirroring `Game` → `FinitePlayerGame` and `Players` → `FinitePlayers`:

- `Basis` (`shapiq.basis.base`) is a minimal, domain-agnostic root class with no discrete set-function assumptions, leaving room for future continuous-player bases. `Game[C, V]` remains basis-agnostic.
- `FinitePlayerBasis(Basis, JaxLike[Any])` (`shapiq.basis.finite`) is the discrete linear basis hierarchy for finite-player games. Parameter-free singletons (`COALITION`, `MOEBIUS`, `FOURIER`, `BERNOULLI`) and parameterized families (`WeightedBanzhafBasis(p)`, `BetaBasis(alpha, beta)`) are `JaxAxisProtected` instances whose parameters broadcast, slice, and trace under `jax.jit` / `jax.vmap`.
- **Classes in registrations, instances in calls**: all decorators register on basis classes (`MoebiusBasis`, `WeightedBanzhafBasis`, ...), while call sites pass basis instances (`MOEBIUS`, `WeightedBanzhafBasis(0.3)`).

### 2. Strict `eval` vs. `coefficients` Nomenclature and `default_coefficient_basis`

- `eval(coalition)` / `__call__(coalition)` always evaluates coalition values (`COALITION`).
- `moebius_coefficients(...)` and `contributions()` always read Möbius coordinates (`MOEBIUS`). Cherry-picked shorthands for other bases (such as `fourier_coefficients`) are dropped.
- `coefficients(interaction | order=..., *, basis=None)` defaults to `self.default_coefficient_basis` (which defaults to `MOEBIUS` on `FinitePlayerGame` and coalition-stored games, and to `self.storage_basis` on interaction-basis materialized games).
- `FinitePlayers.interactions(order=k)` defines the public canonical interaction mask order (increasing little-endian bitmask value over local player positions) matching the trailing axis of `game.coefficients(order=k)`.

### 3. Declarative Two-Family Registries (No `*DefinedGame` Mixins)

`CoalitionDefinedGame`, `MoebiusDefinedGame`, `FourierDefinedGame`, and the six fixed `_*_bool` / `_*_packed` hooks are replaced by two symmetric registration families:

- **Game-level implementations**: `@coefficients_for(BasisCls, encoding=...)`, `@order_coefficients_for(BasisCls)`, `@register_coefficients(GameCls, BasisCls, encoding=...)`, and wrapper forwarding hooks `_forward_coefficients` / `_forward_order_coefficients`. Both `bool` and packed `uint8` encodings are adapted automatically when only one encoding is registered. A lightweight metaclass `__call__` check enforces at instantiation that concrete `FinitePlayerGame` subclasses provide at least one basis implementation without overriding `__new__` (preserving `ndlike`'s structural reconstruction fast path).
- **Basis-to-basis transforms**: `@register_transform(Src, Dst)` (pointwise), `@register_sparse_transform(Src, Dst)` ($O(\text{nnz})$), and `@register_dense_transform(Src, Dst)` ($O(n 2^n)$ Kronecker). Query resolution routes direct kernel → wrapper forwarding → instance-aware shortest transform path through parameter-free singleton hubs (`COALITION`, `MOEBIUS`, `FOURIER`, `BERNOULLI`).

### 4. `SparseBasisGame`, Faithful Index Result Bases, and Scoped `flextype.cast`

- `SparseGame` gains `storage_basis` (distinct from `default_coefficient_basis`) and a concrete `SparseBasisGame` subclass storing any `FinitePlayerBasis` (including batched `WeightedBanzhafBasis(p)` and `BetaBasis(alpha, beta)`), while `SparseCoalitionGame`, `SparseMoebiusGame`, `SparseFourierGame` and `DenseCoalitionGame`, `DenseMoebiusGame`, `DenseFourierGame` remain typed parameter-free subclasses and `flextype.cast` targets.
- `WeightedBanzhafIndex` / `BanzhafIndex` (`min_order=0`) build `SparseBasisGame` in `WeightedBanzhafBasis(p)` (exact $L^2(\mu_p)$-optimal $k$-additive surrogate whose Möbius readout is $\text{FBII}_p$); `ShapleyInteractionIndex` builds in `BERNOULLI` (whose Möbius readout is $k$-SII); `AlphaBetaIndex` builds in `BetaBasis(alpha, beta)`; `ShapleyValueIndex` (`min_order=1, max_order=1`) stays a zero-empty `SparseMoebiusGame`.
- `flextype.cast` wires only relevant materialized conversions (core dense/sparse layout and basis transforms, `SparseBasisGame → Dense*` when a dense transform exists, and ordinary `FinitePlayerGame → Dense*` materializers so `FinitePlayerGame → Sparse*` chains remain reachable). Parameter-to-parameter casts (such as `p1 → p2`) are omitted from `flextype.cast` and resolved on demand through the coefficient transform hub if queried.

## Trade-Off

Replacing static abstract methods (`_coalition_bool` / `_moebius_bool` / `_fourier_bool`) with declarative `@coefficients_for` / `@register_coefficients` registrations moves the "at least one basis implemented" check from static type checkers to instantiation time, in exchange for eliminating `CoalitionDefinedGame`/`MoebiusDefinedGame`/`FourierDefinedGame`, supporting multi-basis games and parameterized bases without class explosion, and letting external code add new bases and game fast paths without modifying `shapiq.game`.

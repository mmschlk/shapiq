# shapiq Context

## Language

**Game**:
A JAX-like batch of cooperative games, mapping admissible **Coalitions** to **Values**. Games are always batched objects, including the zero-dimensional batch shape `()`. Their logical shape describes the game batch. The **Players** shape broadcasts to that shape without enlarging it. Indexing selects games; calling evaluates coalitions with logical batch broadcasting. Explanation results are also games.
_Avoid_: explanation container, model wrapper as the general abstraction

**Player**:
An explainable unit whose participation is represented in a **Coalition**.
_Avoid_: feature when the player need not be a model feature

**Players**:
A JAX-like batch of player sets. Its logical shape excludes each set's internal structure. `Players[C]` declares compatible coalition representations and checks whole-batch admissibility as one boolean, normally using type, dtype, internal shape, and logical batch broadcasting metadata. A **Game** delegates this check with its own batch shape.
_Avoid_: player axis when referring to the player-set batch

**Coalition**:
A selection of players from a player set. Coalition representations and their internal axes are defined by the compatible **Players** type. Representations may be batched; for example, a boolean JAX array can use its final axis for player membership and its leading axes for the coalition batch.
_Avoid_: mandatory CoalitionArray container, sample when referring to arbitrary coalitions

**Empty Coalition**:
The **Coalition** containing no players. Its game value is not assumed to be zero.
_Avoid_: zero value as a synonym for the empty-coalition value

**Full Coalition**:
The **Coalition** containing every player in the current player set, also called the grand coalition. For finite players, this need not include every ID in the **Latent Player Space**.
_Avoid_: full latent player space when referring to the current player set

**Latent Player Space**:
The shared, zero-based ID space of a `FinitePlayers` batch, with size `latent_n_players`. It may contain IDs absent from every current player set. Local coalitions use positions within each set; latent coalitions use positions indexed directly by player ID. Removing players or selecting player sets preserves the latent space.
_Avoid_: union of currently referenced IDs, local player count

**Latent Players**:
The shared, read-only metadata catalog for a **Latent Player Space**, represented by `LatentPlayers[P]`. It exposes a one-dimensional sequence over array-like storage: integer indexing retrieves one player; slices and one-dimensional boolean filters produce catalogs. Explicit array-like backings retain NumPy, JAX, or ndlike storage; Python lists and other non-array iterables use one-dimensional NumPy object storage. Catalog equality and hashing use identity, not contents.
_Avoid_: player-set batch, dynamic JAX data, deeply immutable arbitrary objects

**Value**:
The output assigned by a **Game** to a **Coalition**, represented by a JAX array or `JaxLike` structured value (`Value` / `JaxValue`). Its logical `shape` is the broadcasted game/coalition batch; representations hide internal value axes. Ordinary JAX arrays therefore represent batches of scalar values. A value has a **Zero-Player Game** interpretation without needing to be stored as a game object.
_Avoid_: prediction when the game's value space differs from model output

**Zero-Player Game**:
A **Game** whose sole coalition is the empty coalition, assigned a specified **Value**. The value need not be zero.
_Avoid_: zero-valued game

**Game Transformation**:
A function producing a **Game** or **Partial Game**, potentially changing player sets or coalition values. Its inputs can be adapted through game-preserving **Casts**, and it applies to partial games through **Lifting**.
_Avoid_: explainer as a separate core object

**Game Family**:
A semantic or representation-based category of games. Storage-independent capability interfaces describe semantic guarantees; concrete game types specify storage and available operations. A parameterized family with missing inputs is a **Partial Game**.
_Avoid_: assuming that mathematical capability determines memory layout

**K-Additivity**:
For a finite game with suitable additive values, the property that all Möbius coefficients above order `k` vanish. Every `FinitePlayerGame` exposes `additivity()` (returning a static upper bound without evaluating coalitions when known, or computing the exact order otherwise) and basis coefficients through `coefficients`. `KnownAdditivity` identifies games with an evaluation-free static additivity bound (stored as `_additivity` on direct subclasses and propagated by lazy wrappers), so `isinstance(game, KnownAdditivity)` checks for fast `additivity()` without triggering coalition evaluation. An empty-coalition coefficient is allowed.
_Avoid_: maximum coalition size, storage layout, separate nominal `KAdditiveGame` / `autocast` hierarchy

**Möbius Coefficient**:
The coefficient assigned to an interaction in the unique expansion of a finite **Game** as a sum of unanimity games. A coalition's value is the sum of the coefficients of all its subsets; the empty interaction's coefficient equals the empty-coalition value.
_Avoid_: assuming a representation's stored values are Möbius coefficients regardless of its basis

**1-Additive Game**:
A finite **Game** with `additivity() <= 1`, whose coalition value is its empty-coalition value plus the sum of the participating players' singleton **Möbius Coefficients** (`contributions()`). The empty-coalition value may be nonzero.
_Avoid_: singleton evaluations as a synonym for contributions when the empty-coalition value is nonzero

**Additive Game**:
A **1-Additive Game**, allowing a nonzero empty-coalition value and exposing per-player singleton Möbius coefficients through `contributions()` (equivalent to `moebius_coefficients(order=1)`). This project's usage includes a constant offset (a modular set function); zero-empty is a separate property.
_Avoid_: assuming additivity implies zero empty value, assuming every additive game is a Shapley game of a particular source

**Shapley Game**:
The 1-additive **Game** (materialized as a `SparseMoebiusGame` with `_additivity = 1`) produced by a Shapley **Game Transformation**: each singleton Möbius coefficient is that player's Shapley value in the source game. It preserves the source player set and has empty-coalition value zero. Its grand-coalition value equals the source's grand-coalition value minus its empty-coalition value.
_Avoid_: Shapley value array as the core result type

**Game Cast**:
A change of representation or basis that preserves the mathematical **Game**, including its players and coalition values (for example, between `DenseCoalitionGame`, `DenseMoebiusGame`, `DenseFourierGame`, and their `Sparse*` counterparts via `flextype.cast`). A basis conversion may require substantial computation; a value can be interpreted as a **Zero-Player Game**.
_Avoid_: cast for player removal, estimation, or value-changing transformations

**Game View**:
A constant-time, storage-sharing **Game Cast** exposing another interface to the same mathematical game.
_Avoid_: assuming every game cast is a view

**Game Basis**:
An instance of a `Basis` subclass (for finite games, `FinitePlayerBasis` in `shapiq.basis`, including singletons `COALITION`, `MOEBIUS`, `FOURIER`, `BERNOULLI` and parameterized families such as `WeightedBanzhafBasis(p)` and `BetaBasis(alpha, beta)`). Every `FinitePlayerGame` exposes `eval` (always `COALITION`), `moebius_coefficients` / `contributions` (always `MOEBIUS`), and `coefficients` (defaulting to `default_coefficient_basis`), while materialized `DenseGame` and `SparseGame` representations expose `storage_basis`.
_Avoid_: confusing a basis element with its coefficient, confusing `storage_basis` with `default_coefficient_basis`, baking discrete bases into the universal `Game` or `Basis` base classes

**Reduction**:
Supplying the missing input appropriate to an object: family parameters for a **Partial Game**, or a **Coalition** for a **Game**, to obtain the next result. Calling an object denotes its default reduction.
_Avoid_: assuming all reductions take the same argument types

**Partial**:
A reusable suspended computation stage with an immediate result type. Each concrete family supplies its own call signature and a deferred `map` that repackages that same family with a new result type. Calling executes one **Reduction** stage, possibly returning another partial with its own signature; a zero-parameter partial defers work until explicitly called.
_Avoid_: automatic currying, flattened parameter stages

**Partial Game**:
A parameterized or deferred family of related game batches, represented by concrete **Partial** families and supporting game operations through explicit **Lifting**, not a separate runtime class.
_Avoid_: game with missing coalition evaluations, explanation state

**Lifting**:
Extending a **Game Transformation** over explicitly selected **Partial** stages using their `map` methods. Nested mapping preserves the concrete family and call signature at each level; the transformation's result is inserted intact, including any new partial stages.
_Avoid_: automatic stack traversal, forcing or flattening the partial stack, guessing arguments shared by different stages

**Protected Axis**:
A representation-internal axis hidden from a game's or player set's logical batch shape by ndlike. Concrete representations may protect player, interaction, and value axes while exposing array operations over batch axes.
_Avoid_: treating representation axes as game batch axes

**Explanation**:
An interpretation of a transformed **Game**, such as reading singleton values from a **Shapley Game**. Convenience accessors or visualization may expose those values without defining a separate core result type.
_Avoid_: ExplanationArray as the universal transformation result

**Interaction Index**:
A mathematical rule for attributing effects to interactions among players. In the game-centered API, the rule determines a **Game Transformation** and the interpretation of its resulting game; algorithm choice determines how that result is computed or estimated.
_Avoid_: coupling an index to one algorithm or storage representation

**Explained Data**:
The inputs a local explanation game explains (`x_explain`) and its **Background**, kept unchanged in the model's own format, such as a DataFrame or tensor, with the shape `(*batch, *input_shape)`. Their batch axes form the game batch; the input axes are never touched.
_Avoid_: assuming explained data is a JAX array

**Background**:
What the inputs outside a **Coalition** are compared against: baselines, each its own game; background rows on a sample axis, averaged; or an in-context learner's context.
_Avoid_: assuming background rows are always averaged

**Masker**:
A static strategy turning a **Coalition** into model inputs in the format of the **Explained Data**, and combining the values of the samples it creates. It belongs to masking games only; explanations that do not fill in features, such as recontextualization, have none.
_Avoid_: imputer when referring to the whole coalition-to-input step

**Recontextualization**:
Removing a **Coalition**'s absent features from an in-context learner's data instead of filling them in: the model, such as TabPFN, is contextualized on the **Background** restricted to the coalition's features and predicts the explained rows restricted alike. The empty coalition has nothing to contextualize on: its value is the prior of the background targets, their mean or class frequencies. It has no **Masker**.
_Avoid_: imputation when no feature values are filled in

"""Declarative basis coefficient and transform registries for finite games."""

import inspect
import math
import weakref
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from types import FunctionType
from typing import TYPE_CHECKING, Any, Literal, cast

import jax
import jax.numpy as jnp
from jaxtyping import Bool, Float, Shaped
from ndlike import jax_functions as jf
from ndlike.jax_like import JaxLike

from shapiq.coalition import FiniteCoalition
from shapiq.coalition.coalition import pack_bool_coalition, unpack_bool_coalition
from shapiq.errors import BasisTransformUnavailableError
from shapiq.value import Value
from shapiq.value.value import JaxValue

from .finite import FinitePlayerBasis

if TYPE_CHECKING:
    from shapiq.game.finite import FinitePlayerGame

type Encoding = Literal["bool", "packed", "both"]

_VALID_ENCODINGS: frozenset[str] = frozenset({"bool", "packed", "both"})


@dataclass(frozen=True, slots=True)
class _CoeffEntry:
    fn: Callable[..., Any]
    encoding: Encoding
    takes_basis: bool


@dataclass(frozen=True, slots=True)
class _OrderEntry:
    fn: Callable[..., Any]
    takes_basis: bool


# Game-level direct registries:
# _COEFF_REGISTRY[game_cls][basis_cls] -> list[_CoeffEntry] (most recent last; matched by encoding)
_COEFF_REGISTRY: dict[type, dict[type[FinitePlayerBasis], list[_CoeffEntry]]] = {}
_ORDER_REGISTRY: dict[type, dict[type[FinitePlayerBasis], _OrderEntry]] = {}

# Basis-to-basis transform registries keyed by (src_basis_cls, dst_basis_cls):
_POINTWISE_TRANSFORMS: dict[
    tuple[type[FinitePlayerBasis], type[FinitePlayerBasis]], Callable[..., Any]
] = {}
_SPARSE_TRANSFORMS: dict[
    tuple[type[FinitePlayerBasis], type[FinitePlayerBasis]], Callable[..., Any]
] = {}
_DENSE_TRANSFORMS: dict[
    tuple[type[FinitePlayerBasis], type[FinitePlayerBasis]], Callable[..., Any]
] = {}
_DENSE_TRANSFORM_REQUIRED_FUNCTIONS: dict[Callable[..., Any], frozenset[Callable[..., Any]]] = {}


def _validate_basis_class(basis_cls: object, name: str = "basis_cls") -> type[FinitePlayerBasis]:
    if not isinstance(basis_cls, type) or not issubclass(basis_cls, FinitePlayerBasis):
        msg = f"{name} must be a FinitePlayerBasis subclass, got {basis_cls!r}."
        raise TypeError(msg)
    return basis_cls


def _validate_encoding(encoding: object) -> Encoding:
    if encoding not in _VALID_ENCODINGS:
        msg = f"encoding must be one of 'bool', 'packed', or 'both', got {encoding!r}."
        raise ValueError(msg)
    return cast("Encoding", encoding)


def _takes_basis_param(fn: Callable[..., Any], *, min_with_basis: int) -> bool:
    """Return whether ``fn`` accepts a trailing positional ``basis`` parameter."""
    sig = inspect.signature(fn)
    positional = 0
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional >= min_with_basis


def _add_coeff_entry(
    game_cls: type,
    basis_cls: type[FinitePlayerBasis],
    entry: _CoeffEntry,
) -> None:
    by_basis = _COEFF_REGISTRY.setdefault(game_cls, {})
    entries = by_basis.setdefault(basis_cls, [])
    # Replace an existing entry with the same encoding so re-registration is deterministic.
    entries[:] = [existing for existing in entries if existing.encoding != entry.encoding]
    entries.append(entry)


def _remove_coeff_entry(
    game_cls: type,
    basis_cls: type[FinitePlayerBasis],
    fn: Callable[..., Any],
) -> None:
    by_basis = _COEFF_REGISTRY.get(game_cls)
    if by_basis is None:
        return
    entries = by_basis.get(basis_cls)
    if entries is None:
        return
    entries[:] = [existing for existing in entries if existing.fn is not fn]
    if not entries:
        del by_basis[basis_cls]
    if not by_basis:
        del _COEFF_REGISTRY[game_cls]


def _add_order_entry(
    game_cls: type,
    basis_cls: type[FinitePlayerBasis],
    entry: _OrderEntry,
) -> None:
    _ORDER_REGISTRY.setdefault(game_cls, {})[basis_cls] = entry


def _remove_order_entry(
    game_cls: type,
    basis_cls: type[FinitePlayerBasis],
    fn: Callable[..., Any],
) -> None:
    by_basis = _ORDER_REGISTRY.get(game_cls)
    if by_basis is None:
        return
    existing = by_basis.get(basis_cls)
    if existing is not None and existing.fn is fn:
        del by_basis[basis_cls]
    if not by_basis:
        del _ORDER_REGISTRY[game_cls]


@dataclass(slots=True)
class _PendingCoefficientMethod:
    """Replacement-aware descriptor for ``@coefficients_for`` / ``@order_coefficients_for``."""

    fn: FunctionType
    coeff_specs: list[tuple[type[FinitePlayerBasis], Encoding]] = field(default_factory=list)
    order_specs: list[type[FinitePlayerBasis]] = field(default_factory=list)
    _owners: list[weakref.ReferenceType[type]] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - forwards decorated method
        return self.fn(*args, **kwargs)

    def __get__(self, instance: object, owner: type | None = None) -> Any:  # noqa: ANN401 - descriptor protocol
        return self.fn.__get__(instance, owner)

    @property
    def __wrapped__(self) -> FunctionType:
        return self.fn

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - transparent proxy to underlying function
        return getattr(self.fn, name)

    def __set_name__(self, owner: type, name: str) -> None:
        del name
        # Unregister replaced pre-slots class when ``@dataclass(slots=True)`` re-binds descriptors.
        surviving: list[weakref.ReferenceType[type]] = []
        for ref in self._owners:
            prev_owner = ref()
            if prev_owner is None:
                continue
            if (
                prev_owner is not owner
                and prev_owner.__name__ == owner.__name__
                and prev_owner.__module__ == owner.__module__
            ):
                for basis_cls, _ in self.coeff_specs:
                    _remove_coeff_entry(prev_owner, basis_cls, self.fn)
                for basis_cls in self.order_specs:
                    _remove_order_entry(prev_owner, basis_cls, self.fn)
                continue
            surviving.append(ref)
        self._owners = surviving
        self._owners.append(weakref.ref(owner))

        for basis_cls, encoding in self.coeff_specs:
            _add_coeff_entry(
                owner,
                basis_cls,
                _CoeffEntry(
                    fn=self.fn,
                    encoding=encoding,
                    takes_basis=_takes_basis_param(self.fn, min_with_basis=3),
                ),
            )
        for basis_cls in self.order_specs:
            _add_order_entry(
                owner,
                basis_cls,
                _OrderEntry(
                    fn=self.fn,
                    takes_basis=_takes_basis_param(self.fn, min_with_basis=3),
                ),
            )

    @classmethod
    def wrap(cls, fn: object) -> "_PendingCoefficientMethod":
        if isinstance(fn, cls):
            return fn
        if not isinstance(fn, FunctionType):
            msg = "Basis registration decorators must wrap a method function."
            raise TypeError(msg)
        return cls(fn)


def coefficients_for(
    basis_cls: type[FinitePlayerBasis],
    *,
    encoding: Encoding = "bool",
) -> Callable[[Any], _PendingCoefficientMethod]:
    """Declare an in-class direct coefficient implementation for ``basis_cls``."""
    validated_basis = _validate_basis_class(basis_cls)
    validated_encoding = _validate_encoding(encoding)

    def decorate(fn: Any) -> _PendingCoefficientMethod:  # noqa: ANN401 - preserves decorated method
        pending = _PendingCoefficientMethod.wrap(fn)
        pending.coeff_specs.append((validated_basis, validated_encoding))
        return pending

    return decorate


def order_coefficients_for(
    basis_cls: type[FinitePlayerBasis],
) -> Callable[[Any], _PendingCoefficientMethod]:
    """Declare an in-class static-order coefficient shortcut for ``basis_cls``."""
    validated_basis = _validate_basis_class(basis_cls)

    def decorate(fn: Any) -> _PendingCoefficientMethod:  # noqa: ANN401 - preserves decorated method
        pending = _PendingCoefficientMethod.wrap(fn)
        pending.order_specs.append(validated_basis)
        return pending

    return decorate


def register_coefficients(
    game_cls: type,
    basis_cls: type[FinitePlayerBasis],
    fn: Callable[..., Any] | None = None,
    *,
    encoding: Encoding = "bool",
) -> Any:  # noqa: ANN401 - supports both decorator and direct call forms
    """Register an external direct coefficient implementation for ``(game_cls, basis_cls)``."""
    validated_basis = _validate_basis_class(basis_cls)
    validated_encoding = _validate_encoding(encoding)

    def decorate[F: Callable[..., Any]](func: F) -> F:
        _add_coeff_entry(
            game_cls,
            validated_basis,
            _CoeffEntry(
                fn=func,
                encoding=validated_encoding,
                takes_basis=_takes_basis_param(func, min_with_basis=3),
            ),
        )
        return func

    return decorate if fn is None else decorate(fn)


def register_order_coefficients(
    game_cls: type,
    basis_cls: type[FinitePlayerBasis],
    fn: Callable[..., Any] | None = None,
) -> Any:  # noqa: ANN401 - supports both decorator and direct call forms
    """Register an external static-order coefficient shortcut for ``(game_cls, basis_cls)``."""
    validated_basis = _validate_basis_class(basis_cls)

    def decorate[F: Callable[..., Any]](func: F) -> F:
        _add_order_entry(
            game_cls,
            validated_basis,
            _OrderEntry(
                fn=func,
                takes_basis=_takes_basis_param(func, min_with_basis=3),
            ),
        )
        return func

    return decorate if fn is None else decorate(fn)


def register_transform(
    src_basis_cls: type[FinitePlayerBasis],
    dst_basis_cls: type[FinitePlayerBasis],
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a pointwise coefficient transform from ``src_basis_cls`` to ``dst_basis_cls``."""
    src = _validate_basis_class(src_basis_cls, "src_basis_cls")
    dst = _validate_basis_class(dst_basis_cls, "dst_basis_cls")

    def decorate[F: Callable[..., Any]](fn: F) -> F:
        _POINTWISE_TRANSFORMS[(src, dst)] = fn
        return fn

    return decorate


def register_sparse_transform(
    src_basis_cls: type[FinitePlayerBasis],
    dst_basis_cls: type[FinitePlayerBasis],
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register an ``O(nnz)`` sparse transform from ``src_basis_cls`` to ``dst_basis_cls``."""
    src = _validate_basis_class(src_basis_cls, "src_basis_cls")
    dst = _validate_basis_class(dst_basis_cls, "dst_basis_cls")

    def decorate[F: Callable[..., Any]](fn: F) -> F:
        _SPARSE_TRANSFORMS[(src, dst)] = fn
        return fn

    return decorate


def register_dense_transform(
    src_basis_cls: type[FinitePlayerBasis],
    dst_basis_cls: type[FinitePlayerBasis],
    *,
    required_functions: Collection[Callable[..., Any]] = (),
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register an ``O(n * 2**n)`` bulk dense table transform from ``src_basis_cls`` to ``dst_basis_cls``.

    Args:
        src_basis_cls: Source ``FinitePlayerBasis`` subclass.
        dst_basis_cls: Target ``FinitePlayerBasis`` subclass.
        required_functions: ``ndlike.jax_functions`` operations required on structured
            ``JaxAxisProtected`` value types by this transform.
    """
    src = _validate_basis_class(src_basis_cls, "src_basis_cls")
    dst = _validate_basis_class(dst_basis_cls, "dst_basis_cls")
    required = frozenset(required_functions)

    def decorate[F: Callable[..., Any]](fn: F) -> F:
        _DENSE_TRANSFORMS[(src, dst)] = fn
        _DENSE_TRANSFORM_REQUIRED_FUNCTIONS[fn] = required
        return fn

    return decorate


def has_coefficient_implementation(cls: type) -> bool:
    """Return whether ``cls`` has at least one registered basis kernel or overrides forwarding."""
    for base in cls.__mro__:
        if _COEFF_REGISTRY.get(base):
            return True
    from shapiq.game.finite import FinitePlayerGame  # noqa: PLC0415 - avoids circular import

    return getattr(cls, "_forward_coefficients", None) is not FinitePlayerGame._forward_coefficients  # noqa: SLF001


def registered_singleton_bases(cls: type) -> tuple[FinitePlayerBasis, ...]:
    """Return concrete singleton basis instances directly registered on ``cls``'s MRO."""
    found: list[FinitePlayerBasis] = []
    seen: set[type[FinitePlayerBasis]] = set()
    for base in cls.__mro__:
        by_basis = _COEFF_REGISTRY.get(base)
        if not by_basis:
            continue
        for basis_cls in by_basis:
            if basis_cls in seen:
                continue
            singleton = basis_cls._singleton_instance  # noqa: SLF001 - internal hub metadata
            if basis_cls.is_singleton and singleton is not None:
                seen.add(basis_cls)
                found.append(singleton)
    return tuple(found)


def lookup_sparse_transform(
    src_basis_cls: type[FinitePlayerBasis],
    dst_basis_cls: type[FinitePlayerBasis],
) -> Callable[..., Any] | None:
    """Look up the most specific registered sparse transform for ``(src_basis_cls, dst_basis_cls)``."""
    for src in src_basis_cls.__mro__:
        if not issubclass(src, FinitePlayerBasis):
            continue
        for dst in dst_basis_cls.__mro__:
            if not issubclass(dst, FinitePlayerBasis):
                continue
            fn = _SPARSE_TRANSFORMS.get((src, dst))
            if fn is not None:
                return fn
    return None


def registered_sparse_singleton_targets(
    src_basis_cls: type[FinitePlayerBasis],
) -> tuple[FinitePlayerBasis, ...]:
    """Return parameter-free singleton targets directly reachable via sparse transforms."""
    found: list[FinitePlayerBasis] = []
    seen: set[type[FinitePlayerBasis]] = set()
    for reg_src, reg_dst in _SPARSE_TRANSFORMS:
        if not issubclass(src_basis_cls, reg_src):
            continue
        if reg_dst in seen:
            continue
        singleton = reg_dst._singleton_instance  # noqa: SLF001 - internal hub metadata
        if reg_dst.is_singleton and singleton is not None:
            seen.add(reg_dst)
            found.append(singleton)
    return tuple(found)


def _iter_direct_entries(
    game_cls: type,
    basis_cls: type[FinitePlayerBasis],
    *,
    is_bool: bool,
) -> list[_CoeffEntry]:
    """Collect applicable direct entries ordered by game MRO, basis MRO, then encoding match."""
    preferred: Encoding = "bool" if is_bool else "packed"
    ordered: list[_CoeffEntry] = []
    basis_mro = [b for b in basis_cls.__mro__ if issubclass(b, FinitePlayerBasis)]
    for g_cls in game_cls.__mro__:
        by_basis = _COEFF_REGISTRY.get(g_cls)
        if not by_basis:
            continue
        for b_cls in basis_mro:
            entries = by_basis.get(b_cls)
            if not entries:
                continue
            # Prefer matching encoding or 'both' before requiring pack/unpack adaptation.
            exact = [e for e in entries if e.encoding in (preferred, "both")]
            other = [e for e in entries if e.encoding not in (preferred, "both")]
            ordered.extend(exact)
            ordered.extend(other)
    return ordered


def _invoke_coeff_entry[P, V: Value](
    game: "FinitePlayerGame[P, V]",
    interaction: FiniteCoalition,
    basis: FinitePlayerBasis,
    entry: _CoeffEntry,
    *,
    is_bool: bool,
) -> Any:  # noqa: ANN401 - returns Value or NotImplemented
    adapted: FiniteCoalition = interaction
    if entry.encoding == "bool" and not is_bool:
        adapted = unpack_bool_coalition(interaction, game.n_players)
    elif entry.encoding == "packed" and is_bool:
        adapted = pack_bool_coalition(interaction)
    if entry.takes_basis:
        return entry.fn(game, adapted, basis)
    result = entry.fn(game, adapted)
    if result is not NotImplemented and basis.ndim > 0 and isinstance(result, (jax.Array, JaxLike)):
        base_shape = jnp.broadcast_shapes(game.shape, interaction.shape[:-1])
        target_batch = jnp.broadcast_shapes(base_shape, basis.shape)
        if result.shape == base_shape and result.shape != target_batch:
            result = jf.jax_broadcast_to(result, target_batch)
    return result


def _call_direct_coefficients[P, V: Value](
    game: "FinitePlayerGame[P, V]",
    interaction: FiniteCoalition,
    basis: FinitePlayerBasis,
) -> Any:  # noqa: ANN401 - returns Value or NotImplemented
    is_bool = interaction.dtype == jnp.bool_
    for entry in _iter_direct_entries(type(game), type(basis), is_bool=is_bool):
        result = _invoke_coeff_entry(game, interaction, basis, entry, is_bool=is_bool)
        if result is not NotImplemented:
            return result
    return NotImplemented


def _lookup_direct_transform(
    src_cls: type[FinitePlayerBasis],
    dst_cls: type[FinitePlayerBasis],
    table: dict[tuple[type[FinitePlayerBasis], type[FinitePlayerBasis]], Callable[..., Any]],
) -> Callable[..., Any] | None:
    for s in src_cls.__mro__:
        if not issubclass(s, FinitePlayerBasis):
            continue
        for d in dst_cls.__mro__:
            if not issubclass(d, FinitePlayerBasis):
                continue
            fn = table.get((s, d))
            if fn is not None:
                return fn
    return None


def _outgoing_singleton_edges(
    src_cls: type[FinitePlayerBasis],
    table: dict[tuple[type[FinitePlayerBasis], type[FinitePlayerBasis]], Callable[..., Any]],
) -> list[tuple[type[FinitePlayerBasis], Callable[..., Any]]]:
    """Return outgoing edges from ``src_cls`` to parameter-free singleton hubs, most-specific first."""
    edges: dict[type[FinitePlayerBasis], Callable[..., Any]] = {}
    for s in src_cls.__mro__:
        if not issubclass(s, FinitePlayerBasis):
            continue
        for (reg_src, reg_dst), fn in table.items():
            if reg_src is not s:
                continue
            if reg_dst.is_singleton and reg_dst._singleton_instance is not None:  # noqa: SLF001
                edges.setdefault(reg_dst, fn)
    return list(edges.items())


def _find_transform_path(
    sources: tuple[FinitePlayerBasis, ...],
    target: FinitePlayerBasis,
    table: dict[tuple[type[FinitePlayerBasis], type[FinitePlayerBasis]], Callable[..., Any]],
) -> (
    tuple[
        FinitePlayerBasis,
        tuple[tuple[Callable[..., Any], FinitePlayerBasis, FinitePlayerBasis], ...],
    ]
    | None
):
    """BFS shortest transform path from concrete ``sources`` to ``target`` via singleton hubs."""
    queue: deque[
        tuple[
            FinitePlayerBasis,
            FinitePlayerBasis,
            tuple[tuple[Callable[..., Any], FinitePlayerBasis, FinitePlayerBasis], ...],
        ]
    ] = deque()
    visited_hubs: set[type[FinitePlayerBasis]] = set()

    for src in sources:
        if src.matches(target):
            continue
        queue.append((src, src, ()))
        if type(src).is_singleton:
            visited_hubs.add(type(src))

    while queue:
        initial_src, curr, path = queue.popleft()
        direct_fn = _lookup_direct_transform(type(curr), type(target), table)
        if direct_fn is not None:
            return initial_src, (*path, (direct_fn, curr, target))
        for dst_cls, fn in _outgoing_singleton_edges(type(curr), table):
            if dst_cls in visited_hubs:
                continue
            singleton = dst_cls._singleton_instance  # noqa: SLF001
            if singleton is None:
                continue
            visited_hubs.add(dst_cls)
            queue.append((initial_src, singleton, (*path, (fn, curr, singleton))))
    return None


def resolve_coefficients[P, V: Value](
    game: "FinitePlayerGame[P, V]",
    interaction: FiniteCoalition,
    basis: FinitePlayerBasis,
    *,
    max_order: int | None = None,
) -> Shaped[V, "..."]:
    """Resolve coefficient queries via direct kernel -> wrapper forward -> shortest transform."""
    direct = _call_direct_coefficients(game, interaction, basis)
    if direct is not NotImplemented:
        return cast("Shaped[V, '...']", direct)

    forwarded = game._forward_coefficients(interaction, basis)  # noqa: SLF001 - internal wrapper hook
    if forwarded is not NotImplemented:
        return cast("Shaped[V, '...']", forwarded)

    sources = game._direct_bases()  # noqa: SLF001 - internal direct-bases hook
    found = _find_transform_path(sources, basis, _POINTWISE_TRANSFORMS)
    if found is None:
        msg = (
            f"No transform path from {type(game).__name__}'s direct bases "
            f"{tuple(type(b).__name__ for b in sources)} to {type(basis).__name__}."
        )
        raise BasisTransformUnavailableError(msg)

    initial_src, chain = found
    bool_interaction = (
        interaction
        if interaction.dtype == jnp.bool_
        else unpack_bool_coalition(interaction, game.n_players)
    )

    def _source_eval(x: Bool[jax.Array, "..."]) -> Shaped[V, "..."]:
        res = _call_direct_coefficients(game, x, initial_src)
        if res is NotImplemented:
            res = game._forward_coefficients(x, initial_src)  # noqa: SLF001
        if res is NotImplemented:
            msg = (
                f"{type(game).__name__} advertised {type(initial_src).__name__} in _direct_bases() "
                f"but declined to evaluate it."
            )
            raise BasisTransformUnavailableError(msg)
        return cast("Shaped[V, '...']", res)

    current_fn: Callable[..., Any] = _source_eval
    for fn, src_b, dst_b in chain[:-1]:
        prev_fn = current_fn

        def _make_step(
            step_fn: Callable[..., Any],
            inner_fn: Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]],
            s_basis: FinitePlayerBasis,
            d_basis: FinitePlayerBasis,
        ) -> Callable[[Bool[jax.Array, "..."]], Shaped[V, "..."]]:
            def _step(x: Bool[jax.Array, "..."]) -> Shaped[V, "..."]:
                return cast(
                    "Shaped[V, '...']",
                    step_fn(
                        game, inner_fn, x, src_basis=s_basis, dst_basis=d_basis, max_order=None
                    ),
                )

            return _step

        current_fn = _make_step(fn, prev_fn, src_b, dst_b)

    last_fn, last_src, last_dst = chain[-1]
    return cast(
        "Shaped[V, '...']",
        last_fn(
            game,
            current_fn,
            bool_interaction,
            src_basis=last_src,
            dst_basis=last_dst,
            max_order=max_order,
        ),
    )


def resolve_order_coefficients[P, V: Value](
    game: "FinitePlayerGame[P, V]",
    order: int,
    basis: FinitePlayerBasis,
) -> Shaped[V, "..."]:
    """Resolve static-order coefficient queries with zero-shortcuts, order hooks, and padding."""
    n_combos = math.comb(game.n_players, order)
    target_batch = jnp.broadcast_shapes(game.shape, basis.shape)
    known = game._known_additivity()  # noqa: SLF001 - internal static additivity hook
    if n_combos == 0 or (basis.preserves_additivity and known is not None and order > known):
        return basis.zero_like(game, (*target_batch, n_combos))

    basis_mro = [b for b in type(basis).__mro__ if issubclass(b, FinitePlayerBasis)]
    for g_cls in type(game).__mro__:
        by_basis = _ORDER_REGISTRY.get(g_cls)
        if not by_basis:
            continue
        for b_cls in basis_mro:
            entry = by_basis.get(b_cls)
            if entry is None:
                continue
            res = entry.fn(game, order, basis) if entry.takes_basis else entry.fn(game, order)
            if res is not NotImplemented:
                if (
                    not entry.takes_basis
                    and basis.ndim > 0
                    and isinstance(res, (jax.Array, JaxLike))
                    and res.shape == (*game.shape, n_combos)
                    and res.shape != (*target_batch, n_combos)
                ):
                    res = jf.jax_broadcast_to(res, (*target_batch, n_combos))
                return cast("Shaped[V, '...']", res)

    forwarded = game._forward_order_coefficients(order, basis)  # noqa: SLF001
    if forwarded is not NotImplemented:
        return cast("Shaped[V, '...']", forwarded)

    patterns = game.players.interactions(order=order).reshape(
        n_combos, *(1,) * len(target_batch), game.n_players
    )
    coeffs = resolve_coefficients(game, patterns, basis, max_order=order)
    return cast("Shaped[V, '...']", jf.jax_moveaxis(coeffs, 0, -1))


def has_dense_transform(
    src_basis: FinitePlayerBasis,
    dst_basis: FinitePlayerBasis,
) -> bool:
    """Return whether a bulk dense transform path exists from ``src_basis`` to ``dst_basis``."""
    if src_basis.matches(dst_basis):
        return True
    return _find_transform_path((src_basis,), dst_basis, _DENSE_TRANSFORMS) is not None


def dense_transform_required_functions(
    src_basis: FinitePlayerBasis,
    dst_basis: FinitePlayerBasis,
) -> frozenset[Callable[..., Any]]:
    """Return the union of ``ndlike`` functions required along the shortest dense transform path."""
    if src_basis.matches(dst_basis):
        return frozenset()
    found = _find_transform_path((src_basis,), dst_basis, _DENSE_TRANSFORMS)
    if found is None:
        return frozenset()
    _, chain = found
    reqs: set[Callable[..., Any]] = set()
    for fn, _, _ in chain:
        reqs.update(_DENSE_TRANSFORM_REQUIRED_FUNCTIONS.get(fn, ()))
    return frozenset(reqs)


def resolve_dense_transform[V: JaxValue](
    table: Float[V, "*batch n_coalitions"],
    n_players: int,
    src_basis: FinitePlayerBasis,
    dst_basis: FinitePlayerBasis,
) -> Float[V, "*batch n_coalitions"]:
    """Apply the shortest registered dense ``O(n * 2**n)`` transform chain from ``src_basis`` to ``dst_basis``."""
    if src_basis.matches(dst_basis):
        target_batch = jnp.broadcast_shapes(table.shape[:-1], dst_basis.shape)
        target_dtype = dst_basis.resolved_dtype(table)
        out: JaxValue = (
            table.astype(target_dtype)
            if target_dtype is not None and table.dtype != target_dtype
            else table
        )
        return cast(
            "Float[V, '*batch n_coalitions']",
            jf.jax_broadcast_to(out, (*target_batch, out.shape[-1])),
        )
    found = _find_transform_path((src_basis,), dst_basis, _DENSE_TRANSFORMS)
    if found is None:
        msg = f"No dense transform path from {type(src_basis).__name__} to {type(dst_basis).__name__}."
        raise BasisTransformUnavailableError(msg)
    _, chain = found
    out_val: JaxValue = table
    for fn, src_b, dst_b in chain:
        out_val = fn(out_val, n_players, src_basis=src_b, dst_basis=dst_b)
    return cast("Float[V, '*batch n_coalitions']", out_val)

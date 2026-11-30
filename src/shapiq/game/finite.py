"""Finite-player games, extensible basis coefficient dispatch, and additivity."""

from abc import abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast, overload, override

import jax
import jax.numpy as jnp
from flextype import try_cast
from jaxtyping import Bool, Shaped, TypeCheckError, UInt8
from ndlike import jax_functions as jf
from ndlike.jax_like import JaxLike, JaxLikeImplementation
from ndlike.protected_axis.jax import JaxAxisProtected

from shapiq.basis import COALITION, MOEBIUS, FinitePlayerBasis
from shapiq.basis.registry import (
    has_coefficient_implementation,
    registered_singleton_bases,
    resolve_coefficients,
    resolve_order_coefficients,
)
from shapiq.coalition import FiniteCoalition
from shapiq.coalition.coalition import subset_patterns
from shapiq.players import FinitePlayers
from shapiq.typing import typechecked
from shapiq.value import Value

from .base import Game

if TYPE_CHECKING:
    from jax.sharding import Sharding
    from jax.typing import DTypeLike
    from numpy.typing import DTypeLike as NpDTypeLike

    from .arithmetic import AffineGame, ArithmeticGame
    from .reduction import SumReductionGame

type _FiniteGame[P] = FinitePlayerGame[P, Value]  # noqa: PYI047 - imported by finite-game subclasses


class _FinitePlayerGameMeta(type(Game)):
    """Enforce at instantiation that concrete finite games provide at least one basis kernel."""

    if not TYPE_CHECKING:

        @override
        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            if issubclass(cls, FinitePlayerGame) and not has_coefficient_implementation(cls):
                msg = (
                    f"Can't instantiate {cls.__name__}: register at least one basis implementation "
                    "via @coefficients_for(...) or register_coefficients(...), or override "
                    "_forward_coefficients."
                )
                raise TypeError(msg)
            return super().__call__(*args, **kwargs)


class FinitePlayerGame[P, V: Value](Game[FiniteCoalition, V], metaclass=_FinitePlayerGameMeta):
    """A finite-player game supporting extensible discrete basis queries and additivity.

    Concrete subclasses declare one or more direct basis implementations using
    ``@coefficients_for(BasisCls, encoding=...)`` (or externally via
    ``register_coefficients``), or forward queries as algebraic wrappers via
    ``_forward_coefficients``. Both ``bool`` and packed ``uint8`` encodings are
    adapted automatically when only one encoding is registered.

    ``eval(coalition)`` / ``__call__(coalition)`` always evaluates the game in the
    Coalition basis (``COALITION``). ``moebius_coefficients(...)`` and
    ``contributions()`` always read Möbius coordinates (``MOEBIUS``).
    ``coefficients(...)`` defaults to ``self.default_coefficient_basis``.
    """

    # Defer NumPy ufuncs (e.g., ``np.array(1.0) + game``) to game reflected operators.
    __array_ufunc__: ClassVar[None] = None

    @property
    @abstractmethod
    @override
    def players(self) -> FinitePlayers[P]:
        """Return finite player sets whose logical shape broadcasts to ``shape``."""

    @property
    def n_players(self) -> int:
        """Return the number of players in each game, which is constant across the batch."""
        return self.players.n_players

    @property
    def default_coefficient_basis(self) -> FinitePlayerBasis:
        """Return the default basis used by ``coefficients(...)`` when ``basis=None``."""
        return MOEBIUS

    def _direct_bases(self) -> tuple[FinitePlayerBasis, ...]:
        """Return concrete basis instances directly implemented by this game."""
        return registered_singleton_bases(type(self))

    def _forward_coefficients(
        self,
        interaction: FiniteCoalition,
        basis: FinitePlayerBasis,
    ) -> Any:  # noqa: ANN401 - returns Shaped[V, "..."] or NotImplemented
        """Optional wrapper hook forwarding coefficient queries to child games."""
        del interaction, basis
        return NotImplemented

    def _forward_order_coefficients(
        self,
        order: int,
        basis: FinitePlayerBasis,
    ) -> Any:  # noqa: ANN401 - returns Shaped[V, "..."] or NotImplemented
        """Optional wrapper hook forwarding static-order coefficient queries to child games."""
        del order, basis
        return NotImplemented

    def _zeros_like_value(self, shape: tuple[int, ...]) -> Shaped[V, "..."]:
        """Construct zero values of logical ``shape`` matching this game's value type."""
        return cast("Shaped[V, '...']", jf.jax_zeros_like(self.empty_value(), shape=shape))

    def _known_additivity(self) -> int | None:
        """Return a statically known nonnegative additivity upper bound, or ``None``."""
        return 0 if self.n_players == 0 else None

    def additivity(self) -> int:
        """Return an upper bound on this game's Möbius interaction order.

        Games implementing ``KnownAdditivity`` (and compatible lazy wrappers
        around them) return their known static bound in ``O(1)`` without
        evaluating coalitions. Otherwise, this computes the exact additivity
        from the game's Möbius coefficients, which may evaluate up to
        ``2**n_players`` coalitions.
        """
        known = self._known_additivity()
        if known is not None:
            return known
        from .dense import DenseMoebiusGame  # noqa: PLC0415 - avoids circular import

        # Prefer a single O(n * 2**n) Möbius transform when the dense representation is available.
        dense_result = try_cast(self, DenseMoebiusGame)
        if dense_result is not None:
            table = dense_result.value.values
            if table.size == 0:
                return 0
            orders = jnp.sum(subset_patterns(self.n_players), axis=-1)
            if isinstance(table, jax.Array):
                nonzero = jnp.any(table != 0, axis=tuple(range(table.ndim - 1)))
                if not bool(jnp.any(nonzero)):
                    return 0
                return int(jnp.max(jnp.where(nonzero, orders, 0)))
            if (
                isinstance(table, JaxAxisProtected)
                and jf.jax_not_equal in type(table).permitted_functions
            ):
                nonzero = jnp.any(jf.jax_not_equal(table, 0), axis=tuple(range(table.ndim - 1)))
                if not bool(jnp.any(nonzero)):
                    return 0
                return int(jnp.max(jnp.where(nonzero, orders, 0)))
            for order in range(self.n_players, 0, -1):
                order_slice = table[..., jnp.flatnonzero(orders == order)]
                if any(bool(jnp.any(leaf != 0)) for leaf in jax.tree.leaves(order_slice)):
                    return order
            return 0

        for order in range(self.n_players, 0, -1):
            coeffs = self.moebius_coefficients(order=order)
            if any(bool(jnp.any(leaf != 0)) for leaf in jax.tree.leaves(coeffs)):
                return order
        return 0

    @override
    def astype(
        self,
        dtype: "DTypeLike | NpDTypeLike | None",
        copy: bool = False,
        device: "jax.Device | Sharding | None" = None,
    ) -> Any:
        """Return this finite game or a lazy cast of its evaluated values."""
        from .cast import CastGame  # noqa: PLC0415 - CastGame depends on FinitePlayerGame

        if dtype is None:
            game = self if device is None else self.to_device(device)
            return game.copy() if copy else game
        return CastGame(self.copy() if copy else self, dtype, device=device)

    def empty_value(self) -> Shaped[V, "..."]:
        """Evaluate the game on the empty coalition for every game in the batch."""
        return self.eval(self.players.empty_coalition())

    def full_value(self) -> Shaped[V, "..."]:
        """Evaluate the game on the full coalition for every game in the batch."""
        return self.eval(self.players.full_coalition())

    def contributions(self) -> Shaped[V, "..."]:
        """Return singleton Möbius coefficients in canonical player order.

        Always uses ``MOEBIUS`` regardless of ``default_coefficient_basis``.
        Returns an array-like value with logical shape
        ``(*self.shape, self.n_players)``, equivalent to
        ``self.moebius_coefficients(order=1)``.
        """
        return self.moebius_coefficients(order=1)

    @overload
    def coefficients(
        self,
        interaction: FiniteCoalition,
        *,
        order: None = None,
        basis: FinitePlayerBasis | None = None,
    ) -> Shaped[V, "..."]: ...

    @overload
    def coefficients(
        self,
        interaction: None = None,
        *,
        order: int,
        basis: FinitePlayerBasis | None = None,
    ) -> Shaped[V, "..."]: ...

    def _coefficients(
        self,
        interaction: FiniteCoalition | None,
        order: int | None,
        basis: FinitePlayerBasis | None,
    ) -> Shaped[V, "..."]:
        """Validate and route coefficient queries for ``basis``."""
        target = self.default_coefficient_basis if basis is None else basis
        if not isinstance(target, FinitePlayerBasis):
            msg = f"basis must be a FinitePlayerBasis instance, got {type(target).__name__}."
            raise TypeError(msg)
        if (interaction is None) == (order is None):
            msg = "Specify either interaction or order, not both."
            raise TypeError(msg)
        if order is not None:
            if not isinstance(order, int) or isinstance(order, bool):
                msg = "order must be an integer."
                raise TypeError(msg)
            if order < 0:
                msg = "order must be nonnegative."
                raise ValueError(msg)
            return self._validate_and_dispatch_order(order, target)
        if interaction is None:  # pragma: no cover - unreachable guard for type narrowing
            msg = "Specify either interaction or order."
            raise TypeError(msg)
        return self._validate_and_dispatch(interaction, target)

    def coefficients(
        self,
        interaction: FiniteCoalition | None = None,
        *,
        order: int | None = None,
        basis: FinitePlayerBasis | None = None,
    ) -> Shaped[V, "..."]:
        """Return coefficients in ``basis`` for explicit interactions or all interactions of ``order``.

        Pass either ``interaction`` (boolean or packed ``uint8``, possibly
        mixed-order) or keyword ``order`` (nonnegative integer), not both.
        Defaults to ``self.default_coefficient_basis``.

        For ``order=k``, the trailing axis aligns with ``self.players.interactions(order=k)``:

        .. code-block:: python

            terms = game.players.interactions(order=2)
            values = game.coefficients(order=2)
            # For every j: values[..., j] == game.coefficients(terms[j])

        Raises:
            TypeError: Both or neither of ``interaction`` and ``order`` were
                supplied, ``order`` is not an integer, or ``basis`` is not a
                ``FinitePlayerBasis`` instance.
            ValueError: ``order`` is negative or batch shapes are inadmissible.
        """
        return self._coefficients(interaction, order, basis)

    @overload
    def moebius_coefficients(
        self,
        interaction: FiniteCoalition,
        *,
        order: None = None,
    ) -> Shaped[V, "..."]: ...

    @overload
    def moebius_coefficients(
        self,
        interaction: None = None,
        *,
        order: int,
    ) -> Shaped[V, "..."]: ...

    def moebius_coefficients(
        self,
        interaction: FiniteCoalition | None = None,
        *,
        order: int | None = None,
    ) -> Shaped[V, "..."]:
        """Return Möbius coefficients for explicit interactions or all interactions of ``order``."""
        return self._coefficients(interaction, order, MOEBIUS)

    @overload
    def sum(
        self: "FinitePlayerGame[P, jax.Array]",
        axis: int | Sequence[int] | None = None,
        dtype: "DTypeLike | None" = None,
        *,
        keepdims: bool = False,
    ) -> "SumReductionGame[P, jax.Array]": ...

    @overload
    def sum[ResultT: Value](
        self: "FinitePlayerGame[P, JaxLikeImplementation[Any, Any, ResultT, Any, Any, Any, Any]]",
        axis: int | Sequence[int] | None = None,
        dtype: "DTypeLike | None" = None,
        *,
        keepdims: bool = False,
    ) -> "SumReductionGame[P, ResultT]": ...

    @overload
    def sum(
        self,
        axis: int | Sequence[int] | None = None,
        dtype: "DTypeLike | None" = None,
        *,
        keepdims: bool = False,
    ) -> "SumReductionGame[P, Value]": ...

    def sum(
        self,
        axis: int | Sequence[int] | None = None,
        dtype: "DTypeLike | None" = None,
        *,
        keepdims: bool = False,
    ) -> "SumReductionGame[P, Any]":
        """Sum this game batch pointwise over ``axis`` via ``ndlike.jax_functions.jax_sum``."""
        return jf.jax_sum(
            self,
            axis=axis,
            dtype=dtype,
            keepdims=keepdims,
        )

    @override
    def __pos__(self) -> Self:
        """Return this game."""
        return self

    @override
    def __neg__(self) -> "AffineGame[P, Value]":
        """Negate the game pointwise."""
        return cast("AffineGame[P, Value]", super().__neg__())

    @override
    def __add__(self, other: object, /) -> "AffineGame[P, Value]":
        """Add the right operand pointwise."""
        return cast("AffineGame[P, Value]", super().__add__(other))

    @override
    def __radd__(self, other: object, /) -> "AffineGame[P, Value]":
        """Add the game to the left operand pointwise."""
        return cast("AffineGame[P, Value]", super().__radd__(other))

    @override
    def __sub__(self, other: object, /) -> "AffineGame[P, Value]":
        """Subtract the right operand pointwise."""
        return cast("AffineGame[P, Value]", super().__sub__(other))

    @override
    def __rsub__(self, other: object, /) -> "AffineGame[P, Value]":
        """Subtract the game from the left operand pointwise."""
        return cast("AffineGame[P, Value]", super().__rsub__(other))

    @override
    def __mul__(self, other: object, /) -> "ArithmeticGame[P, Value]":
        """Multiply the operands pointwise."""
        return cast("ArithmeticGame[P, Value]", super().__mul__(other))

    @override
    def __rmul__(self, other: object, /) -> "ArithmeticGame[P, Value]":
        """Multiply the left operand by the game pointwise."""
        return cast("ArithmeticGame[P, Value]", super().__rmul__(other))

    @override
    def __truediv__(self, other: object, /) -> "ArithmeticGame[P, Value]":
        """Divide by the right operand pointwise."""
        return cast("ArithmeticGame[P, Value]", super().__truediv__(other))

    @override
    def __rtruediv__(self, other: object, /) -> "ArithmeticGame[P, Value]":
        """Divide the left operand by the game pointwise."""
        return cast("ArithmeticGame[P, Value]", super().__rtruediv__(other))

    @override
    def __pow__(self, other: object, modulo: object = None) -> "ArithmeticGame[P, Value]":
        """Raise the game to the right operand pointwise."""
        if modulo is not None:
            return NotImplemented
        return cast("ArithmeticGame[P, Value]", super().__pow__(other))

    @override
    def __rpow__(self, other: object, modulo: object = None) -> "ArithmeticGame[P, Value]":
        """Raise the left operand to the game pointwise."""
        if modulo is not None:
            return NotImplemented
        return cast("ArithmeticGame[P, Value]", super().__rpow__(other))

    @classmethod
    def __jax_function__(
        cls,
        func: Callable[..., Any],
        types: tuple[type[Any], ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:  # noqa: ANN401 - ndlike dispatch protocol returns arbitrary result or NotImplemented
        """Route numeric arithmetic and reductions through lazy game wrappers; delegate other ops to super."""
        if func is jf.jax_sum:
            from .reduction import _dispatch_game_sum  # noqa: PLC0415

            result = _dispatch_game_sum(args, kwargs)
            if result is not NotImplemented:
                return result
        elif not kwargs:
            from ._arithmetic_ops import _dispatch_game_arithmetic  # noqa: PLC0415

            result = _dispatch_game_arithmetic(func, args)
            if result is not NotImplemented:
                return result
        super_fn = getattr(super(), "__jax_function__", None)
        if (
            super_fn is None or super_fn.__func__ is JaxLikeImplementation.__jax_function__.__func__  # type: ignore[attr-defined]
        ):
            return NotImplemented
        return super_fn(func, types, args, kwargs)

    @typechecked
    def _validate_and_dispatch(
        self,
        coalition: Bool[jax.Array, "... {self.n_players}"]
        | UInt8[jax.Array, "... bytes=({self.n_players}+7)//8"],
        basis: FinitePlayerBasis,
    ) -> Shaped[V, "..."]:
        """Validate and dispatch finite coalitions/interactions to the basis resolver.

        Raises:
            ValueError: The coalition/interaction or basis batch is inadmissible for this game.
            TypeCheckError: The representation or returned value shape is invalid.
        """
        try:
            shape = jnp.broadcast_shapes(self.shape, coalition.shape[:-1], basis.shape)
        except ValueError as error:
            msg = "Inadmissible coalition or basis batch."
            raise ValueError(msg) from error
        value = resolve_coefficients(self, coalition, basis)
        if isinstance(value, (jax.Array, JaxLike)) and value.shape != shape:
            msg = f"Invalid return value shape {value.shape}; expected {shape}."
            raise TypeCheckError(msg)
        return value

    def _validate_and_dispatch_order(
        self,
        order: int,
        basis: FinitePlayerBasis,
    ) -> Shaped[V, "..."]:
        """Validate basis batch compatibility and dispatch static-order coefficient queries."""
        try:
            jnp.broadcast_shapes(self.shape, basis.shape)
        except ValueError as error:
            msg = "Inadmissible basis batch."
            raise ValueError(msg) from error
        return resolve_order_coefficients(self, order, basis)

    @override
    def _eval(self, coalition: FiniteCoalition) -> Shaped[V, "..."]:
        """Evaluate coalitions in the Coalition (standard) basis."""
        return self._validate_and_dispatch(coalition, COALITION)


class _KnownAdditivityBase[P, V: Value](FinitePlayerGame[P, V]):
    """Shared implementation for finite games storing a static ``_additivity`` bound."""

    @property
    @abstractmethod
    def _additivity(self) -> int:
        """Return the stored nonnegative additivity upper bound."""

    @override
    def _known_additivity(self) -> int:
        """Return the stored nonnegative additivity upper bound."""
        return self._additivity

    @override
    def additivity(self) -> int:
        """Return the stored nonnegative additivity upper bound without evaluating coalitions."""
        return self._additivity


if TYPE_CHECKING:

    class KnownAdditivity[P, V: Value](_KnownAdditivityBase[P, V]):
        """A finite-player game carrying an ``O(1)`` statically known additivity upper bound.

        Direct subclasses store ``_additivity: int`` and inherit ``additivity()`` and
        ``_known_additivity()``. Lazy wrappers (such as ``AffineGame``, ``ProductGame``,
        ``SumReductionGame``, and ``CastGame``) and ``SparseBasisGame`` instances whose
        basis preserves additivity also satisfy ``isinstance(game, KnownAdditivity)``
        whenever their ``_known_additivity()`` is not ``None``.
        """
else:

    class _KnownAdditivityMeta(_FinitePlayerGameMeta):
        """Enable ``isinstance(game, KnownAdditivity)`` for games with known static bounds."""

        @override
        def __instancecheck__(self, instance: object) -> bool:
            if self is KnownAdditivity and isinstance(instance, FinitePlayerGame):
                return instance._known_additivity() is not None  # noqa: SLF001 - internal static bound hook
            return super().__instancecheck__(instance)

    class KnownAdditivity[P, V: Value](_KnownAdditivityBase[P, V], metaclass=_KnownAdditivityMeta):
        """A finite-player game carrying an ``O(1)`` statically known additivity upper bound.

        Direct subclasses store ``_additivity: int`` and inherit ``additivity()`` and
        ``_known_additivity()``. Lazy wrappers (such as ``AffineGame``, ``ProductGame``,
        ``SumReductionGame``, and ``CastGame``) and ``SparseBasisGame`` instances whose
        basis preserves additivity also satisfy ``isinstance(game, KnownAdditivity)``
        whenever their ``_known_additivity()`` is not ``None``.
        """


def _forwarding_preserves_int_range(
    child: FinitePlayerGame[Any, Any],
    outer_dtype: jnp.dtype,
    basis: FinitePlayerBasis,
) -> bool:
    """Return whether forwarding ``basis`` linearly avoids narrow integer wraparound in ``child``."""
    return (
        basis.requires_inexact
        or bool(basis.weight_parameters)
        or not jnp.issubdtype(child.dtype, jnp.integer)
        or child.dtype == outer_dtype
        or isinstance(child, KnownAdditivity)
    )

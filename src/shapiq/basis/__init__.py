"""Extensible coordinate basis system for cooperative games."""

from . import transforms as _transforms  # noqa: F401 - register built-in transforms on import
from .base import Basis
from .finite import (
    BERNOULLI,
    COALITION,
    FOURIER,
    MOEBIUS,
    BernoulliBasis,
    BetaBasis,
    CoalitionBasis,
    FinitePlayerBasis,
    FourierBasis,
    MoebiusBasis,
    WeightedBanzhafBasis,
)
from .registry import (
    coefficients_for,
    order_coefficients_for,
    register_coefficients,
    register_dense_transform,
    register_order_coefficients,
    register_sparse_transform,
    register_transform,
)

__all__ = [
    "BERNOULLI",
    "COALITION",
    "FOURIER",
    "MOEBIUS",
    "Basis",
    "BernoulliBasis",
    "BetaBasis",
    "CoalitionBasis",
    "FinitePlayerBasis",
    "FourierBasis",
    "MoebiusBasis",
    "WeightedBanzhafBasis",
    "coefficients_for",
    "order_coefficients_for",
    "register_coefficients",
    "register_dense_transform",
    "register_order_coefficients",
    "register_sparse_transform",
    "register_transform",
]

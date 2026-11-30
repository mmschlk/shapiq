"""Domain errors for shapiq."""

from __future__ import annotations


class InsufficientSamplesError(RuntimeError):
    """Raised when an approximation lacks enough evidence to produce a game."""


class UnsupportedGameError(TypeError):
    """Raised when a transformation has no applicable implementation for a game."""


class SamplingError(RuntimeError):
    """Raised when a sampler cannot produce requested coalitions."""


class HistoryError(IndexError):
    """Raised when approximation history is unavailable or invalid."""


class UnsupportedSamplerError(TypeError):
    """Raised when an approximator has no applicable implementation for a sampler."""


class UnsupportedModelError(TypeError):
    """Raised when no converter is registered for a model's type."""


class BasisTransformUnavailableError(TypeError):
    """Raised when no registered transform path connects a game's bases to a target basis."""

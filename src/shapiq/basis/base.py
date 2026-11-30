"""Abstract coordinate basis root for cooperative games."""


class Basis:
    """Abstract coordinate basis for representing a cooperative game.

    Concrete game domains define specialized basis hierarchies inheriting from
    ``Basis`` (for example, ``FinitePlayerBasis`` for discrete finite-player games).
    """

"""Pytest configuration: JAX persistent compilation cache and optional ``--typeguard``."""

import os
import sys
from pathlib import Path
from typing import TypeAliasType, TypeVar, get_args, get_origin, is_protocol

import pytest


def _configure_jax_compilation_cache() -> None:
    """Enable a shared JAX persistent compilation cache under ``.pytest_cache/jax``.

    Respects any explicit ``JAX_COMPILATION_CACHE_DIR`` or persistent-cache thresholds already
    set in the environment, and runs before test modules import ``jax`` or ``shapiq``.
    """
    cache_dir = Path(__file__).resolve().parent.parent / ".pytest_cache" / "jax"
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(cache_dir))
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")


_configure_jax_compilation_cache()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--typeguard",
        action="store_true",
        help="Exhaustively check shapiq and test annotations with jaxtyping/typeguard.",
    )


def pytest_configure(config: pytest.Config) -> None:
    if not config.getoption("--typeguard"):
        return

    if "shapiq" in sys.modules:
        msg = "--typeguard must be configured before shapiq is imported. Move shapiq imports out of early pytest setup."
        raise pytest.UsageError(msg)

    # Keep checker dependencies optional, and import shapiq only after the hook.
    from jaxtyping import install_import_hook, jaxtyped  # noqa: PLC0415

    try:
        import typeguard  # noqa: PLC0415
        from typeguard import typechecked  # noqa: PLC0415
    except ImportError as error:
        msg = "--typeguard requires the test-typeguard dependency group: uv run --group test-typeguard pytest --typeguard"
        raise pytest.UsageError(msg) from error

    # Typeguard 2 predates `type` aliases and otherwise silently skips them.
    # Its existing generic handling recurses through the alias's origin.
    monkeypatch = pytest.MonkeyPatch()
    config.add_cleanup(monkeypatch.undo)
    check_type = typeguard.check_type

    def check_expected_type(argname, value, expected_type, *args, **kwargs):
        # Typeguard 2 uses issubclass on TypeVar bounds, which fails for
        # parameterized generics and protocols with data attributes. Check
        # the instance against its bound through the usual type dispatcher.
        if isinstance(expected_type, TypeVar):
            bound = expected_type.__bound__
            if is_protocol(bound) or get_origin(bound) is not None:
                expected_type = bound
        if isinstance(expected_type, TypeAliasType):
            expected_type = expected_type.__value__
        if get_origin(expected_type) is type:
            type_args = get_args(expected_type)
            if type_args:
                inner = type_args[0]
                if isinstance(inner, TypeVar) and inner.__bound__ is not None:
                    inner = inner.__bound__
                if isinstance(inner, TypeAliasType):
                    inner = inner.__value__
                origin = get_origin(inner)
                if origin is not None:
                    expected_type = type[origin]
        return check_type(argname, value, expected_type, *args, **kwargs)

    monkeypatch.setattr(typeguard, "check_type", check_expected_type)

    if sys.version_info >= (3, 15):
        from importlib.util import cache_from_source  # noqa: PLC0415

        from jaxtyping import _import_hook  # noqa: PLC0415

        # jaxtyping 0.3.11 passes the removed debug_override argument (None).
        # Keep this Python 3.15 workaround confined to guarded tests.
        def compatible_cache_from_source(path, debug_override=None, **kwargs):
            del debug_override
            return cache_from_source(path, **kwargs)

        monkeypatch.setattr(
            "jaxtyping._import_hook.cache_from_source", compatible_cache_from_source
        )

        # Python 3.15 also passes a new fullname argument to source_to_code.
        source_to_code = _import_hook._JaxtypingLoader.source_to_code

        def compatible_source_to_code(loader, data, path, fullname=None, *, _optimize=-1):
            del fullname
            return source_to_code(loader, data, path, _optimize=_optimize)

        monkeypatch.setattr(
            _import_hook._JaxtypingLoader, "source_to_code", compatible_source_to_code
        )

    # Install before collection imports library boundaries or test modules.
    hook = install_import_hook(["shapiq", "tests"], "typeguard.typechecked")
    config.add_cleanup(hook.uninstall)

    import shapiq.typing  # noqa: PLC0415

    # Dataclass constructors already checked by beartype would not be rewrapped
    # by the import hook, so explicit boundaries must select typeguard too.
    runtime_decorator = shapiq.typing.typechecked
    config.add_cleanup(lambda: setattr(shapiq.typing, "typechecked", runtime_decorator))
    shapiq.typing.typechecked = jaxtyped(typechecker=typechecked)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--typeguard"):
        return

    skip = pytest.mark.skip(reason="requires exhaustive checks: run pytest --typeguard")
    for item in items:
        if item.get_closest_marker("typeguard") is not None:
            item.add_marker(skip)

"""Verify actionable errors for unavailable optional approximator dependencies."""

from __future__ import annotations

import subprocess
import sys
import textwrap


def test_missing_optional_approximators_in_fresh_process():
    """Exercise missing-dependency paths even when the optional extras are installed in CI."""
    code = textwrap.dedent(
        """
        import importlib.abc
        import inspect
        import sys
        import warnings

        class BlockExtras(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'sparse_transform', 'gpytorch'}:
                    raise ModuleNotFoundError(f'Intentionally unavailable: {fullname}', name=fullname)
                return None

        sys.meta_path.insert(0, BlockExtras())

        import shapiq
        from shapiq.approximator import Approximator, SPEX, ShaplEIG
        from shapiq.explainer.configuration import setup_approximator
        from shapiq.game_theory.moebius_converter import ValidMoebiusConverterIndices
        from typing import get_args

        for cls, extra in [(SPEX, 'sparse'), (ShaplEIG, 'shapleig')]:
            assert issubclass(cls, Approximator)
            assert not inspect.isabstract(cls)
            assert cls is getattr(shapiq, cls.__name__)
            try:
                cls(n=4)
            except ImportError as error:
                assert f'shapiq[{extra}]' in str(error), str(error)
            else:
                raise AssertionError(f'{cls.__name__} should report missing {extra} extra')

        assert ShaplEIG.valid_indices == ('SV',)
        assert SPEX.valid_indices == get_args(ValidMoebiusConverterIndices)

        try:
            setup_approximator('spex', 'SV', 1, 4)
        except ImportError as error:
            assert 'shapiq[sparse]' in str(error)
        else:
            raise AssertionError('Explicit SPEX selection must report the missing extra')

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fallback = setup_approximator('auto', 'SII', 2, 65)
        assert not isinstance(fallback, SPEX)
        assert any('sparse' in str(w.message) for w in caught)
        assert isinstance(shapiq.KernelSHAP(n=3), Approximator)
        """
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

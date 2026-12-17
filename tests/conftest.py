"""
Shared pytest configuration for hydrocivil. Tests marked ``needs_lapack``
are skipped when the environment's LAPACK crashes (it would otherwise kill
the whole test session).
"""
import pytest

from helpers import lapack_works


def pytest_collection_modifyitems(config, items):
    if lapack_works():
        return
    skip = pytest.mark.skip(
        reason='LAPACK (SVD) crashes in this environment '
               '(swap MKL for OpenBLAS in the conda environment).')
    for item in items:
        if 'needs_lapack' in item.keywords:
            item.add_marker(skip)

"""
Test helpers that do not depend on pytest (also used by make_baselines.py).

- Points GDAL to its data files when the conda environment does not do it.
- Detects environments whose LAPACK crashes the interpreter (e.g. some MKL
  builds on Windows abort on SVD calls).
"""
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

# GDAL data folder inside a conda environment (Windows and POSIX layouts)
if 'GDAL_DATA' not in os.environ:
    for candidate in (Path(sys.prefix, 'Library', 'share', 'gdal'),
                      Path(sys.prefix, 'share', 'gdal')):
        if candidate.is_dir():
            os.environ['GDAL_DATA'] = str(candidate)
            break

DATA_DIR = Path(__file__).parent / 'data'
EXAMPLE_KINDS = ('swampy', 'steep', 'urban', 'small')


@cache
def lapack_works() -> bool:
    """Run an SVD in a child process: a crash there must not kill pytest."""
    code = 'import numpy as np; np.linalg.svd(np.eye(3))'
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True)
    return proc.returncode == 0

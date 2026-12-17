"""Import-time behaviour: the package must import fast and lazily."""
import os
import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).parents[1] / 'src')

HEAVY = ('rioxarray', 'scipy.stats', 'networkx', 'matplotlib.pyplot',
         'whitebox_workflows')


def _loaded_modules(statement: str) -> set:
    code = (f'{statement}\n'
            'import sys\n'
            f'print(",".join(m for m in {HEAVY!r} if m in sys.modules))')
    # The child must import this checkout (src/), not an installed copy
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        filter(None, [SRC, env.get('PYTHONPATH')]))
    proc = subprocess.run([sys.executable, '-W', 'ignore', '-c', code],
                          capture_output=True, text=True, check=True, env=env)
    return set(filter(None, proc.stdout.strip().split(',')))


def test_import_package_is_lazy():
    assert _loaded_modules('import hydrocivil') == set()


def test_import_rainstorm_avoids_gis_and_plotting():
    loaded = _loaded_modules('from hydrocivil import RainStorm')
    assert loaded == set(), loaded


def test_public_api_available():
    import hydrocivil
    for name in hydrocivil.__all__:
        assert getattr(hydrocivil, name) is not None


def test_rasters_are_closed_after_reading(tmp_path):
    # Rasters left open by rioxarray are closed during interpreter shutdown,
    # which prints an empty "Error in sys.excepthook" message and keeps the
    # files locked on Windows. hydrocivil must read them eagerly.
    import shutil
    src = Path(SRC) / 'hydrocivil' / 'data' / 'R5A5P85_493' / 'dem.tif'
    copy = tmp_path / 'dem.tif'
    shutil.copy(src, copy)
    code = ('import os\n'
            'from hydrocivil.data import load_example_data\n'
            'from hydrocivil.gis.raster import read_raster\n'
            'load_example_data("small")\n'
            f'da = read_raster({str(copy)!r})\n'
            f'os.remove({str(copy)!r})\n'
            'print(float(da.max()))\n')
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        filter(None, [SRC, env.get('PYTHONPATH')]))
    proc = subprocess.run([sys.executable, '-W', 'ignore', '-c', code],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    assert 'excepthook' not in proc.stderr
    assert not copy.exists()

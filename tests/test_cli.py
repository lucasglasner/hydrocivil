"""
Command line interface (hydrocivil.cli) on the 'small' example basin.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hydrocivil.cli import main

DATA = Path(__file__).parents[1] / 'src' / 'hydrocivil' / 'data' / \
    'R5A5P85_493'
FILES = {'file': DATA / 'basin.shp', 'dem': DATA / 'dem.tif',
         'lulc': DATA / 'cn.tif', 'rivers': DATA / 'rnetwork.shp'}

MODEL = """
[basins]
file = '{file}'
dem = '{dem}'
lulc = '{lulc}'
rivers = '{rivers}'

[storm]
type = "SCS_II24"
timestep = 0.5
rain24 = [50, 100]
duration = 24

[loss]
method = "SCS"
amc = "III"

[transform]
method = "{transform}"
{transform_args}

[baseflow]
method = "Constant"
q = 0.5

[output]
path = "results.nc"
"""


def write_model(tmp_path, transform='Clark', transform_args='X = 0.5'):
    path = tmp_path / 'model.toml'
    path.write_text(MODEL.format(transform=transform,
                                 transform_args=transform_args,
                                 **{k: v.as_posix()
                                    for k, v in FILES.items()}))
    return path


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(['--version'])
    assert e.value.code == 0
    assert 'hydrocivil' in capsys.readouterr().out


def test_params_csv(tmp_path):
    out = tmp_path / 'params.csv'
    assert main(['params', '--basin', str(FILES['file']),
                 '--dem', str(FILES['dem']), '--lulc', str(FILES['lulc']),
                 '--rivers', str(FILES['rivers']), '-o', str(out)]) == 0
    table = pd.read_csv(out, index_col=0)
    assert table.loc['area', 'units'] == 'km2'
    assert table.loc['area', '0'] == pytest.approx(7.367, rel=1e-3)
    assert table.loc['mriverlen', '0'] == pytest.approx(3.1356, rel=1e-3)


def test_storm_csv(tmp_path):
    out = tmp_path / 'storm.csv'
    assert main(['storm', '--type', 'SCS_II24', '--timestep', '1',
                 '--rain24', '50', '100', '--duration', '24',
                 '-o', str(out)]) == 0
    table = pd.read_csv(out, index_col=0)
    assert list(table.columns) == ['rain24=50.0', 'rain24=100.0']
    np.testing.assert_allclose(table.sum(), [50, 100])  # dt = 1 hr


@pytest.mark.needs_lapack
def test_run_netcdf(tmp_path, capsys):
    model = write_model(tmp_path)
    assert main(['run', str(model)]) == 0
    printed = capsys.readouterr().out
    assert 'qpeak_m3s' in printed
    with xr.open_dataset(tmp_path / 'results.nc') as ds:
        assert set(ds.q.dims) == {'basin', 'time', 'rain24'}
        assert 'param_area' in ds
        assert ds.attrs['transform'].startswith('Clark')
        np.testing.assert_allclose(ds.q_base, 0.5)
        area = float(ds.param_area.squeeze())
        q = ds.q_direct.squeeze('basin')
        volume = np.trapezoid(q, q.time * 3600, axis=0) / area / 1e3
        pr_eff = (ds.pr_eff.squeeze('basin') * 0.5).sum('time')
        np.testing.assert_allclose(volume, pr_eff, rtol=1e-6)


@pytest.mark.needs_lapack
def test_run_csv_override(tmp_path):
    model = write_model(tmp_path, 'SCS', '')
    out = tmp_path / 'q.csv'
    assert main(['run', str(model), '-o', str(out)]) == 0
    table = pd.read_csv(out, index_col=0)
    assert list(table.columns) == ['basin=0|rain24=50.0',
                                   'basin=0|rain24=100.0']


def test_run_bad_method_parameter(tmp_path, capsys):
    model = write_model(tmp_path, 'Clark', 'Y = 0.5')
    assert main(['run', str(model)]) == 1
    assert 'Clark' in capsys.readouterr().err


def test_run_missing_section(tmp_path, capsys):
    path = tmp_path / 'model.toml'
    path.write_text('[storm]\ntype = "SCS_II24"\n')
    assert main(['run', str(path)]) == 1
    assert 'missing [basins]' in capsys.readouterr().err

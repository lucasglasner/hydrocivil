"""
RiverBasin regression tests against the example basins.

Baselines in tests/data were generated with tests/make_baselines.py. When a
result changes on purpose (e.g. a bug fix), regenerate them and review the
diff of the CSV files in the same commit.
"""
import numpy as np
import pandas as pd
import pytest

from helpers import DATA_DIR, EXAMPLE_KINDS
from make_baselines import UH_METHODS, build_basin

pytestmark = pytest.mark.slow


@pytest.fixture(scope='module', params=EXAMPLE_KINDS)
def basin(request):
    return build_basin(request.param)


def _baseline(name: str, index_col=0) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        pytest.skip(f'{name} not generated (run tests/make_baselines.py)')
    return pd.read_csv(path, index_col=index_col)


def _assert_params_equal(result: pd.Series, expected: pd.Series):
    expected = expected.dropna()
    missing = set(expected.index) - set(result.index)
    assert not missing, f'missing parameters: {missing}'
    result = result[expected.index].astype(float)
    np.testing.assert_allclose(result, expected.astype(float), rtol=1e-6,
                               err_msg=str(pd.concat([result, expected],
                                                     axis=1)))


def test_geoparams_regression(basin):
    expected = _baseline('baseline_geoparams.csv')[basin.fid]
    _assert_params_equal(basin.geoparams[basin.fid], expected)


def test_snowlimit_regression(basin):
    expected = _baseline('baseline_snowlimit_hmean.csv')[basin.fid]
    snowy = basin.copy()
    snowy.update_snowlimit(basin.geoparams.loc['hmean', basin.fid])
    _assert_params_equal(snowy.geoparams[basin.fid], expected)
    assert expected['area'] < basin.geoparams.loc['area', basin.fid]


@pytest.mark.needs_lapack
@pytest.mark.parametrize('method', list(UH_METHODS))
def test_unithydrograph_regression(basin, method):
    table = _baseline('baseline_unithydrographs.csv', index_col=None)
    expected = table[(table['kind'] == basin.fid)
                     & (table['method'] == method)]
    if expected.empty:
        pytest.skip(f'{method} not valid for {basin.fid}')
    basin.SynthUnitHydro(method, timestep=0.5, **UH_METHODS[method])
    result = basin.UnitHydro.params
    for _, row in expected.iterrows():
        assert result[row['param']] == pytest.approx(row['value'], rel=1e-6)
    # a unit hydrograph must hold 1 mm of runoff over the basin area
    uh = basin.UnitHydro.unithydro
    volume = np.trapezoid(uh.values, uh.index.values * 3600)
    area = basin.geoparams.loc['area', basin.fid]
    assert volume / area / 1e3 == pytest.approx(1, rel=1e-3)


@pytest.mark.xfail(strict=True, reason='Etapa 1: compute_params passes '
                   'geography_kwargs to a method that takes no arguments')
def test_compute_params_accepts_geography_kwargs(basin):
    basin.copy().compute_params(geography_kwargs={'dummy': 1})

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
from hydrocivil import RiverBasin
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


def _assert_params_equal(result: pd.Series, expected: pd.Series,
                         loose: tuple = (), loose_rtol: float = 0.02):
    expected = expected.dropna().astype(float)
    missing = set(expected.index) - set(result.index)
    assert not missing, f'missing parameters: {missing}'
    result = result[expected.index].astype(float)
    msg = str(pd.concat([result, expected], axis=1))
    strict = [k for k in expected.index if k not in loose]
    np.testing.assert_allclose(result[strict], expected[strict], rtol=1e-6,
                               err_msg=msg)
    for k in loose:
        np.testing.assert_allclose(result[k], expected[k], rtol=loose_rtol,
                                   err_msg=f'{k}\n{msg}')


# The simplified perimeter of a pixel-staircase boundary (basins clipped to a
# snow limit) depends on the vertex order GEOS returns from the overlay: it
# changes by ~1% between GEOS versions, so it is compared loosely.
PIXEL_BOUNDARY_PARAMS = ('perimeter', 'gravelius_compactness')


def test_geoparams_regression(basin):
    expected = _baseline('baseline_geoparams.csv')[basin.fid]
    _assert_params_equal(basin.parameters(), expected)


def test_snowlimit_regression(basin):
    expected = _baseline('baseline_snowlimit_hmean.csv')[basin.fid]
    snowy = basin.copy()
    snowy.update_snowlimit(basin.get_parameter('hmean'))
    _assert_params_equal(snowy.parameters(), expected,
                         loose=PIXEL_BOUNDARY_PARAMS)
    assert expected['area'] < basin.get_parameter('area')


@pytest.mark.needs_lapack
@pytest.mark.parametrize('method', list(UH_METHODS))
def test_unithydrograph_regression(basin, method):
    table = _baseline('baseline_unithydrographs.csv', index_col=None)
    expected = table[(table['kind'] == basin.fid)
                     & (table['method'] == method)]
    if expected.empty:
        pytest.skip(f'{method} not valid for {basin.fid}')
    uh = UH_METHODS[method]().unit_hydrograph(basin, 0.5)
    result = uh.params
    for _, row in expected.iterrows():
        assert result[row['param']] == pytest.approx(row['value'], rel=1e-6)
    # a unit hydrograph must hold 1 mm of runoff over the basin area
    uh = uh.unithydro
    volume = np.trapezoid(uh.values, uh.index.values * 3600)
    area = basin.get_parameter('area')
    assert volume / area / 1e3 == pytest.approx(1, rel=1e-3)


def test_compute_params_accepts_geography_kwargs(basin):
    wshed = basin.copy()
    wshed.compute_params(geography_kwargs={'perimeter_resolution': 1})
    assert (wshed.get_parameter('perimeter')
            >= basin.get_parameter('perimeter'))


def test_curve_number_conditions(basin):
    # cn is the input map (AMC II); cn1 / cn3 are corrected cell by cell
    params = basin.parameters()
    assert params['cn1'] < params['cn'] < params['cn3']
    assert 'cn2' not in params.index
    wshed = basin.copy()
    wshed.compute_params()  # processing again changes nothing
    assert wshed.get_parameter('cn') == pytest.approx(params['cn'])
    assert wshed.get_parameter('cn3') == \
        pytest.approx(params['cn3'])


def test_amc_argument_removed(basin):
    with pytest.raises(TypeError, match='loss.SCS'):
        RiverBasin(basin=basin.basin, dem=basin.dem, amc='III')


@pytest.mark.parametrize('amc, key', [('I', 'cn1'), ('dry', 'cn1'),
                                      ('II', 'cn'), ('III', 'cn3'),
                                      ('wet', 'cn3')])
def test_scs_loss_takes_curve_number_from_basin(basin, amc, key):
    from hydrocivil import loss
    params = loss.SCS(amc=amc).resolve(basin)
    assert params['cn'] == basin.get_parameter(key)
    # an explicit curve number (AMC II) is corrected for the condition
    explicit = loss.SCS(cn=70, amc=amc).resolve(basin)['cn']
    assert explicit == pytest.approx(loss.cn_correction(70, amc))


# ------------------------- rainfall-runoff workflow ------------------------- #
@pytest.mark.needs_lapack
@pytest.mark.parametrize('timestep', [1, 0.5, 0.25])
def test_run_volume_equals_effective_rain(basin, timestep):
    from hydrocivil import RainStorm, loss, transform
    storm = RainStorm('SCS_I24', timestep=timestep, rain24=100).fit()
    storm.compute(24)
    wshed = basin.copy()
    wshed.loss = loss.SCS(amc='III')
    wshed.transform = transform.SCS()
    out = wshed.run(storm)
    assert set(out.data_vars) == {'pr', 'loss', 'pr_eff', 'q_direct',
                                  'q_base', 'q'}
    # t=0 stays undefined and rain = effective rain + losses
    assert bool(out.pr_eff.isel(time=0).isnull())
    rest = out.isel(time=slice(1, None))
    np.testing.assert_allclose(rest.pr_eff + rest.loss, rest.pr)
    np.testing.assert_allclose(
        out.pr.sel(time=storm.pr.time).isel(time=slice(1, None)),
        storm.pr.isel(time=slice(1, None)))
    area = wshed.get_parameter('area')
    volume = np.trapezoid(out.q.values, out.time.values * 3600) / area / 1e3
    assert volume == pytest.approx(float((out.pr_eff * timestep).sum()),
                                   rel=1e-6)
    assert float(out.time[0]) == 0
    assert 'SCS' in out.attrs['loss'] and "amc='III'" in out.attrs['loss']


@pytest.mark.needs_lapack
def test_run_with_baseflow_and_ndim_storm(basin):
    from hydrocivil import RainStorm, loss, transform, baseflow
    storm = RainStorm('SCS_II24', timestep=0.5, rain24=[50, 100]).fit()
    storm.compute([6, 24])
    wshed = basin.copy()
    wshed.loss = loss.SCS()
    wshed.transform = transform.Clark(X=0.5)
    wshed.baseflow = baseflow.Constant(2.0)
    out = wshed.run(storm)
    extra = set(storm.pr.dims) - {'time'}
    assert extra and extra <= set(out.q.dims)
    np.testing.assert_allclose(out.q - out.q_direct, 2.0)
    # more rain -> more runoff
    assert float(out.q.max()) > 2.0


def test_run_requires_methods(basin):
    with pytest.raises(RuntimeError, match='basin.loss'):
        basin.copy().run(None)


def test_methods_type_checked(basin):
    from hydrocivil import loss
    wshed = basin.copy()
    with pytest.raises(TypeError):
        wshed.transform = loss.SCS()
    with pytest.raises(TypeError):
        wshed.loss = 'SCS'


def test_equivalent_curvenumber(basin):
    curve = basin.get_equivalent_curvenumber()
    cn = basin.lulc.cn
    # undefined only for rainfall below the largest initial abstraction
    assert curve.iloc[-1] == curve.iloc[-1]
    assert curve.isnull().sum() < len(curve) / 2
    curve = curve.dropna()
    assert float(cn.min()) - 1e-6 <= curve.min()
    assert curve.max() <= float(cn.max()) + 1e-6


def test_lulc_counts_fractions_sum_one(basin):
    from hydrocivil.gis.raster import raster_counts
    counts = raster_counts(basin.lulc.cn)
    assert counts['fraction'].sum() == pytest.approx(1)
    assert list(counts.columns) == ['class', 'fraction']


def test_geoparams_dataset(basin):
    from hydrocivil.basin import concat_params
    ds = basin.geoparams
    assert list(ds.basin.values) == [basin.fid]
    assert ds['area'].attrs['units'] == 'km2'
    assert ds['mriverlen'].dims == ('basin',)
    table = basin.params_table()
    assert table.loc['area', 'units'] == 'km2'
    assert table.loc['area', basin.fid] == basin.get_parameter('area')
    other = basin.copy()
    other.fid = 'other'
    other.geoparams = other.geoparams.assign_coords(basin=['other'])
    both = concat_params([basin, other])
    assert list(both.basin.values) == [basin.fid, 'other']
    np.testing.assert_allclose(both['area'], basin.get_parameter('area'))


def test_set_parameter(basin):
    wshed = basin.copy()
    wshed.set_parameter('tc', 3.5, units='hr')
    assert wshed.get_parameter('tc') == 3.5
    assert wshed.geoparams['tc'].attrs['units'] == 'hr'
    with pytest.raises(KeyError):
        wshed.get_parameter('nope')

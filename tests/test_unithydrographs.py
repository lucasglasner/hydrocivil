"""Unit hydrograph tests that do not need a full RiverBasin."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hydrocivil import LumpedUnitHydrograph

GEOPARAMS = pd.Series({'area': 100., 'mriverlen': 20., 'meanslope': 0.1,
                       'out2centroidlen': 8., 'cn': 75., 'tc': 3.})

pytestmark = pytest.mark.needs_lapack


@pytest.fixture(params=[1, 0.5, 0.25])
def uh(request):
    return LumpedUnitHydrograph('SCS', GEOPARAMS).compute(request.param)


def _volume_mm(q: xr.DataArray | pd.Series, area: float) -> float:
    t = q.time.values if isinstance(q, xr.DataArray) else q.index.values
    return np.trapezoid(np.asarray(q), t * 3600) / area / 1e3


def test_unit_hydrograph_holds_1mm(uh):
    assert _volume_mm(uh.unithydro, GEOPARAMS['area']) == pytest.approx(1)
    assert float(uh.unithydro.min()) >= 0
    assert uh.unithydro.iloc[0] == 0 and uh.unithydro.iloc[-1] == 0
    np.testing.assert_allclose(np.diff(uh.unithydro.index), uh.timestep)


def test_single_pulse_reproduces_unit_hydrograph(uh):
    # 1 mm during the first time step (pulse reported at t = timestep)
    pulse = xr.DataArray([np.nan, 1., 0.], dims=['time'],
                         coords={'time': [0, uh.timestep, 2 * uh.timestep]},
                         attrs={'units': 'mm'})
    q = uh.convolve(pulse)
    n = len(uh.unithydro)
    np.testing.assert_allclose(q.values[:n], uh.unithydro.values)
    np.testing.assert_allclose(q.time.values[:n], uh.unithydro.index.values)


def test_rate_and_depth_inputs_are_equivalent(uh):
    depth = xr.DataArray([np.nan, 2., 5., 1.], dims=['time'],
                         coords={'time': np.arange(4) * uh.timestep},
                         attrs={'units': 'mm'})
    rate = (depth / uh.timestep).assign_attrs(units='mm/hr')
    xr.testing.assert_allclose(uh.convolve(depth), uh.convolve(rate))
    volume = _volume_mm(uh.convolve(depth), GEOPARAMS['area'])
    assert volume == pytest.approx(8)


def test_numpy_input_is_depth_starting_at_zero(uh):
    q = uh.convolve(np.array([1., 0.]))
    assert float(q.time[0]) == 0
    np.testing.assert_allclose(q.values[:len(uh.unithydro)],
                               uh.unithydro.values)


def test_timestep_mismatch_raises(uh):
    rain = xr.DataArray([0., 1., 1.], dims=['time'],
                        coords={'time': np.arange(3) * uh.timestep * 2},
                        attrs={'units': 'mm'})
    with pytest.raises(RuntimeError):
        uh.convolve(rain)


@pytest.mark.parametrize('method, kwargs', [
    ('Linsley', {'C_t': 0.323, 'n_t': 0.422, 'C_p': 144.141, 'n_p': -0.796,
                 'C_b': 5.377, 'n_b': 0.805}),
    ('Gray', {'a': 24.48, 'b': 0.155}),
])
def test_resampled_unit_hydrographs(method, kwargs):
    for timestep in (1, 0.5, 0.25):
        uh = LumpedUnitHydrograph(method, GEOPARAMS).compute(timestep,
                                                             **kwargs)
        assert _volume_mm(uh.unithydro, GEOPARAMS['area']) == pytest.approx(1)
        assert float(uh.unithydro.min()) >= 0
        np.testing.assert_allclose(np.diff(uh.unithydro.index), timestep)

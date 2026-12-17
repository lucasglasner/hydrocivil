"""
RainStorm / IDF tests.

Core invariants of a synthetic storm:
    * the cumulative curve starts at 0 at t=0,
    * it accumulates exactly the rainfall of the requested duration
      (rain24 for a 24 h storm),
    * pulses (pr_depth) and intensities (pr) are consistent with the
      numerical difference of the cumulative curve,
    * everything works for N-dimensional inputs.
"""
import numpy as np
import pytest
import xarray as xr

from hydrocivil import RainStorm

def _xfail(reason):
    return pytest.mark.xfail(strict=True, reason=f'Etapa 1: {reason}')


STORM_TYPES = [
    ('SCS_I24', {}),
    ('SCS_II24', {}),
    ('G2_Espildora1979', {}),
    ('G3p50_Varas1985', {}),
    ('norm', {}),
    ('gamma', {'a': 2}),
    ('alternating_block', {}),
    ('triangular', {}),
]
TIMESTEPS = [1, 0.5, 0.25]


def _expected_rain(storm: RainStorm, duration) -> xr.DataArray:
    return storm.rdf.interp(duration=duration).reset_coords(drop=True)


def _storm(storm_type, timestep=0.5, rain24=100, **kwargs):
    return RainStorm(storm_type, timestep=timestep, rain24=rain24,
                     **kwargs).fit()


# ------------------------------- mass balance ------------------------------- #
# scipy distributions with pdf(0) > 0 start the cumulative curve above zero
STORM_TYPES_T0 = [pytest.param(*p, marks=_xfail('cumulative curve of a '
                                                 'scipy distribution with '
                                                 'pdf(0)>0 starts above 0'))
                  if p[0] == 'norm' else p for p in STORM_TYPES]


@pytest.mark.parametrize('timestep', TIMESTEPS)
@pytest.mark.parametrize('storm_type, kwargs', STORM_TYPES_T0)
def test_24h_storm_accumulates_rain24(storm_type, kwargs, timestep):
    storm = _storm(storm_type, timestep, **kwargs).compute(24)
    assert float(storm.pr_cum.isel(time=0)) == 0
    assert float(storm.pr_cum.isel(time=-1)) == pytest.approx(100, abs=1e-6)
    assert float(storm.pr_depth.sum('time')) == pytest.approx(100, abs=1e-6)
    assert float((storm.pr * timestep).sum('time')) == pytest.approx(
        100, abs=1e-6)


@pytest.mark.parametrize('duration', [3, 6, 12])
@pytest.mark.parametrize('storm_type, kwargs', STORM_TYPES)
def test_storm_accumulates_rdf_for_multiple_durations(storm_type, kwargs,
                                                      duration):
    storm = _storm(storm_type, **kwargs).compute(duration)
    expected = float(_expected_rain(storm, duration))
    assert float(storm.pr_cum.isel(time=-1)) == pytest.approx(expected,
                                                              abs=1e-6)


@pytest.mark.xfail(strict=True, reason='Etapa 1: alternating block loses '
                   'mass when the duration is not a multiple of the timestep')
def test_altblock_non_multiple_duration_mass():
    storm = _storm('alternating_block', timestep=0.5).compute(12.3)
    expected = float(_expected_rain(storm, 12.3))
    assert float(storm.pr_cum.isel(time=-1)) == pytest.approx(expected,
                                                              abs=1e-6)


def test_pr_depth_is_difference_of_cumulative():
    storm = _storm('SCS_I24').compute(24)
    diff = storm.pr_cum.diff('time')
    np.testing.assert_allclose(storm.pr_depth.isel(time=slice(1, None)),
                               diff, atol=1e-9)


# ----------------------------- t=0 convention ------------------------------ #
@pytest.mark.xfail(strict=True, reason='Etapa 1: pr and pr_depth must be NaN '
                   'at t=0 (pulses are defined by the difference with the '
                   'previous time step)')
@pytest.mark.parametrize('storm_type, kwargs', STORM_TYPES)
def test_t0_pulses_are_nan(storm_type, kwargs):
    storm = _storm(storm_type, **kwargs).compute(24)
    assert bool(storm.pr.isel(time=0).isnull().all())
    assert bool(storm.pr_depth.isel(time=0).isnull().all())
    assert float(storm.pr_cum.isel(time=0)) == 0


def test_idf_at_zero_duration():
    storm = _storm('SCS_I24')
    assert bool(storm.idf.sel(duration=0).isnull().all())
    assert float(storm.rdf.sel(duration=0)) == 0


# ------------------------------- N dimensions ------------------------------- #
def test_ndim_storm_with_onset_and_tail():
    rain24 = xr.DataArray([[50., 100.], [80., 120.]], dims=['y', 'x'])
    duration = xr.DataArray([[24., 12.], [6., 24.]], dims=['y', 'x'])
    onset = xr.DataArray([[0., 2.], [3., 0.]], dims=['y', 'x'])
    storm = RainStorm('SCS_II24', timestep=1, rain24=rain24).fit()
    storm.compute(target_duration=duration, onset_time=onset,
                  tail_duration=5)

    assert set(storm.pr.dims) == {'time', 'y', 'x'}
    # total time = max(duration) + max(onset) + tail
    assert float(storm.time.max()) == pytest.approx(24 + 3 + 5)
    expected = _expected_rain(storm, duration)
    np.testing.assert_allclose(storm.pr_cum.isel(time=-1), expected,
                               atol=1e-6)
    np.testing.assert_allclose(storm.pr_depth.sum('time'), expected,
                               atol=1e-6)
    # no rain before the onset of each cell
    for (iy, ix), t_on in np.ndenumerate(onset.values):
        before = storm.pr_cum.isel(y=iy, x=ix).sel(time=slice(None, t_on))
        assert float(before.max()) == 0


STORM_TYPES_VECTOR = [pytest.param(*p, marks=_xfail('alternating block fails '
                                                     'when rain24 has a '
                                                     'dimension without '
                                                     'coordinates'))
                      if p[0] == 'alternating_block' else p
                      for p in STORM_TYPES]


@pytest.mark.parametrize('storm_type, kwargs', STORM_TYPES_VECTOR)
def test_vector_rain24(storm_type, kwargs):
    rain24 = xr.DataArray([40., 80., 120.], dims=['member'])
    storm = RainStorm(storm_type, timestep=0.5, rain24=rain24,
                      **kwargs).fit().compute(24)
    np.testing.assert_allclose(storm.pr_cum.isel(time=-1), rain24, atol=1e-6)


# ---------------------------------- IDF fit --------------------------------- #
@pytest.mark.needs_lapack
@pytest.mark.parametrize('idf_model_type', [1, 2, 3])
def test_idf_fit_with_reference_gauge(idf_model_type):
    storm = RainStorm('SCS_I24', timestep=0.5, rain24=100).fit(
        ref_pgauge='Quinta Normal', idf_model_type=idf_model_type)
    storm.compute(24)
    assert float(storm.pr_cum.isel(time=-1)) == pytest.approx(100, rel=1e-3)
    assert float(storm.rsquared_) > 0.9


def test_unknown_storm_type():
    with pytest.raises(ValueError):
        RainStorm('not_a_storm', timestep=1, rain24=100)

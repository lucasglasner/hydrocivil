"""
Loss, transform and baseflow method objects (without a basin).
"""
import numpy as np
import pytest
import xarray as xr

from hydrocivil import baseflow, loss, transform


@pytest.fixture
def pr():
    time = np.arange(0, 6.5, 0.5)
    values = np.r_[np.nan, np.full(time.size - 1, 10.0)]
    return xr.DataArray(values, coords={'time': time}, dims='time',
                        attrs={'units': 'mm/hr'})


@pytest.mark.parametrize('method', [
    loss.SCS(cn=75),
    loss.Horton(f0=20, fc=2, k=1),
    loss.Philip(S=10, K=2),
    loss.GreenAmpt(K=5, p=0.45, theta_s=0.1, psi=100),
])
def test_loss_methods_without_basin(method, pr):
    pr_eff, losses = method.compute(pr)
    assert bool(pr_eff.isel(time=0).isnull())
    rest = slice(1, None)
    np.testing.assert_allclose((pr_eff + losses).isel(time=rest),
                               pr.isel(time=rest))
    assert float(pr_eff.min()) >= 0
    assert losses.name == 'loss'


def test_loss_missing_parameters(pr):
    with pytest.raises(ValueError, match='missing'):
        loss.Horton(f0=20).compute(pr)
    with pytest.raises(ValueError, match='curve number'):
        loss.SCS().compute(pr)


def test_loss_rejects_unknown_parameters():
    with pytest.raises(TypeError):
        loss.Horton(f0=1, fc=1, k=1, nope=2)
    with pytest.raises(ValueError):
        loss.SCS(cn=70, amc='IV')


def test_transform_validation():
    with pytest.raises(ValueError, match='R'):
        transform.Clark()
    with pytest.raises(ValueError, match='X'):
        transform.Clark(X=1.5)
    with pytest.raises(ValueError, match='coefficients'):
        transform.Linsley()
    with pytest.raises(ValueError, match='coefficients'):
        transform.Gray()
    assert repr(transform.Clark(X=0.5)) == "Clark(X=0.5, tc_formula='SCS')"
    assert transform.Linsley(dga=True, zone='II')._uh_kwargs() == \
        {'DGAChileParams': True, 'DGAChileZone': 'II'}


def test_baseflow_methods():
    time = xr.DataArray(np.arange(0, 49.0), dims='time')
    q = baseflow.Constant(3).compute(time)
    np.testing.assert_allclose(q, 3)
    q = baseflow.Recession(q0=10, k=0.5).compute(time)
    assert float(q.sel(time=24)) == pytest.approx(5)
    assert float(q.sel(time=48)) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        baseflow.Recession(q0=1, k=1.5)
    with pytest.raises(ValueError):
        baseflow.Constant(-1)

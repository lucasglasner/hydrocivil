"""
SCS synthetic unit hydrograph.
"""

import numpy as np
import pandas as pd
import warnings
from math import gamma
from scipy.interpolate import interp1d
from typing import Tuple

from .base import TransformMethod


def SUH_SCS(area: float, tc: float, tstep: float, prf: float = 484,
            threshold: float = 1e-10,
            interp_kwargs: dict = {'kind': 'quadratic'}
            ) -> Tuple[pd.Series, pd.Series]:
    """
    U.S.A Soil Conservation Service (SCS) synthetic unit hydrograph.

    The SCS model for unit hydrograph calculation is based on a triangular unit
    hydrograph and a dimensionless unit hydrograph. The model assumes that the
    unit hydrograph can be characterized as a function of the peak flow 'q_p'
    and peak time 't_p'. The equations are:

    t_p = 0.6 * t_c + dt / 2
    q_p = prf * area / t_p

    where t_c is the basin concentration time, dt the reference rain duration
    and timestep and prf the peak rate factor. The dimensionless unit
    hydrograph comes from solving the so called 'gamma equation', which is:

    q / q_p = exp(m) * ((t / t_p) ^ m) * exp(-m * (t / t_p))

    where 'm' is a shape parameter related to the prf by the equation:

    prf = C * m**(m + 1) / exp(m) / Γ(m+1)

    where Γ is the gamma function and C a constant equal to 645.33 for
    imperial units, and 0.2787 for SI units. The peak rate factor
    for the traditional SCS unit hydrograph is equal to PRF = 484 (imperial
    units) or PRF = 0.208 (SI units). However recent literature (?? HEC-HMS ??)
    says it can vary with basin geomorphological parameters for a range of at
    least 100 - 600 (imperial units).

    References:
        Bhunya, P. K., Panda, S. N., & Goel, M. K. (2011).
        Synthetic unit hydrograph methods: a critical review.
        The Open Hydrology Journal, 5(1).

        Natural Resources Conservation Service. Chapter 16 - Hydrographs.
        National Engineering Handbook Part 630 - Hydrology. United States
        Department of Agriculture (USDA), 2007

        Chow Ven, T., Te, C. V., RC, M. D., & Mays, L. W. (1988).
        Applied hydrology. McGraw-Hill Book Company.

    Args:
        area (float): Basin area (km2)
        tc (float): Basin concentration time (hours)
        tstep (float): Unit hydrograph discretization time step in hours.
        prf (float): peak rate factor (imperial units). Defaults to 484. 
        threshold (float): Iteration error for the m parameter calculation 
            based on the given peak rate factor (prf). Defaults to 1e-10. 
        interp_kwargs (dict, optional): args passed to
            scipy.interpolation.interp1d function. 
            Defaults to {'kind':'quadratic'}.

    Returns:
        uh, (qp, tp, tb, tstep) (tuple):
            (unit hydrograph),
            (Peak runoff (L/s/km2/mm), peak time (hours), base time (hours),
            time step (hours)))

    """
    def _iterfunc(target_prf: float, m: float) -> float:
        """
        Args:
            target_prf (float): target peak rate factor
            m (float): input m parameter

        Returns:
            (float): updated m parameter
        """
        C = 645.33
        a = target_prf * np.exp(m)
        b = gamma(m+1) / C
        return (a*b)**(1/(m+1))

    def _solve4m(target_prf: float, threshold: float) -> float:
        """
        This function computes m for a given prf.

        Args:
            target_prf (float): peak rate factor (imperial units)
            threshold (float): Iteration threshold.
        """
        m0 = 0
        while True:
            m = _iterfunc(target_prf, m0)
            if abs(m-m0) < threshold:
                return m
            else:
                m0 = m

    # Unit hydrograph shape
    m = _solve4m(prf, threshold=threshold)
    t_shape = [np.arange(0, 2+0.1, 0.1),
               np.arange(2.2, 4+0.2, 0.2),
               np.arange(4.5, 20+0.5, 0.5)]
    t_shape = np.hstack(t_shape)
    q_shape = np.exp(m)*t_shape**m*np.exp(-m*t_shape)

    # Unit hydrograph paremeters
    tp = tc*0.6+tstep/2
    tb = 2.67*tp
    qp = prf*area/tp*(0.0283/2.58/25.4)  # International units
    uh = pd.Series(qp*q_shape, index=t_shape*tp)

    # Interpolate to new time resolution
    ntime = np.arange(uh.index[0], uh.index[-1]+tstep, tstep)
    f = interp1d(uh.index, uh.values,
                 fill_value='extrapolate', **interp_kwargs)
    uh = f(ntime)
    uh = pd.Series(uh, index=ntime)
    uh = uh.where(uh > 0).fillna(0)

    # Ensure that the unit hydrograph acummulates a volume of 1mm
    volume = np.trapezoid(uh, uh.index*3600)/1e6/area*1e3
    uh = uh/volume
    params = (qp, tp, tb, tstep, prf)
    params = pd.Series(
        params, index=['prf', 'qpeak', 'tpeak', 'tbase', 'tstep'])
    uh.name, params.name = 'SCS_m3 s-1 mm-1', 'Params_SCS'
    return uh, params


def tstep_correction(tstep: float, tp: float) -> float:
    """
    This functions checks if the selected timestep can be used
    as the unit hydrograph time resolution (unitary time) for Snyder
    or Linsley methods.

    Args:
        tstep (float): Desired time step in hours
        tp (float): Raw unit hydrograph peak time (tu) in hours.

    Raises:
        RuntimeError: If selected tstep exceeds a 10% change of
            unit hydrograph storm duration/peak time.

    Returns:
        float: Fixed timestep and peak time in hours
    """
    tu = tp/5.5
    if tstep > tu*0.5:
        warnings.warn('tstep exceeds tu/2, changing tstep to tu = tp/5.5')
        return tu, tp
    if (tstep < tu+0.1) and (tstep > tu-0.1):
        return tstep, tp
    else:
        tp = tp+0.25*(tstep-tu)
        return tstep, tp


class SCS(TransformMethod):
    """
    SCS dimensionless unit hydrograph transform.

    Args:
        tc (float, optional): Concentration time (hours). If None it is taken
            from the basin parameter 'tc' or computed with tc_formula.
        tc_formula (str, optional): Concentration time formula ('SCS',
            'Kirpich', 'California', 'Giandotti', 'Spain', ...). Defaults to
            'SCS' (NEH 630 lag formula, with the AMC II curve number).
        prf (float, optional): Peak rate factor. Defaults to 484.
    """
    method = 'SCS'
    parameters = ('tc', 'tc_formula', 'prf')

    def __init__(self, tc: float = None, tc_formula: str = 'SCS',
                 prf: float = None) -> None:
        super().__init__(tc=tc, tc_formula=tc_formula, prf=prf)

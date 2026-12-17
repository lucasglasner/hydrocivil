"""
Clark synthetic unit hydrograph.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from typing import Tuple

from .base import TransformMethod


def SUH_Clark(area: float, tc: float, tstep: float,
              R: float = None, X: float = None,
              timearea: pd.Series = None, tolerance: float = 1e-5,
              interp_kwargs: dict = {'kind': 'quadratic'}
              ) -> Tuple[pd.Series, pd.Series]:
    """
    Clark (1945) instantaneous unit hydrograph model. 

    The Clark's model indicates that the basin response can be computed from a
    time-area relationship, the concentration time and a storage coefficient R.
    The model assumes that the basin behaves like a linear reservoir following
    the equation:

        dS/dt = I(t) - Q(t)
        S(t) = R * Q(t)

    If a 1mm pulse is homogeneously and instantaneously distributed on the
    basin area the input runoff of Clark linear model will be exactly equal
    to the time-area curve. So, solving the previous equation with a finite
    difference approach leads to: 

        c = (dt / (R + 0.5 * dt))
        Q(t)= c * I(t) + (1 - c) * Q(t-1) 

    which can be solved iteratively from a given time-area curve I(t), 
    a timestep dt and the R storage parameter.

    The time-area curve of the basin is a complex function of the basin 
    geomorphology and hydraulic properties, and should go between 0 in the 
    basin outlet to the concentration time on the farthest hydrological point. 

    The R parameter is a function of the basin properties, however is 
    commonly estimated through empirical formulas. The most common is to 
    compute it from the concentration time with something like:

        X = R / (tc + R)
        R = X * t_c / (1 - X)

    where X is a coefficient determined through regional analyses. From HEC-HMS
    docs: "Smaller values of X result in short, steeply rising unit hydrographs
    and may be representative of urban watersheds. Larger values of X result
    in broad, slowly rising unit hydrographs and may be representative of flat,
    swampy watersheds."

    References:
        Clark, C. O. (1945). Storage and the unit hydrograph. Transactions of
        the American Society of Civil Engineers, 110(1), 1419-1446.

    Args:
        area (float): Basin area (km2)
        tc (float): Basin concentration time (hours)
        R (float): Linear reservoir storage coefficient (hours). Usually an 
            empirical function of the concentration time.
        X (float): Fractional coefficient used to derive R from tc with the
            formula X = R / (tc + R).
        tstep (float): Unit hydrograph discretization time step in hours.
        timearea (pandas.Series, optional): A user defined dimensionless
            time-area curve with dimensionless time (t/tc) in the index and 
            dimensionless area in values (A/A_basin). If None will use the 
            HEC-HMS default time-area curve. Defaults to None.
        tolerance (float, optional): Tolerance for solving the linear
            reservoir ODE. Defaults to 1e-5.
        interp_kwargs (dict, optional): args passed to
            scipy.interpolation.interp1d function. 
            Defaults to {'kind':'quadratic'}.

    Returns:
        uh, (qp, tp, tc, R) (tuple)
    """
    text = "SUH_Clark() missing 1 required positional argument: 'R' or 'X'"
    if R is None:
        if X is not None:
            if X < 0 or X > 1:
                raise ValueError("X must be between 0 and 1")
            R = X * tc / (1 - X)
        else:
            raise TypeError(text)

    c = 2*tstep/(2*R+tstep)
    if timearea is None:
        t_shape = np.arange(0, 1+0.1, 0.1)
        At_shape = np.full(t_shape.shape, np.nan)
        At_shape[t_shape <= 1/2] = 1.414*(t_shape[t_shape <= 1/2])**1.5
        At_shape[t_shape > 1/2] = 1-1.414*(1-t_shape[t_shape > 1/2])**1.5
        timearea = pd.Series(At_shape, index=t_shape)
    timearea.index = timearea.index*tc

    # Interpolate to new time resolution
    ntime = np.arange(timearea.index[0], timearea.index[-1]+tstep, tstep)
    f = interp1d(timearea.index, timearea.values, fill_value='extrapolate',
                 **interp_kwargs)
    timearea = pd.Series(f(ntime), index=ntime)
    timearea = timearea.diff().fillna(0)
    q_in = timearea*1e3/3600

    # Main loop
    uh, time = [0], [0]
    i = 0
    while True:
        i = i+1
        if i < len(q_in):
            qout = q_in.iloc[i]*c+uh[i-1]*(1-c)
        else:
            qout = uh[i-1]*(1-c)
        uh.append(qout)
        time.append(tstep*i)
        if uh[i] < tolerance:
            break
    uh = pd.Series(uh, index=time)
    uh = (uh.shift(1)+uh)/2
    uh = uh.where(uh > 0).fillna(0)
    uh = uh*area

    # Ensure that the unit hydrograph acummulates a volume of 1mm
    volume = np.trapezoid(uh, uh.index*3600)/1e6/area*1e3
    uh = uh/volume
    params = (uh.max(), uh.idxmax(), tc, R)
    params = pd.Series(params, index=['qpeak', 'tpeak', 'tc', 'R'])
    uh.name, params.name = 'Clark_m3 s-1 mm-1', 'Params_Clark'
    return uh, params


class Clark(TransformMethod):
    """
    Clark unit hydrograph transform (time-area curve routed through a linear
    reservoir).

    Args:
        R (float, optional): Storage coefficient (hours).
        X (float, optional): Ratio R / (tc + R), between 0 and 1. Used when
            R is not given. One of R or X is required: there is no default
            because the storage coefficient depends strongly on the basin.
        tc (float, optional): Concentration time (hours). If None it is taken
            from the basin parameter 'tc' or computed with tc_formula.
        tc_formula (str, optional): Concentration time formula. Defaults to
            'SCS'.
    """
    method = 'Clark'
    parameters = ('R', 'X', 'tc', 'tc_formula')

    def __init__(self, R: float = None, X: float = None, tc: float = None,
                 tc_formula: str = 'SCS') -> None:
        if R is None and X is None:
            raise ValueError('Clark needs the storage coefficient R (hours) '
                             'or X = R / (tc + R).')
        if X is not None and not 0 < X < 1:
            raise ValueError('X must be between 0 and 1')
        super().__init__(R=R, X=X, tc=tc, tc_formula=tc_formula)

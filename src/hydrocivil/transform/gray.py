"""
Gray synthetic unit hydrograph.
"""

import numpy as np
import pandas as pd
from math import gamma
from scipy.interpolate import interp1d
from typing import Tuple

from .base import TransformMethod


def SUH_Gray(area: float, mriverlen: float, meanslope: float,
             a: float, b: float,
             interp_kwargs: dict = {'kind': 'quadratic'}
             ) -> Tuple[pd.Series, pd.Series]:
    """
    Gray's' method assumes a SUH that follows the gamma function, which
    reflects the theoretical result of a basin made of an infinite series
    of lineal reservoirs.

    The model suggests that the dimensionless unit hydrograph can be obtained
    by the equation:

    q_shape = 25 * y^(y+1) * exp(-y * t_shape) * (t_shape)^y / gamma(y + 1)

    where q_shape = q / q_peak and t_shape = t / t_p are the dimensionless
    coordinates of the unit hydrograph. y is the model parameter and gamma
    is the gamma function.

    Based on some regression analysis (?) Gray's method says that the y
    parameter is related to the peak time t_p by the equation:

        t_p / y = (2.676 / t_p + 0.0139)^(-1)
        y = 2.676 + 0.0139 * t_p

    where (t_p / y) would be a measure of the storage property of the watershed,
    or the travel time required for water to pass through a given reach.

    (t_p / y) is naturally dependant of the basin geomorphology so the method
    suggests a relationship of the kind:

        t_p / y = a * ( L / sqrt(S))^b

    where a and b are empirical parameters possibly dependant of geomorphology
    and land cover. Note that this equation in relation with the previous one
    allows to compute the y parameter frmo t_p, so the only real parameters
    of the model are the empirical a and b of the geomorphology equation.


    References:
        Bhunya, P. K., Panda, S. N., & Goel, M. K. (2011).
        Synthetic unit hydrograph methods: a critical review.
        The Open Hydrology Journal, 5(1).

        Bras, R. L. (1990). Hydrology: an introduction to hydrologic science.

    Args:
        area (float): Basin area (km2)
        mriverlen (float): Main channel length (km)
        meanslope (float): Basin mean slope (m/m)
        a, b (float): Gray's model parameters.
        tstep (float): Unit hydrograph target unitary time (tu) in hours.
        interp_kwargs (dict, optional): args passed to
            scipy.interpolation.interp1d function. 
            Defaults to {'kind':'quadratic'}.

    """
    alpha, beta = 2.676, 0.0139
    y = alpha/(1-beta*a*((mriverlen / np.sqrt(meanslope))**b))
    tp = (y-alpha)/beta  # minutes
    tp = tp/60  # hours

    tstep = tp/5.5

    t_shape = np.arange(0, 10+0.1, 0.1)
    q_shape = 25*y**(y+1)*np.exp(-y*t_shape)*(t_shape)**(y)/gamma(y+1)

    uh = pd.Series(q_shape, index=t_shape*tp)
    uh = uh*area/360/(0.25*tp)

    # Interpolate to new time resolution
    ntime = np.arange(uh.index[0], uh.index[-1]+tstep, tstep)
    f = interp1d(uh.index, uh.values, fill_value='extrapolate',
                 **interp_kwargs)
    uh = f(ntime)
    uh = pd.Series(uh, index=ntime)
    uh = uh.where(uh > 0).fillna(0)

    # Ensure that the unit hydrograph acummulates a volume of 1mm
    volume = np.trapezoid(uh, uh.index*3600)/1e6/area*1e3
    uh = uh/volume
    params = (uh.max(), tp, tstep, y, a, b)
    params = pd.Series(params, index=['qpeak', 'tpeak', 'tstep',
                                      'y', 'a', 'b'])
    uh.name, params.name = 'Gray_m3 s-1 mm-1', 'Params_Gray'
    return uh, params


class Gray(TransformMethod):
    """
    Gray synthetic unit hydrograph transform.

    Args:
        dga (bool, optional): Use the regional coefficients calibrated for
            Chile (DGA). Defaults to False.
        a, b (float, optional): Gray coefficients. Required when dga is
            False.
    """
    method = 'Gray'
    parameters = ('dga', 'a', 'b')

    def __init__(self, dga: bool = False, a: float = None, b: float = None
                 ) -> None:
        if not dga and (a is None or b is None):
            raise ValueError('Gray needs dga=True or the coefficients a, b')
        super().__init__(dga=dga, a=a, b=b)

    def _uh_kwargs(self) -> dict:
        if self.params.get('dga'):
            return {'DGAChileParams': True}
        return {'a': self.params['a'], 'b': self.params['b']}

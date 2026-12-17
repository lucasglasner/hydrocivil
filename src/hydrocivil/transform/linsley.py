"""
Linsley synthetic unit hydrograph.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from typing import Tuple

from .base import TransformMethod


def SUH_Linsley(area: float, mriverlen: float, out2centroidlen: float,
                meanslope: float,
                C_t: float, n_t: float,
                C_p: float, n_p: float,
                C_b: float, n_b: float,
                interp_kwargs: dict = {'kind': 'quadratic'}
                ) -> Tuple[pd.Series, pd.Series]:
    """
    Linsley unit hydrograph (UH) is a similar formulation of the well known
    Snyder UH. The difference is that Linsley's UH uses a different formula
    for the peak flow like this:

        tp = Ct * (L * Lg / sqrt(S)) ^ nt
        qp = Cp * tp ^ np
        tb = Cb * tp ^ nb

    Where L, Lg and S are basin main channel length, distance between the basin
    outlet and centroid, and basin mean slope.

    Ct, nt are shape parameters for the peak time,
    Cp, np are shape parameters for the peak flow,
    Cb, nb are shape parameters for the base flow

    *** Shape paremeters probably depend on hydrological soil properties,
    land cover use and geomorphology.

    Just like the Snyder UH, the Linsley UH is defined for a rain duration of

        tu = tp / 5.5

    References:
        Manual de calculo de crecidas y caudales minimos en cuencas sin
        informacion fluviometrica. Republica de Chile, Ministerio de Obras
        Publicas (MOP), Dirección General de Aguas (DGA) (1995).

        Metodo para la determinación de los hidrogramas sintéticos en Chile,
        Arteaga F., Benitez A., División de Estudios Hidrológicos,
        Empresa Nacional de Electricidad S.A (1985).

    Args:
        area (float): Basin area (km2)
        mriverlen (float): Main channel length (km)
        out2centroidlen (float): Distance from basin outlet to centroid (km)
        meanslope (float): Basin mean slope (m/m)
        C_t, n_t, C_p, n_p, C_b, n_b (float): Linsley model parameters.
        interp_kwargs (dict, optional): args passed to
            scipy.interpolation.interp1d function. 
            Defaults to {'kind':'quadratic'}.


    Returns:
        uh, (qpR, tpR, tbR, tuR) (tuple):
            (unit hydrograph),
            (Peak runoff (m3/s/km2/mm), peak time (hours), time step (hours)))
    """

    tp = C_t * (mriverlen*out2centroidlen / np.sqrt(meanslope))**n_t

    # Adjust storm duration to the UH timestep
    tpR = tp
    tstep = tp/5.5
    qpR = C_p*tpR**(n_p)
    tbR = C_b*tpR**(n_b)

    # Unit hydrograph shape
    t_shape = np.array([0, 0.3, 0.5, 0.6, 0.75, 1, 1.3, 1.5, 1.8, 2.3, 2.7, 3])
    q_shape = np.array([0, 0.2, 0.4, 0.6, 0.80, 1, 0.8, 0.6, 0.4, 0.2, 0.1, 0])

    # Compute unit hydrograph of duration equals tu
    uh = np.array(q_shape)*qpR
    uh = pd.Series(uh, index=np.array(t_shape)*tpR)

    # Interpolate to new time resolution
    ntime = np.arange(uh.index[0], uh.index[-1] + tstep, tstep)
    f = interp1d(uh.index, uh.values, fill_value='extrapolate',
                 **interp_kwargs)
    uh = f(ntime)
    uh = pd.Series(uh, index=ntime)
    uh = uh.where(uh > 0).fillna(0)

    # Ensure that the unit hydrograph acummulates a volume of 1mm
    volume = np.trapezoid(uh, uh.index*3600)/1e6  # mm
    uh = uh/volume
    params = (qpR/volume*area/1e3, tpR, tbR,
              tstep, C_t, n_t, C_p, n_p, C_b, n_b)
    params = pd.Series(params, index=['qpeak', 'tpeak', 'tbase', 'tstep',
                                      'C_t', 'n_t', 'C_p', 'n_p',
                                      'C_b', 'n_b'])
    uh.name, params.name = 'Linsley_m3 s-1 mm-1', 'Params_Linsley'
    return uh*area/1e3, params


class Linsley(TransformMethod):
    """
    Linsley synthetic unit hydrograph transform.

    Args:
        dga (bool, optional): Use the regional coefficients calibrated for
            Chile (DGA, Arteaga & Benitez). Defaults to False.
        zone (str, optional): DGA zone ('I', 'II', 'III', 'IV'). If None and
            dga is True, the zone is found from the basin centroid.
        C_t, n_t, C_p, n_p, C_b, n_b (float, optional): Linsley coefficients.
            Required when dga is False.
    """
    method = 'Linsley'
    parameters = ('dga', 'zone', 'C_t', 'n_t', 'C_p', 'n_p', 'C_b', 'n_b')
    _coefs = ('C_t', 'n_t', 'C_p', 'n_p', 'C_b', 'n_b')

    def __init__(self, dga: bool = False, zone: str = None, **coefs: float
                 ) -> None:
        super().__init__(dga=dga, zone=zone, **coefs)
        missing = [c for c in self._coefs if c not in self.params]
        if not dga and missing:
            raise ValueError(f'Linsley needs dga=True or the coefficients '
                             f'{missing}')

    def _uh_kwargs(self) -> dict:
        kwargs = {k: v for k, v in self.params.items()
                  if k not in ('dga', 'zone')}
        if self.params.get('dga'):
            kwargs = {'DGAChileParams': True,
                      'DGAChileZone': self.params.get('zone')}
        return kwargs

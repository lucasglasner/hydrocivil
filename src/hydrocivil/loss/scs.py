"""
SCS curve number loss method.
"""

import numpy as np
import xarray as xr
from dataclasses import dataclass
from numpy.typing import ArrayLike

from .base import LossMethod


@dataclass
class SCSParams:
    """Parameters for SCS Curve Number infiltration model."""
    cn: float | ArrayLike | xr.DataArray        # Curve Number (-)
    r: float | ArrayLike | xr.DataArray = 0.2   # Initial abstraction ratio (-)


def cn_correction(cn_II: int | float | ArrayLike,
                  amc: str) -> float | ArrayLike:
    """
    This function changes the curve number value according to antecedent
    moisture conditions (amc)...

    Args:
        cn_II (int|float|ArrayLike): curve number under normal condition
        amc (str): Antecedent moisture condition.
            Options: 'dry'|'I', 'wet'|'III' or 'normal'|'II'

    Raises:
        RuntimeError: If amc is different than 'dry', 'I', 'wet', 'III' or
            'normal', 'II'. 

    Returns:
        (float): adjusted curve number for given AMC

    Reference:
        Ven Te Chow (1988), Applied Hydrology. MCGrow-Hill
        Soil Conservation Service, Urban hydrology for small watersheds,
        tech. re/. No. 55, U. S. Dept. of Agriculture, Washington, D.E:., 1975.
    """
    if (amc == 'dry') or (amc == 'I'):
        cn_I = 4.2*cn_II/(10-0.058*cn_II)
        return cn_I
    elif (amc == 'normal') or (amc == 'II'):
        return cn_II
    elif (amc == 'wet') or (amc == 'III'):
        cn_III = 23*cn_II/(10+0.13*cn_II)
        return cn_III
    else:
        text = f'amc="{amc}"'
        text = text+' Unkown antecedent moisture condition.'
        raise RuntimeError(text)


def SCS_MaximumRetention(cn: int | float | ArrayLike,
                         cfactor: float = 25.4) -> float | ArrayLike:
    """
    Calculate SCS soil maximum potential retention.

    Args:
        cn (int|float|ArrayLike): Curve number (dimensionless)
        cfactor (float): Unit conversion factor.
            cfactor = 1 --> inches
            cfactor = 25.4 --> milimeters

    Returns:
        (float): maximum soil retention in mm by default
    """
    cn = np.asarray(cn, dtype=float)
    S = np.where(cn > 0, cfactor * (1000.0 / cn - 10.0), np.nan)
    return float(S) if S.ndim == 0 else S


def SCS_EquivalentCurveNumber(pr: int | float | ArrayLike,
                              pr_eff: int | float | ArrayLike,
                              r: float = 0.2,
                              cfactor: float = 25.4
                              ) -> float | ArrayLike:
    """
    Given a rainfall ammount and the related effective precipitation (surface
    runoff) observed, this function computes the equivalent curve number of the
    soil. 

    Args:
        pr (1D array_like or float): Precipitation in mm
        pr_eff (1D array_like or float): Effective precipitation in mm
        r (float, optional): Fraction of the maximum potential retention
            used on the initial abstraction calculation. Defaults to 0.2.
        cfactor (float): Unit conversion factor.
            cfactor = 1 --> inches
            cfactor = 25.4 --> milimeters

    Reference:
        Stowhas, Ludwig (2003). Uso del método de la curva número en cuencas
        heterogéneas. XVI Congreso de la Sociedad Chilena de Ingeniería
        Hidráulica. Pontificia Universidad Católica de Chile. Santiago, Chile.

    Returns:
        (1D array_like or float): Equivalent curve number. NaN where there is
            no runoff (pr_eff <= 0), because then any curve number with an
            initial abstraction larger than pr reproduces the observation.
    """
    pr = np.asarray(pr, dtype=float)
    pr_eff = np.asarray(pr_eff, dtype=float)
    a = r**2
    b = -2*r*pr-pr_eff*(1-r)
    c = pr**2-pr_eff*pr
    S_eq = (-b-(b**2-4*a*c)**0.5)/2/a
    CN_eq = 1000*cfactor/(S_eq+10*cfactor)
    CN_eq = np.where(pr_eff > 0, CN_eq, np.nan)
    return float(CN_eq) if CN_eq.ndim == 0 else CN_eq


def SCS_EffectiveRainfall(pr: int | float | ArrayLike,
                          cn: int | float | ArrayLike,
                          r: float = 0.2,
                          **kwargs: float) -> float | ArrayLike:
    """
    SCS formula for effective precipitation/runoff.

    Accepts scalars, lists, or numpy/xarray arrays. All operations are
    native numpy so no Python-level element iteration occurs.

    Args:
        pr (float|array): Precipitation depth [mm]
        cn (float|array): Curve Number [-]
        r (float): Initial abstraction ratio, default 0.2

    Returns:
        float|array: Effective rainfall depth [mm]

    Examples:
        >>> SCS_EffectiveRainfall(50, 80)
        22.89
        >>> SCS_EffectiveRainfall([10,20,30], 75)
        array([0., 2.45, 8.67])
    """
    pr = np.asarray(pr, dtype=float)
    cn = np.asarray(cn, dtype=float)
    valid_cn = cn[~np.isnan(cn)]
    if np.any(valid_cn < 0) or np.any(valid_cn > 100):
        raise ValueError("CN must be between 0 and 100")
    S = SCS_MaximumRetention(cn, **kwargs)
    Ia = r * S
    nan_mask = np.isnan(pr) | np.isnan(cn)
    excess = pr - Ia
    pr_eff = np.where(nan_mask | (excess <= 0), 0.0, excess**2 / (excess + S))
    pr_eff = np.where(nan_mask, np.nan, pr_eff)
    return float(pr_eff) if pr_eff.ndim == 0 else pr_eff


def SCS_Abstractions(pr: int | float | ArrayLike,
                     cn: int | float | ArrayLike,
                     r: float = 0.2,
                     **kwargs: float) -> float | ArrayLike:
    """
    SCS formula for overall water losses due to infiltration/abstraction.
    Losses are computed simply as total precipitation - total runoff. 

    Args:
        pr (array_like or float): Precipitation in mm 
        cn (array_like or float): Curve Number
        r (float, optional): Initial abstraction ratio. Default to 0.2.
        **kwargs are passed to SCS_MaximumRetention function


    Returns:
        (array_like): Losses/Abstraction/Infiltration
    """
    pr = np.asarray(pr, dtype=float)
    pr_eff = SCS_EffectiveRainfall(pr, cn, r=r, **kwargs)
    losses = pr - pr_eff
    return float(losses) if losses.ndim == 0 else losses


_AMC_ALIASES = {'I': 'I', 'dry': 'I', 'II': 'II', 'normal': 'II',
                'III': 'III', 'wet': 'III'}
# Basin parameter holding the (cell by cell corrected) mean curve number
_AMC_BASIN_PARAM = {'I': 'cn1', 'II': 'cn', 'III': 'cn3'}


class SCS(LossMethod):
    """
    SCS curve number loss method.

    Args:
        cn (float, optional): Curve number for normal antecedent moisture
            (AMC II). If None, the basin mean curve number is used.
        amc (str, optional): Antecedent moisture condition: 'I'|'dry',
            'II'|'normal' or 'III'|'wet'. Defaults to 'II'. With a basin
            curve number map the correction is applied cell by cell before
            averaging (basin parameters cn1 / cn / cn3).
        r (float, optional): Initial abstraction ratio Ia/S. Defaults to 0.2.
    """
    method = 'SCS'
    parameters = ('cn', 'amc', 'r')
    required = ('cn',)

    def __init__(self, cn: float = None, amc: str = 'II',
                 r: float = None) -> None:
        if amc not in _AMC_ALIASES:
            raise ValueError(f"amc='{amc}': unknown antecedent moisture "
                             f"condition. Options: {list(_AMC_ALIASES)}")
        super().__init__(cn=cn, amc=amc, r=r)

    def resolve(self, basin=None) -> dict:
        amc = _AMC_ALIASES[self.params['amc']]
        params = {k: v for k, v in self.params.items() if k != 'amc'}
        if 'cn' in params:
            params['cn'] = cn_correction(params['cn'], amc)
        else:
            cn = self._from_basin(_AMC_BASIN_PARAM[amc], basin)
            if cn is None:  # no curve number map: correct the mean value
                cn = self._from_basin('cn', basin)
                cn = None if cn is None else cn_correction(cn, amc)
            if cn is None:
                raise ValueError('SCS: missing curve number. Give cn or a '
                                 "basin with a 'cn' parameter.")
            params['cn'] = cn
        return params

"""
Philip infiltration loss method.
"""

import numpy as np
import xarray as xr
from dataclasses import dataclass
from numpy.typing import ArrayLike

from .base import LossMethod


@dataclass
class PhilipParams:
    """Parameters for Philip infiltration model."""
    # Sorptivity coefficient (mm/h^0.5)
    S: float | ArrayLike | xr.DataArray
    # Saturated hydraulic conductivity (mm/h)
    K: float | ArrayLike | xr.DataArray


@np.vectorize
def Philip_Abstractions(pr: float, duration: float, S: float, K: float
                        ) -> float:
    """
    Compute infiltration rate using Philip's equation.

    Args:
        pr (float|array): precipitation rate (mm/h)
        duration (float): Time duration of rainfall event (h)
        S (float): Sorptivity coefficient (mm / h ^ 0.5)
        K (float): Saturated soil hydraulic conductivity (mm/h)

    Returns:
        f (float): Infiltration rate (mm/h)
    """
    if duration == 0:
        f = K
    else:
        f = 0.5 * S * (duration ** (-1/2)) + K
    if pr <= f:
        f = pr
    return f


@np.vectorize
def Philip_EffectiveRainfall(pr: float, duration: float, S: float, K: float
                             ) -> float:
    """
    Effective precipitation/runoff computation using Philip's model for 
    infiltration/losses.

    Args:
        pr (float|array): precipitation rate (mm/h)
        duration (float): Time duration of rainfall event (h)
        S (float): Adsorption coefficient (mm/h)
        K (float): Saturated soil hydraulic conductivity (mm/h)

    Returns:
        pr_eff (float|array): Effective precipitation rate (mm/h)
    """
    F = Philip_Abstractions(pr, duration, S, K)
    pr_eff = pr - F
    return pr_eff


class Philip(LossMethod):
    """
    Philip infiltration loss method.
    Parameters left as None are taken from the basin parameters with the
    same name (e.g. the mean of a land cover raster).

    Args:
        S (float): Sorptivity (mm/hr^0.5).
        K (float): Saturated hydraulic conductivity (mm/hr).
    """
    method = 'Philip'
    parameters = ('S', 'K')
    required = ('S', 'K')

    def __init__(self, S: float = None, K: float = None) -> None:
        super().__init__(S=S, K=K)

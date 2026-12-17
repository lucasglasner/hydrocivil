"""
Horton infiltration loss method.
"""

import numpy as np
import xarray as xr
from dataclasses import dataclass
from numpy.typing import ArrayLike

from .base import LossMethod


@dataclass
class HortonParams:
    """Parameters for Horton infiltration model."""
    # Initial infiltration rate (mm/h)
    f0: float | ArrayLike | xr.DataArray
    # Final/saturated infiltration rate (mm/h)
    fc: float | ArrayLike | xr.DataArray
    # Decay coefficient (1/h)
    k: float | ArrayLike | xr.DataArray


def Horton_Abstractions(pr: float, duration: float, f0: float, fc: float,
                        k: float) -> float:
    """
    Compute infiltration rate using Horton's equation.
    Based on soil classification, the common parameters used in the SWMM
    model include:

    | **SCS Soil Group** | **f₀ (mm/h)** | **fc (mm/h)** | **k (1/h)** |
    |--------------------|---------------|---------------|-------------|
    | A                  | 250           | 25.4          | 2           |
    | B                  | 200           | 12.7          | 2           |
    | C                  | 125           | 6.3           | 2           |
    | D                  | 76            | 2.5           | 2           |

    Args:
        pr (float|array): precipitation rate (mm/h)
        duration (float): Time duration of rainfall event (h)
        f0 (float): Dry or initial soil hydraulic conductivity (mm/h)
        fc (float): Saturated soil hydraulic conductivity (mm/h)
        k (float): Horton's decay coefficient (1/h)

    Returns:
        f (float): Infiltration rate (mm/h)
    """
    f = fc + (f0 - fc) * np.exp(-k * duration)
    f = np.where(pr <= f, pr, f)
    return f


@np.vectorize
def Horton_EffectiveRainfall(pr: float, duration: float, f0: float, fc: float,
                             k: float) -> float:
    """
    Effective precipitation/runoff computation using Horton's model for 
    infiltration/losses.
    Based on soil classification, the common parameters used in the SWMM
    model include:

    | **SCS Soil Group** | **f₀ (mm/h)** | **fc (mm/h)** | **k (1/h)** |
    |--------------------|---------------|---------------|-------------|
    | A                  | 250           | 25.4          | 2           |
    | B                  | 200           | 12.7          | 2           |
    | C                  | 125           | 6.3           | 2           |
    | D                  | 76            | 2.5           | 2           |

    Args:
        pr (float|array): precipitation rate (mm/h)
        duration (float): Time duration of rainfall event (h)
        f0 (float): Dry or initial soil hydraulic conductivity (mm/h)
        fc (float): Saturated soil hydraulic conductivity (mm/h)
        k (float): Horton's method decay coefficient (1/h)

    Returns:
        pr_eff (float|array): Effective precipitation rate (mm/h)
    """
    F = Horton_Abstractions(pr, duration, f0, fc, k)
    pr_eff = pr - F
    return pr_eff


class Horton(LossMethod):
    """
    Horton infiltration loss method.
    Parameters left as None are taken from the basin parameters with the
    same name (e.g. the mean of a land cover raster).

    Args:
        f0 (float): Initial infiltration rate (mm/hr).
        fc (float): Final infiltration rate (mm/hr).
        k (float): Decay coefficient (1/hr).
    """
    method = 'Horton'
    parameters = ('f0', 'fc', 'k')
    required = ('f0', 'fc', 'k')

    def __init__(self, f0: float = None, fc: float = None,
                 k: float = None) -> None:
        super().__init__(f0=f0, fc=fc, k=k)

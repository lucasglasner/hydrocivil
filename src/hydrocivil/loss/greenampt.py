"""
Green-Ampt infiltration loss method and soil water retention functions.
"""

import numpy as np
import xarray as xr
from dataclasses import dataclass
from numpy.typing import ArrayLike
from scipy.optimize import root_scalar

from .base import LossMethod


def effective_saturation(theta: float, theta_r: float, theta_s: float) -> float:
    """
    Compute effective saturation Se.

    Args:
        theta (float|array): volumetric soil moisture (cm3/cm3)
        theta_r (float): residual volumetric soil moisture (cm3/cm3)
        theta_s (float): saturated volumetric soil moisture (cm3/cm3)

    Returns:
        Se (float|array): effective saturation (-)
    """
    Se = (theta - theta_r) / (theta_s - theta_r)
    Se = np.clip(Se, 0, 1)
    return Se


def water_retention(psi: float, theta_r: float, theta_s: float, alpha: float,
                    n: float) -> float:
    """
    Compute soil moisture using van Genuchten's water retention equation.

    Args:
        psi (float|array): soil matric potential (cm)
        theta_r (float): residual volumetric soil moisture (cm3/cm3)
        theta_s (float): saturated volumetric soil moisture (cm3/cm3)
        alpha (float): inverse of the air entry suction (1/cm)
        n (float): pore-size distribution index (-)

    Returns:
        theta (float|array): volumetric soil moisture (cm3/cm3)
    """
    m = 1 - 1/n
    Se = (1 + (alpha * np.abs(psi))**n)**(-m)
    theta = theta_r + Se * (theta_s - theta_r)
    return theta


def mualem_conductivity(Se: float, Ks: float, n: float,
                        tortuosity: float = 0.5) -> float:
    """
    Compute unsaturated hydraulic conductivity using Mualem's model.

    Args:
        Se (float|array): effective saturation (-)
        Ks (float): saturated hydraulic conductivity (cm/h)
        n (float): pore-size distribution index (-)

    Returns:
        K (float|array): unsaturated hydraulic conductivity (cm/h)
    """
    m = 1 - 1/n
    K = Ks * Se**tortuosity * (1 - (1 - Se**(1/m))**m)**2
    return K


@dataclass
class GreenAmptParams:
    """Parameters for Green-Ampt infiltration model."""
    # Saturated hydraulic conductivity (mm/h)
    K: float | ArrayLike | xr.DataArray
    # Soil porosity (-)
    p: float | ArrayLike | xr.DataArray
    # Soil fractional moisture (-)
    theta_s: float | ArrayLike | xr.DataArray
    # Soil suction (mm)
    psi: float | ArrayLike | xr.DataArray
    # Water depth above soil column (mm)
    h0: float | ArrayLike | xr.DataArray = 10.0


@np.vectorize
def GreenAmpt_Abstractions(pr: float, duration: float, K: float, p: float,
                           theta: float, psi: float, h0: float = 10
                           ) -> float:
    """
    Compute infiltration rate using Green & Ampt's equation. The equation 
    to solve is the following implicit equation:

    F (t) = K*t + (p-theta)*(h0+psi)*ln (1+F/(p-theta)/(h0 + psi))

    which is solved using the Newton-Raphson method.

    Args:
        pr (float|array): precipitation rate (mm/h)
        duration (float): Time duration of rainfall event (h)
        K (float): Saturated soil hydraulic conductivity (mm/h)
        p (float): Soil porosity (-)
        theta (float): Soil fractional moisture (-)
        psi (float): Soil suction (mm). Highly dependant of soil moisture.
        h0 (float): water depth above the soil column (mm). Default to 10 mm. 


    Returns:
        f (float): Infiltration rate (mm/h)
    """
    if theta > p:
        text = f'theta: {theta} > porosity: {p}. '
        text += 'Soil cant have more moisture than the aviable void space!'
        raise ValueError(text)

    c1 = (p - theta)
    c2 = (h0 + psi)

    def _rootfunc(F):
        """
        Root finding function defined to solve with newton-raphson method.
        Right side minus left side of the Green & Ampt iterative function. 
        """
        return K * duration + c1 * c2 * np.log(1 + F/c1/c2) - F

    def _rootfunc_diff(F):
        """
        Derivative of the root finding function.
        """
        return c1*c2/(c1*c2 + F) - 1

    # Solve with Green & Ampt equation using Newton-Raphson method.
    if duration == 0 or (p-theta) == 0:
        f = K
    else:
        F = root_scalar(_rootfunc, x0=K*duration, fprime=_rootfunc_diff,
                        method='newton')
        f = K * (1 + c1 * c2 / F.root)
    if pr <= f:
        f = pr
    return f


@np.vectorize
def GreenAmpt_EffectiveRainfall(pr: float, duration: float, K: float, p: float,
                                theta: float, psi: float, h0: float = 10
                                ) -> float:
    """
    Effective precipitation/runoff computation using GreenAmpt's model for 
    infiltration/losses.

    Args:
        pr (float|array): precipitation rate (mm/h)
        duration (float): Time duration of rainfall event (h)
        K (float): Saturated soil hydraulic conductivity (mm/h)
        p (float): Soil porosity (-)
        theta (float): Soil fractional moisture (-)
        psi (float): Soil suction (mm). Highly dependant of soil moisture.
        h0 (float): water depth above the soil column (mm). Default to 10 mm. 

    Returns:
        pr_eff (float|array): Effective precipitation rate (mm/h)
    """
    F = GreenAmpt_Abstractions(pr, duration, K, p, theta, psi, h0)
    pr_eff = pr - F
    return pr_eff


class GreenAmpt(LossMethod):
    """
    Green-Ampt infiltration loss method.
    Parameters left as None are taken from the basin parameters with the
    same name (e.g. the mean of a land cover raster).

    Args:
        K (float): Saturated hydraulic conductivity (mm/hr).
        p (float): Soil porosity (-).
        theta_s (float): Initial soil moisture (-).
        psi (float): Wetting front suction (mm).
    """
    method = 'GreenAmpt'
    parameters = ('K', 'p', 'theta_s', 'psi')
    required = ('K', 'p', 'theta_s', 'psi')

    def __init__(self, K: float = None, p: float = None,
                 theta_s: float = None, psi: float = None) -> None:
        super().__init__(K=K, p=p, theta_s=theta_s, psi=psi)

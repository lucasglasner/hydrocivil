"""
Infiltration model: applies a loss method to a precipitation time series.
"""

import numpy as np
import xarray as xr
from dataclasses import fields as dc_fields
from typing import Any

from .greenampt import GreenAmptParams
from .horton import HortonParams
from .philip import PhilipParams
from .scs import SCSParams


class InfiltrationModel:
    """
    Surface abstraction model. Computes infiltration losses and effective
    precipitation for a given rainfall rate time series using one of the
    supported infiltration methods.

    Supported methods: SCS, Horton, Philip, GreenAmpt.

    Attributes:
        method (str): Name of the infiltration method in use.
        params (dict): Active model parameters.
        infr (xr.DataArray | None): Computed infiltration rate [mm/hr].
            Set after calling infiltrate().
        pr_eff (xr.DataArray | None): Computed effective precipitation rate
            [mm/hr]. Set after calling infiltrate().
    """

    _REQUIRED_PARAMS: dict[str, set[str]] = {
        'SCS':       {'cn'},
        'Horton':    {'f0', 'fc', 'k'},
        'Philip':    {'S', 'K'},
        'GreenAmpt': {'K', 'p', 'theta_s', 'psi'},
    }

    _PARAMS_CLASS: dict[str, type] = {
        'SCS':       SCSParams,
        'Horton':    HortonParams,
        'Philip':    PhilipParams,
        'GreenAmpt': GreenAmptParams,
    }

    def __init__(self, method: str, **params: Any) -> None:
        """
        Initialize the InfiltrationModel with a chosen method and its
        corresponding parameters.

        Args:
            method (str): Infiltration method to use.
                Options: 'SCS', 'Horton', 'Philip', 'GreenAmpt'.
            **params: Method-specific parameters. Required parameters per
                method:

                - SCS: cn
                - Horton: f0, fc, k
                - Philip: S, K
                - GreenAmpt: K, p, theta_s, psi

        Raises:
            ValueError: If method is unknown or required parameters are
                missing.
        """
        required = self._REQUIRED_PARAMS.get(method)
        if required is None:
            valid = list(self._REQUIRED_PARAMS)
            raise ValueError(
                f"Unknown method '{method}'. Valid options: {valid}"
            )
        missing = required - params.keys()
        if missing:
            raise ValueError(
                f"Method '{method}' is missing required parameter(s): {missing}"
            )
        self.method = method
        self.params = params
        self.infr = None
        self.pr_eff = None

    def _infiltrate_SCS(self, pr: xr.DataArray, params: SCSParams,
                        **ufunc_kwargs: Any) -> xr.DataArray:
        """
        Compute infiltration using the SCS Curve Number method.

        Converts the precipitation rate series to cumulative depth, applies
        the SCS formula on the cumulative series using native xarray/numpy
        broadcasting, then differentiates back to an instantaneous
        infiltration rate.

        The SCS formula is pure arithmetic so apply_ufunc(vectorize=True) is
        avoided entirely. That approach would dispatch a Python call per
        spatial pixel (e.g. 10 000 calls for a 100×100 grid), each of which
        would in turn iterate element-wise through the time axis via
        @np.vectorize, resulting in millions of Python-level scalar ops.
        Direct broadcasting reduces this to a handful of C-level array ops.

        Args:
            pr (xr.DataArray): Precipitation rate [mm/hr] with a 'time'
                dimension.
            params (SCSParams): SCS model parameters (cn, r).
            **ufunc_kwargs: Accepted for API compatibility; not used.

        Returns:
            xr.DataArray: Infiltration rate [mm/hr] with the same shape
                as pr.
        """
        timestep = float(pr.time.values[1] - pr.time.values[0])
        pr_cum = pr.cumsum('time') * timestep

        # SCS formula - broadcasting handles (time, x, y) vs (x, y) natively
        S = 25.4 * (1000.0 / params.cn - 10.0)   # max retention [mm]
        Ia = params.r * S                          # initial abstraction [mm]
        excess = pr_cum - Ia
        pr_eff_cum = xr.where(excess <= 0, 0.0, excess**2 / (excess + S))
        # Put time first regardless of whether pr was 1-D or N-D and cn added
        # extra spatial dimensions via broadcasting.
        dims_order = ['time'] + [d for d in (pr_cum - pr_eff_cum).dims
                                 if d != 'time']
        infr_cum = (pr_cum - pr_eff_cum).transpose(*dims_order)

        infr = infr_cum.diff('time', label='upper')
        infr = infr.reindex({'time': pr.time.values}) / timestep
        return infr

    def _infiltrate_Horton(self, pr: xr.DataArray, params: HortonParams,
                           **ufunc_kwargs: Any) -> xr.DataArray:
        """
        Compute infiltration using Horton's exponential decay equation.

        Args:
            pr (xr.DataArray): Precipitation rate [mm/hr] with a 'time'
                dimension.
            params (HortonParams): Horton model parameters (f0, fc, k).
            **ufunc_kwargs: Accepted for API compatibility; not used.

        Returns:
            xr.DataArray: Infiltration rate [mm/hr] with the same shape
                as pr.
        """
        t = xr.DataArray(pr.time.values, dims=['time'])
        # Horton formula is pure arithmetic - broadcast over all dims natively
        f = params.fc + (params.f0 - params.fc) * np.exp(-params.k * t)
        infr = xr.where(pr <= f, pr, f)
        dims_order = ['time'] + [d for d in infr.dims if d != 'time']
        return infr.transpose(*dims_order)

    def _infiltrate_Philip(self, pr: xr.DataArray, params: PhilipParams,
                           **ufunc_kwargs: Any) -> xr.DataArray:
        """
        Compute infiltration using Philip's two-term equation.

        Args:
            pr (xr.DataArray): Precipitation rate [mm/hr] with a 'time'
                dimension.
            params (PhilipParams): Philip model parameters (S, K).
            **ufunc_kwargs: Accepted for API compatibility; not used.

        Returns:
            xr.DataArray: Infiltration rate [mm/hr] with the same shape
                as pr.
        """
        t = xr.DataArray(pr.time.values, dims=['time'])
        # Sentinel avoids t^(-0.5) = inf at t=0; masked by xr.where below
        t_safe = xr.where(t > 0, t, 1.0)
        f_raw = 0.5 * params.S * t_safe**(-0.5) + params.K
        f = xr.where(t <= 0, params.K, f_raw)
        infr = xr.where(pr <= f, pr, f)
        dims_order = ['time'] + [d for d in infr.dims if d != 'time']
        return infr.transpose(*dims_order)

    def _infiltrate_GreenAmpt(self, pr: xr.DataArray, params: GreenAmptParams,
                              **ufunc_kwargs: Any) -> xr.DataArray:
        """
        Compute infiltration using the Green-Ampt piston-flow equation.
        Solves the implicit Green-Ampt equation iteratively via
        Newton-Raphson at each time step.

        Args:
            pr (xr.DataArray): Precipitation rate [mm/hr] with a 'time'
                dimension.
            params (GreenAmptParams): Green-Ampt model parameters
                (K, p, theta_s, psi, h0).
            **ufunc_kwargs: Accepted for API compatibility; not used.

        Returns:
            xr.DataArray: Infiltration rate [mm/hr] with the same shape
                as pr.
        """
        t = xr.DataArray(pr.time.values, dims=['time'])
        c1  = params.p - params.theta_s      # available pore space
        c2  = params.h0 + params.psi         # effective suction head
        c12 = c1 * c2

        # Sentinels prevent divide-by-zero inside NR; final formula is still
        # correct because it multiplies by the original c12 (not c12_safe).
        # When K=0 the formula gives f=0 regardless of F, so F=1 is safe.
        t_safe   = xr.where(t   >  0,    t,    1.0)
        c12_safe = xr.where(c12 != 0,  c12,    1.0)
        F        = xr.where(params.K > 0, params.K * t_safe, 1.0)

        # Vectorised Newton-Raphson for F(t) = K*t + c12*ln(1 + F/c12)
        # Converges quadratically; 20 iterations is far more than sufficient
        for _ in range(20):
            fval  = params.K * t_safe + c12_safe * np.log(1.0 + F / c12_safe) - F
            dfval = c12_safe / (c12_safe + F) - 1.0
            F     = F - fval / dfval

        # Infiltration rate from cumulative F; c12=0 → f=K; K=0 → f=0
        f_raw = params.K * (1.0 + c12 / F)
        f = xr.where(t <= 0, params.K, f_raw)
        infr = xr.where(pr <= f, pr, f)
        dims_order = ['time'] + [d for d in infr.dims if d != 'time']
        return infr.transpose(*dims_order)

    def infiltrate(self, pr: xr.DataArray, **kwargs: Any):
        """
        Compute infiltration losses and effective precipitation for a
        given rainfall rate time series.

        Dispatches to the appropriate private method based on self.method,
        then stores the results in self.infr and self.pr_eff.

        Args:
            pr (xr.DataArray): Precipitation rate [mm/hr]. Must contain a
                'time' dimension whose coordinate values represent elapsed
                time in hours.
            **kwargs: Override or supplement model parameters for this call.
                Keys matching the active method's parameter fields (e.g. 'cn'
                for SCS) override the stored params. Any remaining keys are
                forwarded to xr.apply_ufunc (e.g. dask='parallelized').

        Raises:
            ValueError: If pr does not contain a 'time' dimension.

        Returns:
            self: Updated instance with infr and pr_eff set.
        """
        if 'time' not in pr.dims:
            raise ValueError("Precipitation array must have 'time' dimension")

        all_params = {**self.params, **kwargs}

        ParamsClass = self._PARAMS_CLASS[self.method]
        field_names = {f.name for f in dc_fields(ParamsClass)}
        model_params = ParamsClass(**{k: v for k, v in all_params.items()
                                      if k in field_names})
        ufunc_kwargs = {k: v for k, v in all_params.items()
                        if k not in field_names}

        _dispatch = {
            'SCS':       self._infiltrate_SCS,
            'Horton':    self._infiltrate_Horton,
            'Philip':    self._infiltrate_Philip,
            'GreenAmpt': self._infiltrate_GreenAmpt,
        }
        infr = _dispatch[self.method](pr, model_params, **ufunc_kwargs)

        # Undefined precipitation pulses (e.g. the t=0 value of a storm,
        # which is NaN by convention) stay undefined in the outputs
        infr = infr.where(pr.notnull())
        pr_eff = pr - infr
        pr_eff = pr_eff.where(~(pr_eff < 0), 0)

        infr.attrs = {'standard_name': 'infiltration rate', 'units': 'mm/hr'}
        pr_eff.attrs = {'standard_name': 'effective precipitation rate',
                        'units': 'mm/hr'}

        pr_eff.name = 'pr_eff'
        infr.name = 'infr'

        self.params = all_params
        self.infr = infr
        self.pr_eff = pr_eff

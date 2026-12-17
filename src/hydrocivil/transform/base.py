"""
Base class of transform methods (effective rainfall -> direct runoff)
attached to a RiverBasin.
"""

from typing import Any

import numpy as np
import xarray as xr


class TransformMethod:
    """
    A transform method turns an effective precipitation time series into a
    direct runoff hydrograph (m3/s) by convolution with a unit hydrograph
    built from the basin parameters.

    Subclasses define:
        method (str): LumpedUnitHydrograph method name.
        parameters (tuple): Names accepted by the constructor.
    """
    method: str = None
    parameters: tuple = ()

    def __init__(self, **params: Any) -> None:
        unknown = set(params) - set(self.parameters)
        if unknown:
            raise TypeError(f'{type(self).__name__} got unknown parameters '
                            f'{sorted(unknown)}. Valid: {self.parameters}')
        self.params = {k: v for k, v in params.items() if v is not None}

    def __repr__(self) -> str:
        args = ', '.join(f'{k}={v!r}' for k, v in self.params.items())
        return f'{type(self).__name__}({args})'

    def _uh_kwargs(self) -> dict:
        """Keyword arguments for LumpedUnitHydrograph.compute."""
        return dict(self.params)

    def unit_hydrograph(self, basin: Any, timestep: float):
        """
        Unit hydrograph (1 mm of effective rain during timestep hours) of the
        basin.

        Args:
            basin (RiverBasin): Basin with computed parameters.
            timestep (float): Duration of the effective rain pulse (hours).

        Returns:
            LumpedUnitHydrograph: computed unit hydrograph.
        """
        from .unithydrograph import LumpedUnitHydrograph
        uh = LumpedUnitHydrograph(self.method, basin.parameters())
        return uh.compute(timestep=timestep, **self._uh_kwargs())

    def compute(self, pr_eff: xr.DataArray, basin: Any) -> xr.DataArray:
        """
        Direct runoff hydrograph of an effective precipitation series.

        Args:
            pr_eff (xr.DataArray): Effective precipitation (rate in mm/hr or
                depth in mm, read from its 'units' attribute) with a regular
                'time' dimension in hours. Extra dimensions are kept.
            basin (RiverBasin): Basin with computed parameters.

        Returns:
            xr.DataArray: Direct runoff (m3/s).
        """
        dt = np.diff(pr_eff['time'].values)
        if len(dt) == 0 or not np.allclose(dt, dt[0]):
            raise ValueError('pr_eff must have a regular time axis')
        uh = self.unit_hydrograph(basin, timestep=float(dt[0]))
        q = uh.convolve(pr_eff).rename('q_direct')
        q.attrs = {'standard_name': 'direct runoff', 'units': 'm3/s'}
        return q

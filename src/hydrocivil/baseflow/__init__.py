"""
Baseflow methods attached to a basin (``basin.baseflow = ...``).

A baseflow method returns the baseflow (m3/s) on the time axis of the direct
runoff hydrograph; the total streamflow is direct runoff + baseflow.
"""

from typing import Any

import numpy as np
import xarray as xr


class BaseflowMethod:
    """Base class of baseflow methods."""

    def __repr__(self) -> str:
        args = ', '.join(f'{k}={v!r}' for k, v in vars(self).items())
        return f'{type(self).__name__}({args})'

    def compute(self, time: xr.DataArray, basin: Any = None
                ) -> xr.DataArray:
        """
        Args:
            time (xr.DataArray): Time coordinate (hours).
            basin (RiverBasin, optional): Basin (unused by simple methods).

        Returns:
            xr.DataArray: Baseflow (m3/s) along 'time'.
        """
        raise NotImplementedError

    @staticmethod
    def _output(values, time) -> xr.DataArray:
        q = xr.DataArray(values, coords={'time': time.values}, dims='time',
                         name='q_base')
        q.attrs = {'standard_name': 'baseflow', 'units': 'm3/s'}
        return q


class Constant(BaseflowMethod):
    """
    Constant baseflow.

    Args:
        q (float): Baseflow (m3/s). Defaults to 0.
    """

    def __init__(self, q: float = 0.0) -> None:
        if q < 0:
            raise ValueError('Baseflow must be non negative')
        self.q = q

    def compute(self, time, basin=None):
        return self._output(np.full(time.size, float(self.q)), time)


class Recession(BaseflowMethod):
    """
    Exponential recession of an initial baseflow, as in the HEC-HMS
    recession method (without the threshold flow / ratio to peak):

        q_base(t) = q0 * k ** (t / 24),   t in hours

    Args:
        q0 (float): Initial baseflow (m3/s).
        k (float): Recession constant: ratio of the baseflow to the one 24
            hours earlier (0 < k <= 1).
    """

    def __init__(self, q0: float, k: float) -> None:
        if q0 < 0:
            raise ValueError('q0 must be non negative')
        if not 0 < k <= 1:
            raise ValueError('k must be in (0, 1]')
        self.q0, self.k = q0, k

    def compute(self, time, basin=None):
        t = time.values - time.values[0]
        return self._output(self.q0 * self.k ** (t / 24), time)


__all__ = ['BaseflowMethod', 'Constant', 'Recession']

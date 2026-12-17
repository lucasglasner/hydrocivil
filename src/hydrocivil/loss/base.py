"""
Base class of loss (infiltration) methods attached to a RiverBasin.
"""

from typing import Any, Tuple

import xarray as xr


class LossMethod:
    """
    A loss method turns a precipitation rate time series (mm/hr) into an
    effective precipitation rate and a loss rate (mm/hr).

    Parameters given to the constructor are fixed. Parameters left as None
    are taken from the basin parameters (RiverBasin.get_parameter) when the
    method is applied to a basin.

    Subclasses define:
        method (str): InfiltrationModel method name.
        parameters (tuple): Names of the method parameters.
        required (tuple): Parameters that must be resolved.
    """
    method: str = None
    parameters: Tuple[str, ...] = ()
    required: Tuple[str, ...] = ()

    def __init__(self, **params: Any) -> None:
        unknown = set(params) - set(self.parameters)
        if unknown:
            raise TypeError(f'{type(self).__name__} got unknown parameters '
                            f'{sorted(unknown)}. Valid: {self.parameters}')
        self.params = {k: v for k, v in params.items() if v is not None}

    def __repr__(self) -> str:
        args = ', '.join(f'{k}={v!r}' for k, v in self.params.items())
        return f'{type(self).__name__}({args})'

    def _from_basin(self, name: str, basin: Any) -> Any:
        """Value of a parameter taken from the basin (None if missing)."""
        if basin is None:
            return None
        try:
            return basin.get_parameter(name)
        except KeyError:
            return None

    def resolve(self, basin: Any = None) -> dict:
        """
        Parameters used to run the method: the fixed ones plus the missing
        ones taken from the basin.

        Raises:
            ValueError: If a required parameter can not be resolved.
        """
        params = dict(self.params)
        for name in self.parameters:
            if name not in params:
                value = self._from_basin(name, basin)
                if value is not None:
                    params[name] = value
        missing = [p for p in self.required if p not in params]
        if missing:
            raise ValueError(f'{type(self).__name__}: missing parameters '
                             f'{missing}. Give them to the method or compute '
                             'them in the basin parameters.')
        return params

    def compute(self, pr: xr.DataArray, basin: Any = None
                ) -> Tuple[xr.DataArray, xr.DataArray]:
        """
        Apply the loss method.

        Args:
            pr (xr.DataArray): Precipitation rate (mm/hr) with a 'time'
                dimension (hours). Extra dimensions are kept.
            basin (RiverBasin, optional): Basin providing missing parameters.

        Returns:
            (tuple): effective precipitation rate and loss rate (mm/hr).
        """
        from .model import InfiltrationModel
        model = InfiltrationModel(self.method, **self.resolve(basin))
        model.infiltrate(pr)
        loss = model.infr.rename('loss')
        loss.attrs = {'standard_name': 'loss rate', 'units': 'mm/hr'}
        return model.pr_eff, loss

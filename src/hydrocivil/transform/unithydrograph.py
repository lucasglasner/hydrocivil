"""
Lumped unit hydrograph: computation, duration change and convolution.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import warnings
import xarray as xr
from shapely.geometry import Point
from typing import Any, Tuple, Type

from ..geomorphology import concentration_time
from ..global_vars import CHILE_UH_GRAYPARAMS, CHILE_UH_LINSLEYPARAMS
from .clark import SUH_Clark
from .gray import SUH_Gray
from .linsley import SUH_Linsley
from .scs import SUH_SCS
from ..utils import obj2xarray
from .. import global_vars as _gv


class LumpedUnitHydrograph():
    """
    Class for building unit hydrographs of river basins based on
    geomorphometric and land use properties. Supports Clark, SCS, Linsley,
    and Gray methods. For Gray and Linsley, optional pre-calibrated Chilean
    parameters are available, following the national flood manual.
    """

    def __init__(self, method: str, geoparams: dict | pd.Series
                 ) -> Type['LumpedUnitHydrograph']:
        """
        Synthetic unit hydrograph (SUH) constructor.

        Args:
            method (str): Type of synthetic unit hydrograph to use.
                Options: 'SCS', Linsley, ...
            geoparams (dict): Input geomorphologic and land use parameters.
        """
        self.method = method
        self.geoparams = geoparams
        self.kwargs = {}
        self.timestep = None
        self.unithydro = None
        self.scurve = None
        self.params = None

    def _Clark(self, timestep: float, tc_formula: str = 'SCS',
               tc: float = None, **kwargs: Any
               ) -> Tuple[pd.Series, pd.Series]:
        """
        Compute the unit hydrograph following Clark's model.

        Args:
            timestep (float): timestep in hours. Note that this is the same
                as the unit hydrograph excess rain duration.
            tc_formula (str, optional): Empirical formula used for computing
                the time of concentration. Options: 'California', 'Giandotti',
                'Kirpich', 'SCS', 'Spain'. Defaults to 'SCS'.
            tc (float, optional): Time of concentration in hours.
                If given, it will be used instead of computing it from the
                tc_formula. Defaults to None.
            **kwargs: Additional parameters for the Clark model (e.g. R or X).

        Returns:
            (tuple): tuple with the unit hydrograph time series and the
                respective table of parameters
        """
        area = self.geoparams['area']
        if tc is not None:
            uh, uh_params = SUH_Clark(tstep=timestep, area=area, tc=tc,
                                      **kwargs)
        elif 'tc' in self.geoparams.keys():
            tc = self.geoparams['tc']
            uh, uh_params = SUH_Clark(tstep=timestep, area=area, tc=tc,
                                      **kwargs)
        else:
            tc = concentration_time(method=tc_formula, **self.geoparams)/60
            uh, uh_params = SUH_Clark(tstep=timestep, area=area, tc=tc,
                                      **kwargs)
        return uh, uh_params

    def _SCS(self, timestep: float, tc_formula: str = 'SCS', tc: float = None,
             **kwargs: Any) -> Tuple[pd.Series, pd.Series]:
        """
        Compute the unit hydrograph following the SCS model.

        Args:
            timestep (float): timestep in hours. Note that this is the same
                as the unit hydrograph excess rain duration.
            tc_formula (str, optional): Empirical formula used for computing
                the time of concentration. Options: 'California', 'Giandotti',
                'Kirpich', 'SCS', 'Spain'. Defaults to 'SCS'.
            tc (float, optional): Time of concentration in hours.
                If given, it will be used instead of computing it from the
                tc_formula. Defaults to None.
            **kwargs: Additional parameters for the SCS model. If tc given in
                      kwargs, it will be used instead of computing it from the
                      tc_formula.

        Returns:
            (tuple): tuple with the unit hydrograph time series and the
                respective table of parameters
        """
        area = self.geoparams['area']
        if tc is not None:
            uh, uh_params = SUH_SCS(tstep=timestep, area=area, tc=tc,
                                    **kwargs)
        elif 'tc' in self.geoparams.keys():
            tc = self.geoparams['tc']
            uh, uh_params = SUH_SCS(tstep=timestep, area=area, tc=tc,
                                    **kwargs)
        else:
            tc = concentration_time(method=tc_formula, **self.geoparams)/60
            uh, uh_params = SUH_SCS(tstep=timestep, area=area, tc=tc,
                                    **kwargs)
        return uh, uh_params

    def _Linsley(self, DGAChileParams: bool = False, DGAChileZone: bool = None,
                 **kwargs: Any) -> Tuple[pd.Series, pd.Series]:
        """
        Compute the unit hydrograph following the Linsley model.
        Args:
            DGAChileParams (bool, optional): Wheter to use pre-calibrated
                parameters for Chilean basins. Defaults to False.
            DGAChileZone (str, optional): Zone of the pre-calibrated parameters 
                for Chilean basins following Arteaga & Benitez and DGA methods.
                Options: 'I', 'II', 'III', 'IV'. If DGAChileZone == None the 
                function will ask you to give the Linsley model parameters.
                Defaults to None.

        Returns:
            (tuple): tuple with the unit hydrograph time series and the
                respective table of parameters
        """
        tparams = ['area', 'mriverlen', 'out2centroidlen', 'meanslope']
        if DGAChileParams:
            if DGAChileZone is None:
                epsg_code = f"EPSG:{self.geoparams['EPSG']}"
                x = self.geoparams['centroid_x']
                y = self.geoparams['centroid_y']
                centroid = gpd.GeoSeries(Point(x, y), crs=epsg_code)
                centroid = centroid.repeat(len(_gv.CHILE_UH_LINSLEYPOLYGONS))
                centroid = centroid.reset_index(drop=True).to_crs('EPSG:4326')
                mask = centroid.within(_gv.CHILE_UH_LINSLEYPOLYGONS.geometry)
                if mask.sum() == 0:
                    text = 'Basin is outside the geographical limits'
                    text += ' allowed by the Chilean Linsley method.'
                    raise RuntimeError(text)
                else:
                    DGAChileZone = _gv.CHILE_UH_LINSLEYPOLYGONS[mask]
                    DGAChileZone = DGAChileZone.zone.item()

            coefs = CHILE_UH_LINSLEYPARAMS[DGAChileZone]
            uh, uh_params = SUH_Linsley(**self.geoparams[tparams], **coefs,
                                        **kwargs)
        else:
            uh, uh_params = SUH_Linsley(**self.geoparams[tparams], **kwargs)
        return uh, uh_params

    def _Gray(self, DGAChileParams: bool = False, **kwargs: Any
              ) -> Tuple[pd.Series, pd.Series]:
        """
        Compute the unit hydrograph following the Gray model.
        Args:
            DGAChileParams (bool, optional): Wheter to use pre-calibrated
                parameters for Chilean basins. Defaults to False.

        Returns:
            (tuple): tuple with the unit hydrograph time series and the
                respective table of parameters
        """
        tparams = ['area', 'mriverlen', 'meanslope']
        if DGAChileParams:
            epsg_code = f'EPSG:{self.geoparams['EPSG']}'
            x = self.geoparams['centroid_x']
            y = self.geoparams['centroid_y']
            centroid = gpd.GeoSeries(Point(x, y), crs=epsg_code)
            centroid = centroid.repeat(len(_gv.CHILE_UH_GRAYPOLYGONS))
            centroid = centroid.reset_index(drop=True).to_crs('EPSG:4326')
            mask = centroid.within(_gv.CHILE_UH_GRAYPOLYGONS.geometry)
            if mask.sum() == 0:
                text = 'Basin is outside the geographical limits'
                text += ' allowed by the Chilean Gray method.'
                raise RuntimeError(text)

            a, b = CHILE_UH_GRAYPARAMS['a'], CHILE_UH_GRAYPARAMS['b']
            uh, uh_params = SUH_Gray(**self.geoparams[tparams], a=a, b=b,
                                     **kwargs)
        else:
            uh, uh_params = SUH_Gray(**self.geoparams[tparams], **kwargs)
        return uh, uh_params

    def get_SHydrograph(self) -> pd.Series:
        """
        This function computes the S-Curve or S-Hydrograph which is independent
        of the storm duration and can be used for computing the UH of a
        different excess-rain duration.

        Returns:
            (pandas.Series): S-Unit Hydrograph. 
        """
        uh = self.unithydro
        sums = [uh.shift(i) for i in range(len(uh)+1)]
        S_uh = pd.concat(sums, axis=1).sum(axis=1)
        return S_uh

    def update_duration(self, duration: float, interp_kwargs: dict = None
                        ) -> Type['LumpedUnitHydrograph']:
        """
        This function uses the S-Curve to update the unit hydrograph
        duration and the respective parameters.

        The S-Curve is interpolated with a monotone cubic (PCHIP) scheme, so
        the new unit hydrograph has no spurious oscillations or negative
        ordinates. The result is rescaled to hold exactly 1 mm of runoff.

        Args:
            duration (float): New storm duration (equal to time resolution)
            interp_kwargs (dict, optional): args passed to
                scipy.interpolate.PchipInterpolator. Defaults to None.

        Returns:
            self: Updated instance of the class with the new duration.
        """
        from scipy.interpolate import PchipInterpolator
        if duration <= 0:
            raise ValueError('duration must be positive')
        time, scurve = self.unithydro.index.values, self.scurve.values
        n_new = int(np.ceil(time[-1] / duration - 1e-9))
        new_time = np.arange(n_new + 2) * duration
        interp_func = PchipInterpolator(time, scurve, extrapolate=False,
                                        **(interp_kwargs or {}))
        # Beyond the last known ordinate the S-Curve stays at its plateau
        scurve_new = np.nan_to_num(interp_func(new_time), nan=scurve[-1])
        scurve_new[new_time <= time[0]] = scurve[0]
        uh_new = np.diff(scurve_new, prepend=scurve_new[0])
        uh_new = pd.Series(np.clip(uh_new, 0, None), index=new_time)

        # Drop the trailing zeros but keep a single zero at the end
        last = np.flatnonzero(uh_new.values > 0)
        if last.size == 0:
            raise RuntimeError('Unit hydrograph is empty after resampling.')
        uh_new = uh_new.iloc[:min(last[-1] + 2, len(uh_new))]
        uh_new.iloc[0] = 0
        uh_new.iloc[-1] = 0

        # Ensure that the unit hydrograph accumulates a volume of 1mm
        volume = np.trapezoid(uh_new, uh_new.index*3600)
        volume = volume/self.geoparams['area']/1e3  # mm
        uh_new = uh_new/volume

        params_new = pd.Series([uh_new.max(), uh_new.idxmax(), duration],
                               index=['qpeak', 'tpeak', 'tstep'])

        # Update
        self.timestep = duration
        self.unithydro = uh_new
        self.params = params_new
        self.scurve = self.get_SHydrograph()
        return self

    _RATE_UNITS = ('mm/hr', 'mm/h', 'mm h-1', 'mm hr-1')
    _DEPTH_UNITS = ('mm',)

    def convolve(self, rainfall, units: str = None, **kwargs: Any
                 ) -> xr.DataArray:
        """
        Convolve effective rainfall with the unit hydrograph to obtain the
        flood hydrograph. All input types are internally converted to xarray
        via obj2xarray so the output is always an xr.DataArray with a numeric
        'time' coordinate (hours).

        Time convention: the rainfall value at time t is the rain that fell
        during (t - timestep, t]. For storms built with RainStorm the value
        at t=0 is NaN (undefined) and is treated as zero. Plain arrays and
        lists are taken as consecutive pulses starting at t=0, so they get
        times timestep, 2*timestep, ...

        Args:
            rainfall (pd.Series | pd.DataFrame | np.ndarray | list |
                xr.DataArray): Effective rainfall. For pandas and xarray inputs
                the index / 'time' coordinate values must be numeric hours
                matching self.timestep.
            units (str, optional): Units of the rainfall: a depth per pulse
                ('mm') or a rate ('mm/hr'). If None, they are read from the
                'units' attribute of xarray inputs; otherwise rainfall is
                assumed to be a depth in mm (with a warning for xarray inputs
                without units).
            kwargs: Additional keyword arguments passed to xarray.apply_ufunc.

        Raises:
            RuntimeError: If the detected time step does not match
                self.timestep.

        Returns:
            xr.DataArray: Flood hydrograph [m3/s] with a numeric 'time'
                coordinate.
        """
        import scipy.signal as sg
        # Convert rainfall to xarray DataArray
        if isinstance(rainfall, xr.DataArray):
            da = rainfall
        else:
            da = obj2xarray(rainfall)
            if da.ndim == 0:
                da = da.expand_dims('time')
            # Rename axis-0 dimension to 'time'
            first_dim = da.dims[0]
            if first_dim != 'time':
                da = da.rename({first_dim: 'time'})
            # For non-indexed inputs assign numeric hour coordinates
            if not isinstance(rainfall, (pd.Series, pd.DataFrame)):
                n = da.sizes['time']
                da = da.assign_coords(time=(np.arange(n) + 1) * self.timestep)

        # Units: rates are converted to depths per pulse
        if units is None:
            units = da.attrs.get('units')
            if units is None:
                units = 'mm'
                if isinstance(rainfall, xr.DataArray):
                    warnings.warn("Rainfall has no 'units' attribute; "
                                  "assuming depth per pulse in mm.")
        if units in self._RATE_UNITS:
            depth = da * self.timestep
        elif units in self._DEPTH_UNITS:
            depth = da
        else:
            raise ValueError(f"Unknown rainfall units '{units}'. Use one of "
                             f"{self._DEPTH_UNITS + self._RATE_UNITS}.")

        time_vals = depth['time'].values
        if len(time_vals) > 1:
            dt = float(time_vals[1] - time_vals[0])
            if not np.isclose(dt, self.timestep, rtol=1e-6):
                text = ('Rain series and unit hydrograph time resolution '
                        f'must match ({dt} != {self.timestep}).')
                raise RuntimeError(text)

        # Full convolution: c[n] = sum_i r_i * uh[n - i]. The pulse r_i
        # starts at t_i - dt, so c[n] is the flow at t_0 - dt + n * dt.
        first_is_undefined = bool(depth.isel(time=0).isnull().all())
        uh_da = xr.DataArray(self.unithydro.values, dims=['uh_time'])
        hydrograph = xr.apply_ufunc(
            sg.convolve,
            depth.fillna(0),
            uh_da,
            input_core_dims=[['time'], ['uh_time']],
            output_core_dims=[['time']],
            exclude_dims={'time'},
            vectorize=True,
            **kwargs
        )
        n_out = hydrograph.sizes['time']
        new_time = time_vals[0] + (np.arange(n_out) - 1) * self.timestep
        hydrograph = hydrograph.assign_coords(time=new_time)
        if first_is_undefined:
            # Undefined first pulse (t=0 of a storm): start at its time
            hydrograph = hydrograph.isel(time=slice(1, None))
        hydrograph = hydrograph.transpose('time', ...)
        hydrograph['time'].attrs = {'standard_name': 'time', 'units': 'hr'}
        hydrograph.attrs = {'units': 'm3/s',
                            'standard_name': 'flood_hydrograph'}
        hydrograph.name = 'q'
        return hydrograph

    def compute(self, timestep: float, upper_tail_threshold: float = 1e-4,
                **kwargs: Any) -> Type['LumpedUnitHydrograph']:
        """
        Trigger calculation of desired unit hydrograph

        Args:
            timestep (float): Desired time step in hours.
            upper_tail_threshold (float, optional): Tolerance for the unit
                hydrograph upper tail volume accumulation. High tolerance could
                imply a unit  hydrograph that isnt strighly unitary.
                Defaults to 1e-4. 

        Raises:
            ValueError: If give the class a wrong UH kind.

        Returns:
            self: Updated Class
        """
        self.kwargs = {**self.kwargs, **kwargs}
        self.timestep = timestep
        method = self.method
        if method == 'Clark':
            uh, uh_params = self._Clark(timestep=timestep, **kwargs)
        elif method == 'SCS':
            uh, uh_params = self._SCS(timestep=timestep, **kwargs)
        elif method == 'Linsley':
            uh, uh_params = self._Linsley(**kwargs)
        elif method == 'Gray':
            uh, uh_params = self._Gray(**kwargs)
        else:
            raise ValueError(f'method="{method}" not valid!')

        uh = uh[(uh.cumsum()/uh.sum()) < 1-upper_tail_threshold]
        self.unithydro, self.params = uh, uh_params
        self.scurve = self.get_SHydrograph()
        self.update_duration(self.timestep)

        return self

    def plot(self, **kwargs: Any) -> Tuple['plt.Figure', 'plt.Axes']:
        """
        Simple accessor to plotting the unit hydrograph
        Args:
            **kwargs are given to pandas plot method
        Returns:
            Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: 
            A tuple containing the figure and axes of the plot.
        """
        params = self.params.to_dict()
        text = [f'{key}: {val:.2f}' for key, val in params.items()]
        text = ' ; '.join(text)
        fig = self.unithydro.plot(xlabel='(hr)', ylabel='m3 s-1 mm-1',
                                  title=text, **kwargs)
        import matplotlib.pyplot as plt
        ax = plt.gca()
        return (fig, ax)

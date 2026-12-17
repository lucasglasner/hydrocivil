'''
 Author: Lucas Glasner (lgvivanco96@gmail.com)
 Create Time: 1969-12-31 21:00:00
 Modified by: Lucas Glasner,
 Modified time: 2024-05-06 16:24:28
 Description:
 Dependencies:
'''

import numpy as np
import pandas as pd
import copy as pycopy
import xarray as xr

from typing import Any, Type
from numpy.typing import ArrayLike
from .global_vars import SHYETO_DATA, DURCOEFS_PGAUGES
from .misc import obj2xarray, series2func, rsquared, alternating_block_sort
import warnings



def _is_scipy_distribution(name: str) -> bool:
    """Check if name is a scipy.stats distribution (imports scipy lazily)."""
    import scipy.stats as st
    return hasattr(st, name)


# -------------------- Intensity-duration-frequency curves ------------------- #
def grunsky_coef(storm_duration: float | ArrayLike,
                 expon: float = 0.5) -> float:
    """
    This function computes the duration coefficient given by a Grunsky-like
    Formula. Those formulas state that the duration coefficient is a power
    law of the storm duration t:

        Cd (t) = (t / 24) ^ b

    Where "t" is the storm duration of interest in hours, and "b" is an
    empirical parameter. The traditional Grunsky formula assumes b = 0.5,
    which is generally valid for cyclonic precipitation on flat terrain24.
    However, for convective rainfall or rainfall on complex terrain24, a
    different power-law may apply (or may not).

    References:
        ???
        Stowhas, Ludwing (2017). Fundamentos de Hidrología Aplicada. Editorial
        Universidad Federico Santa María. Valparaíso, Chile.

    Args:
        storm_duration (float | ArrayLike): storm duration in (hours)
        expon (float): Exponent of the power law. Defaults to 0.5 (Grunsky).

    Returns:
        CD (float | ArrayLike): Duration coefficient (dimensionless)
    """
    return (storm_duration/24)**expon


def bell_coef(storm_duration: float | ArrayLike,
              cd1: float | ArrayLike) -> float | ArrayLike:
    """
    This function computes the duration coefficient given by the Bell Formula.
    These formula state that the duration coefficient is given by:

        Cd (t) = (0.54 * (t * 60)^0.25 - 0.5) * Cd(1)

    Where "t" is the storm duration of interest in hours, and Cd(1) is the
    duration coefficient for a 1 hour storm duration. This formula is generally
    valid for very short storms of duration less than 1 hour.

    References:
        Bell, F.C. (1969) Generalized pr-Duration-Frequency
        Relationships. Journal of Hydraulic Division, ASCE, 95, 311-327.

    Args:
        storm_duration (float | ArrayLike): duration in (hours)
        cd1 (float | ArrayLike): Duration coefficient for 1 hour duration.
    Returns:
        CD (float | ArrayLike): Duration coefficient (dimensionless)
    """
    storm_duration = np.asarray(storm_duration, dtype=float)
    if np.any(storm_duration >= 1):
        raise ValueError("Bell formula is only valid for durations < 1 hr.")
    a = (0.54*((storm_duration*60)**0.25)-0.5)
    a = np.where(a < 0, 0, a)
    return a * cd1


def validate_duration(storm_duration: float | ArrayLike) -> None:
    """
    Validate storm duration input.
    """
    durations = np.asarray(storm_duration, dtype=float)
    if np.any(durations < 0):
        raise ValueError("Storm duration must be positive.")


def duration_coef(storm_duration: int | float, ref_pgauge: str = 'Grunsky',
                  expon: float = 0.5, bell_threshold: int | float = 1,
                  **kwargs) -> float:
    """
    Compute duration coefficient to convert 24 hour precipitation to a
    target duration. Used to estimate rainfall for different durations based on
    empirical formulas. By default:

    - For durations >= 1 hr, Grunsky's formula is used.
    - For durations < 1 hr, Bell's formula is used.
    - If a reference rain gauge is specified (other than 'Grunsky'),
      coefficients are interpolated from predefined tables. Bell's formula is
      still applied for durations < 1 hr and can be controled with the
      bell_threshold parameter.

    Args:
        storm_duration (int, float, or array-like): Target duration(s) [hr].
        ref_pgauge (str, optional): Reference gauge name or 'Grunsky' method.
            Options: Putre, Lequena, Toconce, Rivadavia, La Paloma, Illapel,
            La Tranquilla, Quillota, Rungue, Lago Peñuelas, Los Panguiles,
            Quinta Normal, San Joaquin, Pirque, Melipilla, Rapel, Llaullauquén,
            San Fernando, Curicó, Armerillo, Colbún, Chillán, Concepción,
            Polcura, Quilaco, Temuco, Pullinque, Valdivia, Osorno, Ensenada,
            Puerto Montt, Lago Chapo, Canutillar, Chaitén, Puerto Aysén,
            Punta Arenas. Default is 'Grunsky'.
        expon (float): Exponent of the Grunsky power law. Defaults to 0.5.
        bell_threshold (int, float): Duration threshold [hr] below which
            Bell's formula is applied. Default is 1 hr. Force to 0 to disable.
    Returns:
        np.ndarray: Duration coefficient(s) (dimensionless).
    """
    validate_duration(storm_duration)
    validate_duration(bell_threshold)

    durations = np.asarray(storm_duration, dtype=float)
    scalar_input = durations.ndim == 0
    durations = np.atleast_1d(durations)

    bell_mask = durations < bell_threshold
    if ref_pgauge == 'Grunsky':
        coefs = grunsky_coef(durations, expon=expon)
        cd1 = grunsky_coef(1.0, expon=expon)
    else:
        if ref_pgauge not in DURCOEFS_PGAUGES.columns:
            raise ValueError(f"Reference rain gauge '{ref_pgauge}' not found.")
        if durations.max() > DURCOEFS_PGAUGES.index.max():
            warnings.warn(
                f"Maximum duration {durations.max()} hr exceeds "
                f"table maximum of {DURCOEFS_PGAUGES.index.max()} hr for gauge "
                f"'{ref_pgauge}'. Extrapolating beyond table bounds.",
                UserWarning
            )
        func = series2func(DURCOEFS_PGAUGES[ref_pgauge], **kwargs)
        coefs = func(durations)
        cd1 = DURCOEFS_PGAUGES[ref_pgauge].loc[1]

    if bell_mask.any():
        coefs = coefs.copy()
        coefs[bell_mask] = bell_coef(durations[bell_mask], cd1=cd1)

    coefs = np.clip(coefs, 0, None)
    return coefs if not scalar_input else coefs[0]


class IDF:
    """
    General Intensity-Duration-Frequency (IDF) relationship handler.
    """

    def __init__(self,
                 timestep: float,
                 rain24: ArrayLike = None,
                 idf: ArrayLike = None,
                 duration_limits: ArrayLike = (0, 72)) -> None:
        """
        Intensity-Duration-Frequency (IDF) relationship handler.

        Args:
            timestep (float): Time step or resolution in hours.
            rain24 (ArrayLike, optional): Rainfall amount(s) in mm per 24 hours.
            idf (ArrayLike, optional): IDF curve as an array with an
                identifiable 'duration' dimension. If None, IDF will be computed
                from rainfall using duration_coef. Defaults to None.
            duration_limits (ArrayLike, optional): Min and max duration limits
                in hours for the IDF curve. Defaults to (0, 72).
        """
        # Validate inputs
        self._validate_inputs(timestep, rain24, idf, duration_limits)

        # Convert rain24 and idf to xarray DataArrays
        xr_rain24 = obj2xarray(
            rain24, name='rain24') if rain24 is not None else None
        xr_idf = obj2xarray(
            idf, name='idf') if idf is not None else None

        if rain24 is None and idf is not None:
            self.idf_computation_path = 'idf-from-sample'
            xr_idf = self._validate_idf_curve(xr_idf)
        else:
            self.idf_computation_path = 'idf-from-rain24'

        # Store input arguments
        self.timestep = timestep
        self.rain24 = xr_rain24
        self.idf = None
        self.rdf = None
        self.dcoefs = None
        self.duration_limits = duration_limits

        # Build aditional attributes
        self.durations = self._build_duration_axis()
        self.idf_sampled = xr_idf
        self.rdf_sampled = None
        self.dcoefs_sampled = None
        self.rsquared_ = None
        self.fitcoefs_ = None
        self.parametric_ = None
        self.idf_model_type_ = None
        self.bell_threshold_ = None

    # -------------------------------- Validations --------------------------- #
    def _validate_inputs(self,
                         timestep: float,
                         rain24: ArrayLike,
                         idf: ArrayLike,
                         duration_limits: ArrayLike):
        """
        Validate input parameters for IDF class.
        """
        if (rain24 is not None) == (idf is not None):
            raise ValueError("Must specify exactly one of 'rain24' or 'idf'")

        validate_duration(duration_limits)

        if timestep <= 0:
            raise ValueError(f"timestep must be positive, got {timestep}")

        if np.array(duration_limits).ndim != 1 or len(duration_limits) != 2:
            raise ValueError("duration_limits must be a 1D array of length 2")

        if duration_limits[1] < 24:
            raise ValueError("Maximum duration limit should be at least 24 hr")

    def _validate_idf_curve(self, xr_idf_curve: xr.DataArray) -> xr.DataArray:
        """
        Validate IDF curve structure and sort by duration if needed.
        """
        if 'duration' not in xr_idf_curve.dims:
            raise ValueError("idf_curve must have a 'duration' dimension")
        if (xr_idf_curve < 0).any():
            raise ValueError("IDF curve values must be non-negative")
        # Ensure monotonic increasing duration coordinate
        if not xr_idf_curve['duration'].to_series().is_monotonic_increasing:
            xr_idf_curve = xr_idf_curve.sortby('duration')
        return xr_idf_curve

    # -------------------------------- Conversions --------------------------- #
    def _idf2rdf(self, xr_idf: xr.DataArray) -> xr.DataArray:
        """Convert IDF to RDF curve."""
        xr_rdf = xr_idf * xr_idf['duration']
        xr_rdf.name = 'rainfall'
        xr_rdf.attrs = {'standard_name': 'total_rainfall',
                        'units': 'mm'}
        return xr_rdf

    def _rdf2idf(self, xr_rdf: xr.DataArray) -> xr.DataArray:
        """Convert RDF to IDF curve."""
        durations = xr_rdf['duration']
        xr_idf = xr_rdf / durations
        xr_idf.name = 'intensity'
        xr_idf.attrs = {'standard_name': 'precipitation_rate',
                        'units': 'mm/hr'}
        return xr_idf

    def _idf2dcoef(self, xr_idf: xr.DataArray) -> xr.DataArray:
        """Convert IDF to duration coefficient."""
        durations = xr_idf['duration']
        cds = xr_idf * durations
        cds = cds / cds.interp(duration=24)
        cds.name = 'dcoef'
        cds.attrs = {'standard_name': 'duration_coefficient',
                     'units': '-'}
        return cds

    def _rdf2dcoef(self, xr_rdf: xr.DataArray) -> xr.DataArray:
        """Convert RDF to duration coefficient."""
        cds = xr_rdf / xr_rdf.interp(duration=24)
        cds.name = 'dcoef'
        cds.attrs = {'standard_name': 'duration_coefficient',
                     'units': '-'}
        return cds

    def _force0duration(self) -> xr.DataArray:
        """
        Force duration coefficient at 0 duration to be 0.
        Force RDF at 0 duration to be 0.
        Force IDF at 0 duration to be np.nan.
        """
        self.idf.loc[{'duration': 0}] = np.nan
        self.rdf.loc[{'duration': 0}] = 0
        self.dcoefs.loc[{'duration': 0}] = 0

    # ----------------------------- Parametric Models ------------------------ #
    @staticmethod
    def _powerlaw_type1(t, b, rain_24):
        """
        Type I power law model with constraint i(24) = rain_24/24
        i(t) = a / t^b, where a = rain_24 * 24^(b-1)
        """
        a = rain_24 * (24 ** (b - 1))
        return a / (t ** b)

    @staticmethod
    def _powerlaw_type2(t, b, c, rain_24):
        """
        Type II power law model with constraint i(24) = rain_24/24
        i(t) = a / (t^b + c), where a = rain_24 * (24^b + c) / 24
        """
        a = rain_24 * (24 ** b + c) / 24
        return a / (t ** b + c)

    @staticmethod
    def _powerlaw_type3(t, b, c, rain_24):
        """
        Type III power law model with constraint i(24) = rain_24/24
        i(t) = a / (t + c)^b, where a = rain_24 * (24 + c)^b / 24
        """
        a = rain_24 * ((24 + c) ** b) / 24
        return a / ((t + c) ** b)

    # ----------------------------------- Core ------------------------------- #
    @staticmethod
    def _make_duration_coord(values: ArrayLike) -> xr.DataArray:
        """Create a duration coordinate DataArray with standard metadata."""
        if isinstance(values, xr.DataArray):
            values = values.values
        da = xr.DataArray(np.asarray(values, dtype=float), dims=['duration'])
        da['duration'].attrs = {'standard_name': 'duration', 'units': 'hr'}
        return da

    def _stamp_duration_attrs(self) -> None:
        """Stamp standard duration metadata on all stored IDF DataArrays."""
        dur_attrs = {'standard_name': 'duration', 'units': 'hr'}
        targets = ('idf', 'rdf', 'dcoefs',
                   'idf_sampled', 'rdf_sampled', 'dcoefs_sampled')
        for name in targets:
            da = getattr(self, name, None)
            if isinstance(da, xr.DataArray) and 'duration' in da.coords:
                da['duration'].attrs = dur_attrs

    def _build_duration_axis(self):
        """
        Build time axis based on duration limits and timestep.
        """
        dt = self.timestep
        dur_min, dur_max = self.duration_limits
        return self._make_duration_coord(np.arange(dur_min, dur_max + dt, dt))

    def _sample_idf_curve(self, durations: ArrayLike = None,
                          **kwargs) -> xr.DataArray:
        """
        Build the IDF and RDF curve based on rain and duration coeficients
        """
        # Build
        if durations is None:
            durations = DURCOEFS_PGAUGES.index.values
        durations = self._make_duration_coord(durations)
        cds = duration_coef(durations, **kwargs)
        cds = xr.DataArray(cds, dims=['duration'], name='cds',
                           coords={'duration': durations})
        rdf = self.rain24.expand_dims({'duration': durations}, axis=0) * cds
        idf = rdf / rdf['duration']

        # Name and attrs
        rdf.name = 'rainfall'
        rdf.attrs = {'standard_name': 'total_rainfall',
                     'units': 'mm'}

        idf.name = 'intensity'
        idf.attrs = {'standard_name': 'precipitation_rate',
                     'units': 'mm/hr'}

        self.idf_sampled = idf
        self.rdf_sampled = rdf
        self.dcoefs_sampled = self._rdf2dcoef(rdf)
        return idf, rdf

    def _fit_parametric_model(self, idf_model_type: int, **kwargs):
        """
        Fit a parametric IDF model to the sampled IDF curve and store the
        fit coefficients and R-squared value.

        The fit enforces the constraint i(24) = rain24/24, reducing the number
        of free parameters by one. The derived parameter `a` is computed from
        the fitted parameters and rain_24 and stored as the first element of
        fitcoefs_.
        """
        func_map = {
            1: (self._powerlaw_type1, [[], [], []]),     # a, b, + r2
            2: (self._powerlaw_type2, [[], [], [], []]),  # a, b, c, + r2
            3: (self._powerlaw_type3, [[], [], [], []])  # a, b, c, + r2
        }

        from scipy.optimize import curve_fit
        func, output_dims = func_map[idf_model_type]

        def _func2fit(i, t, rain_24, **kwargs):
            # Create wrapper with explicit parameters based on model type
            if idf_model_type == 1:
                # Type I: only b parameter
                def func_with_rain_24(t_fit, b): return func(
                    t_fit, b, rain_24)
                popt, _ = curve_fit(func_with_rain_24, t, i,
                                    bounds=(0, np.inf), **kwargs)
                b, = popt
                a = rain_24 * (24 ** (b - 1))
            else:
                # Type II and III: b, c parameters
                def func_with_rain_24(t_fit, b, c): return func(
                    t_fit, b, c, rain_24)
                popt, _ = curve_fit(func_with_rain_24, t, i,
                                    bounds=(0, np.inf), **kwargs)
                b, c = popt
                if idf_model_type == 2:
                    a = rain_24 * (24 ** b + c) / 24
                else:
                    a = rain_24 * ((24 + c) ** b) / 24

            return (a, *popt, rsquared(i, func(t, *popt, rain_24)))

        # Get rain24 at 24 hours
        rain_24 = self.idf_sampled.interp(duration=24) * 24

        output = xr.apply_ufunc(_func2fit,
                                self.idf_sampled,
                                self.idf_sampled['duration'],
                                rain_24,
                                input_core_dims=[
                                    ['duration'], ['duration'], []],
                                output_core_dims=output_dims,
                                vectorize=True,
                                kwargs=kwargs)
        popt = output[:-1]
        r2 = output[-1]
        self.rsquared_ = r2
        self.fitcoefs_ = popt
        return popt, r2

    def _force_bell_threshold(self, idf: xr.DataArray,
                              bell_threshold: float) -> xr.DataArray:
        """
        Force Bell threshold application on the IDF curve.
        """
        if bell_threshold == 0:
            return idf
        name, attrs = idf.name, idf.attrs
        rdf = self._idf2rdf(idf)
        dcoef = self._rdf2dcoef(rdf)

        bell_mask = idf['duration'] < bell_threshold
        if bell_mask.any():
            t, cd1 = xr.broadcast(idf['duration'][bell_mask],
                                  dcoef.interp(duration=1))
            dcoef_bell = bell_coef(t, cd1)
            dcoef.loc[{'duration': idf['duration'][bell_mask]}] = dcoef_bell
            idf = dcoef * rdf.interp(duration=24) / idf['duration']
            idf.name = name
            idf.attrs = attrs
        return idf

    def _evaluate_parametric_model(self, durations: ArrayLike,
                                   idf_model_type: int) -> xr.DataArray:
        """
        Evaluate the fitted parametric model at given durations.
        """
        durations = self._make_duration_coord(durations)
        if self.fitcoefs_ is None and self.rsquared_ is None:
            raise ValueError("Model must be fitted before evaluation.")

        model_map = {
            1: self._powerlaw_type1,
            2: self._powerlaw_type2,
            3: self._powerlaw_type3
        }

        model = model_map[idf_model_type]

        # Get rain24 for a 24 hour storm
        rain_24 = self.idf_sampled.interp(duration=24) * 24

        # Evaluate model with rain_24 constraint (fitcoefs_[0] is `a`,
        # which is derived internally by the model from rain_24; skip it)
        idf = model(durations, *self.fitcoefs_[1:], rain_24)
        idf = idf.assign_coords({'duration': durations})
        idf = idf.transpose(*self.idf_sampled.dims)
        idf.name = 'precipitation_rate'
        idf.attrs = {'standard_name': 'precipitation_rate',
                     'units': 'mm/hr'}
        return idf

    def fit(self, parametric=True, idf_model_type: int = 2,
            bell_threshold: float = 1, **kwargs) -> Type['IDF']:
        """
        Fit the Intensity-Duration curve using the specified computation path.
        This method fits an IDF curve based on either rainfall data or existing
        IDF data, applies a parametric model, and computes related rainfall
        properties including RDF(Rainfall-Duration) and disaggregation/duration
        coefficients.

        Args:
            parametric (bool): If True, fits a parametric model to the IDF
                curve. If False, interpolate/extrapolate the sampled IDF curve
                directly. Defaults to True.
            idf_model_type (int, optional): Type of parametric model to fit.
                Options:
                    1: Type I power law: i(t) = a / t^b
                    2: Type II power law: i(t) = a / (t^b + c)
                    3: Type III power law: i(t) = a / (t + c)^b
                Defaults to 2.
            bell_threshold (int, float): Duration threshold [hr] below which
                Bell's formula is applied. Default is 1 hr. Force to 0 to
                disable.
            **kwargs: Additional keyword arguments for duration_coef if rain24
                is provided (e.g., ref_pgauge, expon, etc.).

        Returns:
            IDF: The instance itself with updated attributes.
        Raises:
            AttributeError: If required attributes for the specified
                idf_computation_path are not properly initialized in the class
                constructor.
        """
        # Validate idf_model_type
        if idf_model_type not in [1, 2, 3]:
            raise ValueError("idf_model_type must be 1, 2, or 3")

        # Store input parameters for futher reference
        self.parametric_ = parametric
        self.idf_model_type_ = idf_model_type
        self.bell_threshold_ = bell_threshold

        if self.idf_computation_path == 'idf-from-rain24':
            if 'ref_pgauge' in kwargs and kwargs['ref_pgauge'] != 'Grunsky':
                if parametric:
                    self._sample_idf_curve(**kwargs)
                    self._fit_parametric_model(idf_model_type)
                    idf = self._evaluate_parametric_model(self.durations,
                                                          idf_model_type)
                else:
                    self._sample_idf_curve(self.durations, **kwargs)
                    idf = self.idf_sampled
                idf = self._force_bell_threshold(idf, bell_threshold)
                self.idf = idf
                self.rdf = self._idf2rdf(self.idf)
                self.dcoefs = self._idf2dcoef(self.idf)
            else:
                self._sample_idf_curve(self.durations,
                                       bell_threshold=bell_threshold, **kwargs)
                self.idf = self.idf_sampled
                self.rdf = self.rdf_sampled
                self.dcoefs = self.dcoefs_sampled

        if self.idf_computation_path == 'idf-from-sample':
            self.rdf_sampled = self._idf2rdf(self.idf_sampled)
            self.dcoefs_sampled = self._idf2dcoef(self.idf_sampled)
            if parametric:
                self._fit_parametric_model(idf_model_type)
                idf = self._evaluate_parametric_model(self.durations,
                                                      idf_model_type)
            else:
                # Check if extrapolation is needed
                sampled_max = float(self.idf_sampled['duration'].max())
                sampled_min = float(self.idf_sampled['duration'].min())
                cond = (self.durations > sampled_max).any()
                cond = cond or (self.durations < sampled_min).any()
                if cond:
                    warnings.warn(
                        f"Extrapolating beyond sampled duration bounds "
                        f"[{sampled_min}, {sampled_max}] hr. Results may be "
                        f"unreliable. Consider fitting a parametric model.",
                        UserWarning
                    )
                idf = self.idf_sampled.interp(
                    duration=self.durations,
                    kwargs={"fill_value": "extrapolate"})
            idf = self._force_bell_threshold(idf, bell_threshold)
            self.idf = idf
            self.rdf = self._idf2rdf(self.idf)
            self.dcoefs = self._idf2dcoef(self.idf)

        self._force0duration()
        self._stamp_duration_attrs()
        return self


# ------------------------------- Design Storms ------------------------------ #
class RainStorm(IDF):
    """
    Generic class to build rainstorms that follow any of scipy theoretical
    distributions (e.g 'norm', 'skewnorm', 'gamma', etc), empirical synthetic
    hyetographs (e.g SCS Type I, G2_Espildora1979, G4p50_Varas1985, etc), or
    specific design storm methods like triangular, alternating block or instant
    intensity hyetographs (Chow, 1995).
    """
    PREDEFINED_STORMS = SHYETO_DATA.columns

    def __init__(self, storm_type: str, timestep: float,
                 rain24: float | ArrayLike = None, idf: ArrayLike = None,
                 idf_scaling: bool = True, duration_limits: ArrayLike = (0, 72),
                 **storm_kwargs) -> None:
        """
        Synthetic RainStorm builder

        Args:
            storm_type (str): Type of storm model to use.
                - Options:
                   G1_Espildora1979, G2_Espildora1979, G3_Espildora1979,
                   G1_Benitez1985, G2_Benitez1985, G3_Benitez1985,
                   SCS_I24, SCS_IA24,
                   SCS_II6, SCS_II12, SCS_II24, SCS_II48,
                   SCS_III24,
                   G1p10_Varas1985, G1p25_Varas1985, G1p50_Varas1985,
                   G1p75_Varas1985, G1p90_Varas1985,
                   G2p10_Varas1985, G2p25_Varas1985, G2p50_Varas1985,
                   G2p75_Varas1985, G2p90_Varas1985,
                   G3p10_Varas1985, G3p25_Varas1985, G3p50_Varas1985,
                   G3p75_Varas1985, G3p90_Varas1985,
                   G4p10_Varas1985, G4p25_Varas1985, G4p50_Varas1985,
                   G4p75_Varas1985, G4p90_Varas1985,
                - SciPy distribution (e.g., 'norm', 'gamma')
                - alternating_block
            timestep (float): Time step or resolution in hours.
            rain24 (ArrayLike, optional): rainfall amount(s) in mm per 24 hours.
            idf (ArrayLike, optional): IDF curve as an array with an
                identifiable 'duration' dimension. If None, IDF will be computed
                from rainfall using duration_coef. Defaults to None.
            idf_scaling (bool): If True, scale the hyetograph to match the
                intensity-duration curve at the specified rain24. Defaults to
                True.
            bell_threshold (int, float): Duration threshold [hr] below which
                Bell's formula is applied. Default is 1 hr. Force to 0 to
                disable.
            duration_limits (ArrayLike, optional): Min and max duration limits
                in hours for the IDF curve. Defaults to (0, 72).
            **storm_kwargs: Additional parameters depending on storm type.
                - For triangular: Optional peak_time_ratio (float) in hours.
                - For alternating_block: No extra parameters needed.
                - For theoretical design methods: No extra parameters needed.
                - For SciPy distributions: `loc`, `scale`, and shape params.
        """
        # Check design computation path
        if storm_type in self.PREDEFINED_STORMS:
            self.pr_dimless = self._predefined_hyetograph(storm_type)
            self._pr_dimless_cum = self._normalize_cumulative(
                self.pr_dimless.cumsum())
        elif _is_scipy_distribution(storm_type):
            self.pr_dimless, self._pr_dimless_cum = self._scipy_hyetograph(
                storm_type, **storm_kwargs)
        elif storm_type in ['triangular', 'alternating_block',
                            'instant_intensity']:
            if idf_scaling is False:
                raise ValueError(
                    "idf_scaling must be True for design storm methods.")
            # Design storm methods doesnt rely on dimensionless hyetographs
            self.pr_dimless = None
            self._pr_dimless_cum = None
            if storm_type == 'instant_intensity':
                raise NotImplementedError(
                    f"{storm_type} method not yet implemented.")
        else:
            raise ValueError(f"Unknown storm_type '{storm_type}'")

        # Determine if IDF scaling is to be applied
        if rain24 is not None:
            self.idf_scaling = idf_scaling
        else:
            self.idf_scaling = True

        # Initialize base IDF class
        super().__init__(timestep=timestep, rain24=rain24, idf=idf,
                         duration_limits=duration_limits)

        # Store input arguments
        self.storm_type = storm_type
        self.storm_kwargs = storm_kwargs

        # Initialize additional attributes
        self.time = None
        self.pr = None
        self.pr_cum = None
        self.pr_depth = None
        self.storm_duration = None
        self.storm_onset_time = None

    def copy(self) -> Type['RainStorm']:
        """
        Create a deep copy of the class itself
        """
        return pycopy.deepcopy(self)

# --------------------------------- Utilities -------------------------------- #
    def _build_time_axis(self, storm_end: float, tail_duration: float
                         ) -> xr.DataArray:
        """
        Build the storm time axis [hr]. It goes from 0 to the end of the
        latest storm (onset + duration) rounded up to a multiple of the
        timestep, and is then extended by tail_duration (also rounded up).
        """
        dt = self.timestep
        n_storm = int(np.ceil(storm_end / dt - 1e-9))
        n_tail = int(np.ceil(tail_duration / dt - 1e-9))
        time = np.arange(n_storm + n_tail + 1) * dt
        time = xr.DataArray(time, dims=['time'], coords={'time': time})
        time['time'].attrs = {'standard_name': 'time', 'units': 'hr'}
        return time

    @staticmethod
    def _normalize_cumulative(cum: pd.Series) -> pd.Series:
        """Rescale a dimensionless cumulative hyetograph to go from 0 to 1."""
        cum = cum - cum.iloc[0]
        total = cum.iloc[-1]
        if not total > 0:
            raise ValueError('Dimensionless hyetograph has no rainfall in '
                             'the normalized time interval [0, 1].')
        return cum / total

# -------------------- IDF functionality and design storms ------------------- #
    def fit(self, parametric: bool = True, idf_model_type: int = 2,
            bell_threshold: float = 1, **kwargs) -> Type['RainStorm']:
        """
        Rewrite the fit method to include hyetograph generation along with IDF
        fitting/scaling.

        Args:
            parametric (bool): If True, fits a parametric model to the IDF
                curve. If False, interpolate/extrapolate the sampled IDF curve
                directly. Defaults to True.
            idf_model_type (int, optional): Type of parametric model to fit.
                Options:
                    1: Type I power law: i(t) = a / t^b
                    2: Type II power law: i(t) = a / (t^b + c)
                    3: Type III power law: i(t) = a / (t + c)^b
                Defaults to 2.
            bell_threshold (int, float): Duration threshold [hr] below which
                Bell's formula is applied. Default is 1 hr. Force to 0 to
                disable.
            **kwargs: Additional keyword arguments for duration_coef if rain24
                is provided (e.g., ref_pgauge, expon, etc.).
        """
        if self.idf_scaling:
            super().fit(parametric=parametric,
                        idf_model_type=idf_model_type,
                        bell_threshold=bell_threshold,
                        **kwargs)
        else:
            # Build IDF without scaling
            self.rdf = self.rain24.expand_dims({'duration': self.durations})
            self.idf = self._rdf2idf(self.rdf)
            self.dcoefs = self._rdf2dcoef(self.rdf)
            self._stamp_duration_attrs()
        return self

# -------------------- Synthetic Hyetograph functionality -------------------- #
    def _predefined_hyetograph(self, kind: str) -> pd.Series:
        """
        Synthetic hyetograph generator function for predefined synthetic
        hyetographs.

        Args:
            kind (str): Type of synthetic hyetograph to use.
                Can be any of:
                   > "SCS_X" with X = I24,IA24,II6,II12,II24,II48,III24
                   > "GX_Benitez1985" with X = 1,2,3
                   > "GX_Espildora1979" with X = 1,2,3
                   > "GXpY_Varas1985" with X = 1,2,3,4 and Y=10,25,50,75,90
        """
        return SHYETO_DATA[kind]

    def _scipy_hyetograph(self, kind: str, loc: float = 0.5, scale: float = 0.1,
                          flip: bool = False, n: int = 1000, **kwargs: Any
                          ) -> tuple[pd.Series, pd.Series]:
        """
        Synthetic hyetograph built from any scipy.stats distribution with the
        given loc, scale and shape parameters, defined on the normalized time
        interval [0, 1]. The cumulative curve comes from the distribution's
        CDF, rescaled so it goes exactly from 0 to 1 (the part of the
        distribution outside [0, 1] is discarded).

        Returns:
            (tuple): dimensionless hyetograph (fraction of the total rainfall
                per normalized time step) and its cumulative curve.
        """
        import scipy.stats as st
        time_dimless = np.linspace(0, 1, n)
        distr = getattr(st, kind)
        cdf = distr.cdf(time_dimless, loc=loc, scale=scale, **kwargs)
        if flip:
            # Mirror the hyetograph in time: F'(x) = F(1) - F(1 - x)
            cdf = cdf[-1] - cdf[::-1]
        cum = self._normalize_cumulative(pd.Series(cdf, index=time_dimless))
        pr_dimless = cum.diff().fillna(0)
        return pr_dimless, cum

    def _cumfraction_shyeto(self, x: xr.DataArray, **interp_kwargs
                            ) -> xr.DataArray:
        """
        Evaluate the dimensionless cumulative hyetograph (0 to 1) at the
        normalized storm times x (0 to 1).
        """
        source = xr.DataArray(
            self._pr_dimless_cum.values, dims=['source_time'],
            coords={'source_time': self._pr_dimless_cum.index.values})
        frac = source.interp(source_time=x, **interp_kwargs)
        return frac.reset_coords(drop=True)

    @staticmethod
    def _cumfraction_triangular(x: xr.DataArray, peak_time_ratio: float
                                ) -> xr.DataArray:
        """
        Cumulative fraction (0 to 1) of a triangular hyetograph that starts
        at x=0, peaks at x=peak_time_ratio and ends at x=1.
        """
        r = peak_time_ratio
        rising = x**2 / r
        falling = 1 - (1 - x)**2 / (1 - r)
        return xr.where(x <= r, rising, falling)

# ----------------------------------- Core ----------------------------------- #
    def _build_inputs(self,
                      target_duration: ArrayLike,
                      onset_time: ArrayLike,
                      ) -> tuple[xr.DataArray, xr.DataArray,
                                 xr.DataArray, xr.DataArray]:
        """
        Broadcast target_duration/onset_time to the rdf curve and validate
        input values.
        """
        # Validate and transform inputs
        if self.rdf is None:
            raise ValueError("IDF curve must be computed before building a "
                             "storm. Call fit() method first.")

        xr_rdf = self.rdf.copy()
        xr_target_duration = obj2xarray(target_duration,
                                        name='target_duration')
        xr_onset_time = obj2xarray(onset_time,
                                   name='onset_time')

        for name, arr in [('target_duration', xr_target_duration),
                          ('onset_time', xr_onset_time)]:
            if arr is not None and (arr < 0).any():
                raise ValueError(f"{name} must be non-negative")

        # Rename generic dimension names to avoid broadcasting conflicts
        arrays = {'target_duration': xr_target_duration,
                  'onset_time': xr_onset_time}
        for prefix, da in arrays.items():
            if da is not None and 'dim_' in str(da.dims):
                new_dims = {dim: f'{prefix}_{i}'
                            for i, dim in enumerate(da.dims)
                            if dim.startswith('dim_')}
                arrays[prefix] = da.rename(new_dims)
        xr_target_duration, xr_onset_time = (arrays['target_duration'],
                                             arrays['onset_time'])

        # Broadcast to same shape
        xr_target_duration, _ = xr.broadcast(xr_target_duration,
                                             xr_rdf.isel(duration=0))
        xr_onset_time, _ = xr.broadcast(xr_onset_time, xr_target_duration)
        return (xr_target_duration, xr_onset_time)

    def _evaluate_rdf(self, xr_duration: xr.DataArray, **interp_kwargs
                      ) -> xr.DataArray:
        """Evaluate RDF curve at target durations."""
        dmin, dmax = self.duration_limits
        if (xr_duration < dmin).any() or (xr_duration > dmax).any():
            raise ValueError(
                f"Cannot compute storm for durations outside IDF curve bounds "
                f"[{dmin}, {dmax}] hr. Requested: [{float(xr_duration.min())}, "
                f"{float(xr_duration.max())}] hr")
        rain = self.rdf.interp(duration=xr_duration, **interp_kwargs)
        rain = rain.reset_coords(drop=True)
        return rain

    def _cum_altblock(self, tau: xr.DataArray, xr_duration: xr.DataArray,
                      **interp_kwargs) -> xr.DataArray:
        """
        Cumulative rainfall [mm] of the alternating block method (Chow et al.,
        1988) evaluated at the elapsed storm times tau.

        The storm of duration D is split in n = ceil(D / timestep) blocks. The
        block depths are the increments of the rainfall-duration curve,
        P(min(k*dt, D)) - P((k-1)*dt), so the last block is partial when D is
        not a multiple of the timestep and the storm always accumulates P(D).
        Blocks are rearranged with the largest one at the center, alternating
        to the left and right.
        """
        dt = self.timestep
        n_max = int(np.ceil(float(xr_duration.max()) / dt - 1e-9))
        grid = np.arange(n_max + 1) * dt
        block_time = xr.DataArray(grid, dims=['block'])
        durations = xr.where(block_time < xr_duration, block_time, xr_duration)
        rain_k = self._evaluate_rdf(durations, **interp_kwargs)
        n_blocks = np.ceil(xr_duration / dt - 1e-9).astype(int)

        def _arrange(rain_k: np.ndarray, n: int) -> np.ndarray:
            n = int(n)
            cum = np.zeros_like(rain_k, dtype=float)
            if n > 0:
                blocks = np.diff(rain_k[:n + 1])
                cum[1:n + 1] = np.cumsum(alternating_block_sort(blocks))
                cum[n + 1:] = cum[n]
            return cum

        cum_k = xr.apply_ufunc(_arrange, rain_k, n_blocks,
                               input_core_dims=[['block'], []],
                               output_core_dims=[['block']],
                               vectorize=True)
        # Linear interpolation in time (np.interp clamps outside the grid:
        # 0 before the onset and P(D) after the end of the storm)
        cum = xr.apply_ufunc(lambda t, c: np.interp(t, grid, c),
                             tau, cum_k,
                             input_core_dims=[['time'], ['block']],
                             output_core_dims=[['time']],
                             vectorize=True)
        return cum

    def _check_mass_balance(self, pr_cum: xr.DataArray,
                            pr_depth: xr.DataArray, rain: xr.DataArray,
                            tolerance: float) -> None:
        """
        Warn if the storm does not accumulate the rainfall of the
        rainfall-duration curve at the requested duration.
        """
        total = pr_cum.isel(time=-1, drop=True)
        bias = max(float(abs(total - rain).max()),
                   float(abs(pr_depth.sum('time') - total).max()))
        scale = max(1.0, float(abs(rain).max()))
        if bias > tolerance * scale:
            warnings.warn(f'Mass balance error in storm computation. Max '
                          f'bias: {bias:.3g} mm. Check input parameters.',
                          UserWarning)

    def compute(self,
                target_duration: int | float | ArrayLike,
                onset_time: int | float | ArrayLike = 0,
                tail_duration: float = 0,
                interp_kwargs: dict = None,
                mass_tolerance: float = 1e-6,
                ) -> Type['RainStorm']:
        """
        Trigger computation of design storm for a given storm duration
        and total precipitation.

        Every storm is built from its cumulative curve, which starts at 0 at
        t=0 and accumulates exactly the rainfall of the rainfall-duration
        curve at the requested duration (rain24 for a 24 hr storm).
        Precipitation pulses are the numerical difference of the cumulative
        curve: the value at time t is the rainfall that fell during
        (t - timestep, t]. Because of that, pr_depth and pr are NaN at t=0.

        Args:
            target_duration (float or array_like): Storm duration in hours.
                Can be scalar or broadcastable to rainfall/idf_curve (e.g.,
                spatial grid with same dims). Durations that are not a
                multiple of the timestep end in the middle of a time step.
            onset_time (float or array_like, optional): Time delay in hours for
                storm onset. If scalar, shifts all precipitation uniformly.
                If array_like, allows spatially variable timing. Fractional
                onsets (not multiple of the timestep) are allowed. Default 0.
            tail_duration (float, optional): Additional time in hours to extend
                the time axis after the storm ends. Default is 0.
            interp_kwargs (dict): Extra arguments for time interpolation.
                Defaults to {'method': 'linear'}.
            mass_tolerance (float): Relative tolerance of the mass balance
                check (a warning is raised if exceeded). Defaults to 1e-6.

        Returns:
            Updated class instance with computed storm.
        """
        if interp_kwargs is None:
            interp_kwargs = {'method': 'linear'}
        if tail_duration < 0:
            raise ValueError('tail_duration must be non-negative')
        if self.storm_type == 'instant_intensity':
            raise NotImplementedError(
                f"{self.storm_type} method not yet implemented.")

        xr_duration, xr_onset_time = self._build_inputs(target_duration,
                                                        onset_time)

        # Time axis and elapsed time since the onset of each storm
        storm_end = float((xr_duration + xr_onset_time).max())
        time = self._build_time_axis(storm_end, tail_duration)
        tau = time - xr_onset_time

        # Total storm rainfall from the rainfall-duration curve
        rain = self._evaluate_rdf(xr_duration, **interp_kwargs)

        # Cumulative rainfall [mm]
        if self.storm_type == 'alternating_block':
            pr_cum = self._cum_altblock(tau, xr_duration, **interp_kwargs)
        else:
            safe_duration = xr_duration.where(xr_duration > 0, 1)
            x = (tau / safe_duration).clip(0, 1)
            if self.storm_type == 'triangular':
                r = self.storm_kwargs.get('peak_time_ratio', 0.5)
                if r is None:
                    r = 0.5
                if not 0 < r < 1:
                    raise ValueError('peak_time_ratio must be between 0 and 1 '
                                     '(dimensionless)')
                frac = self._cumfraction_triangular(x, r)
            else:
                frac = self._cumfraction_shyeto(x, **interp_kwargs)
            pr_cum = frac * rain
        pr_cum = pr_cum.transpose('time', ...)
        pr_cum = pr_cum.assign_coords(time=time['time'])

        # Pulses as the numerical difference of the cumulative curve. The
        # value at t is the rainfall during (t - dt, t], undefined at t=0.
        pr_depth = pr_cum.diff('time', label='upper')
        pr_depth = pr_depth.reindex(time=time['time'])
        pr = pr_depth / self.timestep

        self._check_mass_balance(pr_cum, pr_depth, rain, mass_tolerance)

        # Assign names and attributes
        for _da in (pr, pr_cum, pr_depth):
            _da['time'].attrs = {'standard_name': 'time', 'units': 'hr'}

        pr.name, pr.attrs = 'pr', {
            'standard_name': 'precipitation rate', 'units': 'mm/hr'}

        pr_cum.name, pr_cum.attrs = 'pr_cum', {
            'standard_name': 'cumulative precipitation', 'units': 'mm'}

        pr_depth.name, pr_depth.attrs = 'pr_depth', {
            'standard_name': 'precipitation depth', 'units': 'mm'}

        # Update cached class attributes
        self.time = pr.coords['time']
        self.pr = pr
        self.pr_cum = pr_cum
        self.pr_depth = pr_depth
        self.storm_duration = target_duration
        self.storm_onset_time = onset_time
        return self

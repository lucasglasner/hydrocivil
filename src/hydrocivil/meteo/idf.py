"""
Intensity-duration-frequency curves and duration coefficients.
"""

import numpy as np
import warnings
import xarray as xr
from numpy.typing import ArrayLike
from typing import Type

from ..global_vars import DURCOEFS_PGAUGES
from ..utils import obj2xarray, rsquared, series2func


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

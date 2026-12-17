"""
Design storms (synthetic hyetographs).
"""

import copy as pycopy
import numpy as np
import pandas as pd
import warnings
import xarray as xr
from numpy.typing import ArrayLike
from typing import Any, Type

from ..global_vars import SHYETO_DATA
from .idf import IDF
from ..utils import alternating_block_sort, obj2xarray


def _is_scipy_distribution(name: str) -> bool:
    """Check if name is a scipy.stats distribution (imports scipy lazily)."""
    import scipy.stats as st
    return hasattr(st, name)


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

"""
Land cover (LULC) processing of a basin: curve number maps and land cover statistics.
"""

import numpy as np
import pandas as pd
import warnings
import xarray as xr
from typing import Any, Tuple

from .gis.raster import raster_counts
from .loss.model import InfiltrationModel
from .loss.scs import SCS_EffectiveRainfall, SCS_EquivalentCurveNumber, cn_correction


class LandSurface:
    """
    A class for processing and analyzing Land Surface datasets for hydrological
    analysis.
    """

    def __init__(self, lulc: xr.Dataset | xr.DataArray):
        """
        Initializes the LandSurface class with a given land dataset.

        Args:
            lulc (xr.DataArray | xr.Dataset):
                A 2D xarray.DataArray or xr.Dataset representing the digital
                surface land cover properties. Might be a single 2D raster or
                multiple rasters in a dataset.
        """
        if isinstance(lulc, xr.DataArray):
            lulc = lulc.to_dataset(name=lulc.name)
        for var in lulc.variables:
            lulc[var] = lulc[var].squeeze().copy()
            # lulc[var] = lulc[var].where(lulc[var] != -9999)
        self.lulc = lulc

    def _process_lulc(self, **kwargs):
        """
        Process the land use/land cover (LULC) data to compute area
        distributions and other relevant statistics.
        """
        if 'cn' in self.lulc.variables:
            # The input 'cn' raster is taken as the normal condition (AMC II)
            # and kept as 'cn2'. 'cn' is always rebuilt from 'cn2', so
            # processing the land cover more than once does not apply the
            # antecedent moisture correction twice.
            if 'cn2' not in self.lulc.variables:
                self.lulc['cn2'] = self.lulc['cn'].copy()
            if 'cn1' not in self.lulc.variables:
                self.lulc['cn1'] = cn_correction(self.lulc['cn2'], amc='I')
            if 'cn3' not in self.lulc.variables:
                self.lulc['cn3'] = cn_correction(self.lulc['cn2'], amc='III')
            amc = kwargs.get('amc', getattr(self, 'amc', 'II'))
            self.lulc['cn'] = cn_correction(self.lulc['cn2'], amc=amc)

        # LULC derived params
        counts, averages = [], []
        for var in self.lulc.data_vars:
            var = self.lulc[var]
            counts.append(raster_counts(var, output_type=1))
            try:
                averages.append(var.mean().item())
            except Exception as e:
                averages.append(np.nan)
                warnings.warn(f'Runtime Exception: {e}')
        self.lulc_counts = pd.concat(counts, keys=self.lulc.data_vars)
        self.lulc_counts = self.lulc_counts.stack().unstack(1).T
        self.lulc_params = pd.Series(averages, index=self.lulc.data_vars)

    def get_equivalent_curvenumber(self,
                                   pr_range: Tuple[float, float] = (1., 1000.),
                                   **kwargs: Any) -> pd.Series:
        """
        Calculate the dependence of the watershed curve number on precipitation
        due to land cover heterogeneities.

        This routine computes the equivalent curve number for a heterogeneous
        basin as a function of precipitation. It takes into account the
        distribution of curve numbers within the basin and the corresponding
        effective rainfall for a range of precipitation values.

        Args:
            pr_range (tuple): Minimum and maximum possible precipitation (mm).
            **kwargs: Additional keyword arguments to pass to the
                SCS_EffectiveRainfall and SCS_EquivalentCurveNumber routine.

        Returns:
            pd.Series: A pandas Series representing the equivalent curve number
                as a function of precipitation, where the index corresponds to
                precipitation values and the values represent the equivalent
                curve number.
        """
        if 'cn' not in self.lulc.variables:
            raise ValueError(
                "Curve number ('cn') variable not found in LULC dataset.")
        # Precipitation range
        pr = np.linspace(pr_range[0], pr_range[1], 1000)
        pr = np.expand_dims(pr, axis=-1)

        # Curve number counts
        cn_counts = raster_counts(self.lulc.cn)
        weights = cn_counts['fraction'].values
        cn_values = cn_counts['class'].values
        cn_values = np.expand_dims(cn_values, axis=-1)

        # Broadcast curve number and pr arrays
        broad = np.broadcast_arrays(cn_values, pr.T)

        # Get effective precipitation
        pr_eff = SCS_EffectiveRainfall(pr=broad[1], cn=broad[0], **kwargs)
        pr_eff = (pr_eff.T * weights).sum(axis=-1)

        # Compute equivalent curve number for hetergeneous basin
        curve = SCS_EquivalentCurveNumber(pr[:, 0], pr_eff, **kwargs)
        curve = pd.Series(curve, index=pr[:, 0])
        curve = curve.sort_index()
        return curve

    def infiltrate(self, pr: xr.DataArray, method: str,
                   **kwargs: Any) -> Tuple[xr.DataArray, xr.DataArray]:
        """
        Compute infiltration losses and effective precipitation for a given
        rainfall rate time series.

        Args:
            pr (xr.DataArray): Precipitation rate [mm/hr] with a 'time'
                dimension.
            method (str): Infiltration method to use.
                Options: 'SCS', 'Horton', 'Philip', 'GreenAmpt'.
            **kwargs: Method-specific parameter overrides (e.g. cn=75 for
                SCS). Any parameter not recognised by the method is forwarded
                to xr.apply_ufunc inside InfiltrationModel.

        Raises:
            ValueError: If required parameters for the chosen method are
                missing from both lulc_params and kwargs.

        Returns:
            Tuple[xr.DataArray, xr.DataArray]: Tuple containing effective
                precipitation and infiltration losses.
        """
        # Pull matching params from lulc_params as defaults
        lulc_based = {}
        if hasattr(self, 'lulc_params'):
            required = InfiltrationModel._REQUIRED_PARAMS.get(method, set())
            for p in required:
                if p in self.lulc_params.index and p not in kwargs:
                    lulc_based[p] = self.lulc_params[p]

        model = InfiltrationModel(method=method, **lulc_based, **kwargs)
        model.infiltrate(pr)
        return model.pr_eff, model.infr

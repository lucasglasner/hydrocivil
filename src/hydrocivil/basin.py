"""
 Author: Lucas Glasner (lgvivanco96@gmail.com)
 Create Time: 2024-08-05 11:11:38
 Modified by: Lucas Glasner,
 Modified time: 2024-08-05 11:11:43
 Description: Main watershed class
 Dependencies:
"""


import warnings
from copy import deepcopy

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import xarray as xr
import rioxarray  # noqa: F401  (registers the .rio accessor)

from typing import Any, Type, Tuple
from osgeo import gdal
from scipy.interpolate import interp1d

from .gis.raster import polygonize, rasterize, process_gdaldem
from .gis.raster import sharegrids, raster_distribution, raster_cross_section
from .gis.vector import clip_vector
from .gis.rivers import get_main_river
from .geomorphology import basin_outlet, terrain_exposure
from .global_vars import GDAL_EXCEPTIONS
from .landcover import LandSurface
from .graphical import add_colorbar, centergraph2polygon

# Units and description of the basin parameters (geoparams variables)
PARAMETER_INFO = {
    'EPSG': ('-', 'EPSG code of the basin coordinate reference system'),
    'area': ('km2', 'drainage area'),
    'outlet_x': ('m', 'outlet x coordinate'),
    'outlet_y': ('m', 'outlet y coordinate'),
    'centroid_x': ('m', 'centroid x coordinate'),
    'centroid_y': ('m', 'centroid y coordinate'),
    'perimeter': ('km', 'basin perimeter'),
    'gravelius_compactness': ('-', 'Gravelius compactness coefficient'),
    'out2centroidlen': ('km', 'distance from the outlet to the centroid'),
    'hmin': ('m', 'minimum elevation'),
    'hmax': ('m', 'maximum elevation'),
    'hmean': ('m', 'mean elevation'),
    'deltaH': ('m', 'elevation range (hmax - hmin)'),
    'deltaHm': ('m', 'mean elevation above the outlet (hmean - hmin)'),
    'meanslope': ('m/m', 'mean terrain slope'),
    'mriverlen': ('km', 'main river length'),
    'mriverslope': ('m/m', 'main river mean slope'),
    'drainage_density': ('km/km2', 'drainage density'),
    'cn': ('-', 'mean curve number, normal moisture (AMC II)'),
    'cn1': ('-', 'mean curve number, dry conditions (AMC I)'),
    'cn3': ('-', 'mean curve number, wet conditions (AMC III)'),
}


def _empty_params(fid) -> xr.Dataset:
    return xr.Dataset(coords={'basin': [fid]})


def concat_params(basins: list) -> xr.Dataset:
    """
    Parameters of several basins in one xr.Dataset along 'basin'.

    Args:
        basins (list): RiverBasin objects with computed parameters.
    """
    return xr.concat([b.geoparams for b in basins], dim='basin',
                     join='outer', combine_attrs='drop_conflicts')


if GDAL_EXCEPTIONS:
    gdal.UseExceptions()
else:
    gdal.DontUseExceptions()
# ---------------------------------------------------------------------------- #


class Terrain:
    """
    A class for processing and storing a Digital Elevation Model (DEM) for
    hydrological analysis.
    """

    def __init__(self, dem: xr.DataArray | xr.Dataset, **kwargs):
        """
        Initializes the Terrain class with a given Digital Elevation Model.

        Args:
            dem (xr.DataArray | xr.Dataset): A 2D xr.DataArray representing
                the digital elevation model (DEM). If input is an xr.Dataset
                it should contain a single 2D DataArray with the name
                'elevation'.
        """
        self.dem = dem.squeeze().copy()                      # Store DEM
        if isinstance(self.dem, xr.DataArray):
            self.dem = self.dem.to_dataset(name='elevation')
        # Set nodata value for all variables in the dataset
        for var in self.dem.data_vars:
            self.dem[var] = self.dem[var].rio.write_nodata(np.nan)
        self.mask_raster = ~self.dem['elevation'].isnull()  # No data mask
        self.mask_raster.name = 'mask'
        self.totalcells = self.mask_raster.sum().item()  # Total valid cells
        self.rivers = None

    def _get_dem_resolution(self) -> float:
        """
        Compute digital elevation model resolution
        Returns:
            (float, float): raster resolution in the x-y directions
        """
        dx, dy = self.dem.rio.resolution()
        return abs(dx), abs(dy)

    def _process_terrain(self, **kwargs):
        """
        Processes the Digital Elevation Model (DEM) for slope, aspect and
        multidirectional hillshade. Save everything in the dem dataset.

        Args:
            **kwargs are common arguments for gdaldem slope, aspect and
            hillshade computation.
        """
        c1 = 'slope' not in self.dem.variables
        c2 = 'aspect' not in self.dem.variables
        c3 = 'hillshade' not in self.dem.variables
        if c1 or c2 or c3:
            slope = process_gdaldem(self.dem.elevation, 'slope',
                                    slopeFormat='percent', **kwargs)
            aspect = process_gdaldem(self.dem.elevation, 'aspect',
                                     zeroForFlat=True, **kwargs)
            hs = process_gdaldem(self.dem.elevation, 'hillshade',
                                 multiDirectional=True, **kwargs)
            self.dem = xr.merge([self.dem.elevation, slope / 100, aspect, hs])
        self.dem.attrs = {'standard_name': 'terrain model'}
        self.expdist = self.get_exposure_distribution()
        self.hypsometric_curve = self.get_hypsometric_curve()

        # Height-derived parameters
        params = pd.Series()
        params['hmin'] = self.dem.elevation.min().item()
        params['hmax'] = self.dem.elevation.max().item()
        params['hmean'] = self.dem.elevation.mean().item()
        params['deltaH'] = params['hmax']-params['hmin']
        params['deltaHm'] = params['hmean']-params['hmin']
        params['meanslope'] = self.dem.slope.mean().item()
        self.dem_params = params.copy()

    def _process_flow(self,
                      return_streams: bool = False,
                      carve_dist: float = 0,
                      flow_method: str = 'd8',
                      facc_threshold: float = 1e5,
                      **kwargs):
        """
        Hydrological preprocessing of the DEM with whitebox_workflows:
        depressionless DEM ('elevation_nodeps'), depression depth
        ('sink_depth'), flow direction
        ('fdir') and flow accumulation ('facc', catchment area in m2) are
        added to the dem dataset. Optionally the stream network is extracted
        and stored in self.rivers.

        Args:
            return_streams (bool, optional): Whether to extract the stream
                network. Defaults to False.
            carve_dist (float, optional): Maximum breaching distance in cells
                (0 = fill only). Defaults to 0.
            flow_method (str, optional): Flow routing algorithm. Options:
                'd8', 'rho8', 'dinf', 'fd8', 'mdinf', 'quinn1995', 'qin2007'.
                Defaults to 'd8'.
            facc_threshold (float, optional): Minimum catchment area (m2) of
                a stream cell. Defaults to 1e5.
            **kwargs: Additional keyword arguments for
                hydrocivil.gis.wbw.wbDEMpreprocess (fill_kws, breach_kws).
        """
        from .gis.wbw import wbDEMpreprocess
        rasters, rivers = wbDEMpreprocess(self.dem.elevation,
                                          return_streams=return_streams,
                                          carve_dist=carve_dist,
                                          flow_method=flow_method,
                                          facc_threshold=facc_threshold,
                                          **kwargs)
        keep = [v for v in ('elevation', 'slope', 'aspect', 'hillshade')
                if v in self.dem.data_vars]
        self.dem = xr.merge([self.dem[keep], rasters])
        if rivers is not None:
            self.rivers = rivers

    def get_exposure_distribution(self, **kwargs) -> pd.Series:
        """
        Based on aspect values calculates the percentage of the raster area that
        faces each of the eight cardinal and intercardinal directions (N, S, E,
        W, NE, SE, SW, NW).

        Args:
            **kwargs:
                direction_ranges: A dictionary mapping direction labels to
                            tuples defining angular ranges in degrees. Defaults
                            to standard 8-direction bins.
                Additional arguments for pandas.Series constructor

        Returns:
            pd.Series: Exposure distribution.
        """
        if 'aspect' not in self.dem.variables:
            raise RuntimeError('Aspect raster not found in DEM dataset. \
                                Please run the terrain preprocessing method \
                                first.')
        return terrain_exposure(self.dem.aspect, **kwargs)

    def get_hypsometric_curve(self, bins: str | int | float = 'auto',
                              **kwargs: Any) -> pd.Series:
        """
        Compute the hypsometric curve of the digital elevation model. The
        hypsometric curve represents the distribution of elevation within the
        basin, expressed as the fraction of the total area that lies below a
        given elevation. (Basically is the empirical cumulative distribution
        function)

        Args:
            bins (str|int|float, optional): The method or number of
                bins to use for the elevation distribution. Default is 'auto'.
            **kwargs (Any): Additional keyword arguments to pass to the
                raster_distribution function.

        Returns:
            pandas.Series: A pandas Series representing the hypsometric curve,
                where the index corresponds to elevation bins and the values
                represent the cumulative fraction of the area below each
                elevation.
        """
        curve = raster_distribution(self.dem.elevation, bins=bins, **kwargs)
        return curve.cumsum().drop_duplicates()

    def area_below_height(self, height: int | float, **kwargs: Any
                          ) -> float:
        """
        With the hypsometric curve compute the fraction of area below
        a certain height.

        Args:
            height (int|float): elevation value
            **kwargs (Any): Additional keyword arguments to pass to the
                raster_distribution function.

        Returns:
            (float): fraction of area below given elevation
        """
        if len(self.hypsometric_curve) == 0:
            warnings.warn('Computing hypsometric curve ...')
            self.hypsometric_curve = self.get_hypsometric_curve(**kwargs)
        curve = self.hypsometric_curve
        if height < curve.index.min():
            return 0
        if height > curve.index.max():
            return 1
        interp_func = interp1d(curve.index.values, curve.values)
        return interp_func(height).item()


class RiverBasin(Terrain, LandSurface):
    """
    The RiverBasin class represents a hydrological basin and provides methods
    to compute various geomorphological, hydrological, and terrain properties.
    It integrates geographical data, digital elevation models (DEM), river
    networks, and land cover rasters to derive comprehensive watershed
    characteristics.
    """

    def __init__(self, basin: gpd.GeoSeries | gpd.GeoDataFrame,
                 dem: xr.DataArray | xr.Dataset,
                 lulc: xr.DataArray | xr.Dataset = None,
                 fid: str | int | float = None,
                 rivers: gpd.GeoSeries | gpd.GeoDataFrame = gpd.GeoDataFrame(),
                 match_kwargs: dict = None,
                 **kwargs) -> None:
        """
        Initialize RiverBasin with at least a basin polygon and a DEM.
        Optionally LULC rasters and river lines can be provided.

        Args:
            basin (gpd.GeoSeries | gpd.GeoDataFrame): Watershed polygon.
            dem (xr.DataArray | xr.Dataset): Digital elevation model.
            lulc (xr.DataArray | xr.Dataset, optional): Land cover properties
                as a 2D xarray.DataArray or xr.Dataset. Defaults to None.
            fid (str | int | float, optional): Feature ID for the basin.
                Defaults to None (generates a random ID).
            rivers (gpd.GeoSeries | gpd.GeoDataFrame, optional): River network
                segments. Defaults to empty GeoDataFrame.
            match_kwargs (dict, optional): Extra arguments for grid matching.
            **kwargs: Additional keyword arguments.

        The basin is characterized with compute_params(). Hydrological
        methods are attached afterwards (as in HEC-HMS) and run with run():

            basin.loss = hydrocivil.loss.SCS(amc='III')
            basin.transform = hydrocivil.transform.SCS()
            basin.baseflow = hydrocivil.baseflow.Constant(1.5)  # optional
            results = basin.run(storm)
        """
        if 'amc' in kwargs:
            raise TypeError('RiverBasin(amc=...) was removed in hydrocivil '
                            '2.0: the antecedent moisture condition belongs '
                            "to the loss method, e.g. loss.SCS(amc='III')")
        # Init basin feature ID
        if fid is not None:
            self.fid = fid
        else:
            self.fid = 'Basin_'+f'{np.random.randint(1e6)}'.zfill(6)

        # Init parent constructor
        Terrain.__init__(self, dem=dem, **kwargs)
        if lulc is not None:
            LandSurface.__init__(self, lulc=lulc)

            # Match grids
            self._matchgrids(**(match_kwargs or {}))
        else:
            self.lulc = None

        # Init vector data
        self.basin = basin.copy()                   # Basin polygon
        self.mask_vector = basin.copy()             # Drainage area mask
        self.rivers = deepcopy(rivers)              # Drainage network

        # Init empty attributes
        self.main_river = gpd.GeoDataFrame()
        self.dem_params = pd.DataFrame([], index=[self.fid])
        self.lulc_params = pd.DataFrame([], index=[self.fid])
        self.flow_params = pd.DataFrame([], index=[self.fid])
        self.geoparams = _empty_params(self.fid)

        # Hydrological methods (see run)
        self._loss = None
        self._transform = None
        self._baseflow = None

    # ------------------------- hydrological methods ------------------------- #
    @property
    def loss(self):
        """Loss method (hydrocivil.loss.*), e.g. loss.SCS(amc='II')."""
        return self._loss

    @loss.setter
    def loss(self, method):
        from .loss.base import LossMethod
        if method is not None and not isinstance(method, LossMethod):
            raise TypeError('basin.loss must be a hydrocivil.loss method, '
                            f'got {type(method).__name__}')
        self._loss = method

    @property
    def transform(self):
        """Transform method (hydrocivil.transform.*), e.g. SCS()."""
        return self._transform

    @transform.setter
    def transform(self, method):
        from .transform.base import TransformMethod
        if method is not None and not isinstance(method, TransformMethod):
            raise TypeError('basin.transform must be a hydrocivil.transform '
                            f'method, got {type(method).__name__}')
        self._transform = method

    @property
    def baseflow(self):
        """Baseflow method (hydrocivil.baseflow.*). None means no baseflow."""
        return self._baseflow

    @baseflow.setter
    def baseflow(self, method):
        from .baseflow import BaseflowMethod
        if method is not None and not isinstance(method, BaseflowMethod):
            raise TypeError('basin.baseflow must be a hydrocivil.baseflow '
                            f'method, got {type(method).__name__}')
        self._baseflow = method

    def get_parameter(self, name: str) -> Any:
        """
        Value of a basin parameter.

        Raises:
            KeyError: If the parameter is not available.
        """
        if name not in self.geoparams.data_vars:
            raise KeyError(f"Basin parameter '{name}' not available. Run "
                           'compute_params() or set it with set_parameter().')
        value = self.geoparams[name].item()
        if pd.isna(value):
            raise KeyError(f"Basin parameter '{name}' is undefined (NaN)")
        return value

    def parameters(self) -> pd.Series:
        """Basin parameters as a pandas Series (name -> value)."""
        values = {k: self.geoparams[k].item()
                  for k in self.geoparams.data_vars}
        return pd.Series(values, name=self.fid, dtype=float)

    def params_table(self) -> pd.DataFrame:
        """
        Basin parameters as a table with their units and description, e.g.
        for reports or Excel files.
        """
        table = self.parameters().to_frame()
        table['units'] = [self.geoparams[k].attrs.get('units', '')
                          for k in table.index]
        table['description'] = [self.geoparams[k].attrs.get('long_name', '')
                                for k in table.index]
        return table

    def copy(self) -> Type['RiverBasin']:
        """
        Create a deep copy of the class itself
        """
        return deepcopy(self)

    def _matchgrids(self, **kwargs):
        """
        Ensures that the land use/land cover (LULC) raster grid matches the
        digital elevation model (DEM) grid. If the grids do not share the same
        spatial properties, the LULC raster is reprojected to match the DEM
        using rasterio's `reproject_match` method. Additional reprojection
        parameters can be passed via keyword arguments, however by default the
        algorithm uses nearest neighbor resampling.

        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments to pass to the `reproject_match`
            function.
        """
        nlulc = []
        for var in self.lulc.data_vars:
            if sharegrids(self.dem.elevation, self.lulc[var]):
                nlulc.append(self.lulc[var])
            else:
                nvar = self.lulc[var].rio.reproject_match(self.dem.elevation,
                                                          **kwargs)
                nlulc.append(nvar)
        self.lulc = xr.merge(nlulc)

    def set_parameter(self, index: str | list, data: Any | list,
                      units: str = None) -> Type['RiverBasin']:
        """
        Add or overwrite basin parameters (geoparams variables along the
        'basin' dimension).

        Args:
            index (str | list): parameter name(s).
            data (Any | list): parameter value(s).
            units (str, optional): Units of a new parameter. Known parameters
                (PARAMETER_INFO) get their units and description
                automatically.
        """
        if np.isscalar(index):
            index, data = [index], [data]
        for name, value in zip(index, data):
            info = PARAMETER_INFO.get(name, (units or '', ''))
            attrs = {'units': units or info[0]}
            if info[1]:
                attrs['long_name'] = info[1]
            self.geoparams[name] = xr.DataArray([value], dims='basin',
                                                attrs=attrs)
        return self

    def _get_basinoutlet(self) -> Tuple[float, float]:
        """
        This function computes the basin outlet point defined as the
        point of minimum elevation along the basin boundary.

        Returns:
            outlet_y, outlet_x (tuple): Tuple with defined outlet y and x
                coordinates.
        """
        outlet = basin_outlet(self.basin, self.dem.elevation)
        self.basin['outlet_x'] = outlet.x
        self.basin['outlet_y'] = outlet.y
        return (outlet.y, outlet.x)

    def _process_geography(self, perimeter_resolution: float = None
                           ) -> pd.DataFrame:
        """
        With the basin polygon this function computes the "geographical" or
        vector properties of the basin (i.e centroid coordinates, area,
        perimeter and outlet to centroid length.)

        Args:
            perimeter_resolution (float, optional): Tolerance (in CRS units)
                used to simplify the basin boundary before measuring the
                perimeter. Defaults to sqrt(area) / 50.
        """
        c1 = ('outlet_x' in self.basin.columns)
        c2 = ('outlet_y' in self.basin.columns)
        if not (c1 and c2):
            oy, ox = self._get_basinoutlet()
        else:
            oy, ox = self.basin.outlet_y.item(), self.basin.outlet_x.item()

        # General parameters
        area = self.basin.area.item()
        if perimeter_resolution is None:
            perimeter_resolution = area ** 0.5 / 50
        perimeter = self.basin.boundary.simplify(
            perimeter_resolution).length.item()
        eqperimeter = 2 * np.sqrt(area * np.pi)
        self.set_parameter('EPSG', self.basin.crs.to_epsg())
        self.set_parameter('area', area/1e6)
        self.set_parameter('outlet_x', ox)
        self.set_parameter('outlet_y', oy)
        self.set_parameter('centroid_x', self.basin.centroid.x.item())
        self.set_parameter('centroid_y', self.basin.centroid.y.item())
        self.set_parameter('perimeter', perimeter / 1e3)
        self.set_parameter('gravelius_compactness', perimeter / eqperimeter)

        # Outlet to centroid
        outlet = Point(self.basin.outlet_x.item(), self.basin.outlet_y.item())
        out2cen = self.basin.centroid.distance(outlet)
        self.set_parameter('out2centroidlen', out2cen.item() / 1e3)

    def _process_terrain(self, **kwargs):
        """
        Processes the Digital Elevation Model (DEM) for slope, aspect and
        multidirectional hillshade. Save everything in the dem dataset.
        Compute general statistics from the DEM and save them in the parameters
        table. 

        Args:
            **kwargs are common arguments for gdaldem slope, aspect and
            hillshade computation.
        """
        super()._process_terrain(**kwargs)
        self.set_parameter(self.dem_params.index.to_list(),
                           self.dem_params.to_list())

    def _process_lulc(self, **kwargs):
        """
        Process the land use/land cover (LULC) data to compute area
        distributions and other relevant statistics. Save average land class
        values in the parameters table. 
        """
        if self.lulc is not None:
            super()._process_lulc(**kwargs)
            self.set_parameter(self.lulc_params.index.to_list(),
                               self.lulc_params.to_list())

    def _process_flow(self, preprocess_rivers: bool = False,
                      carve_dist: float = 0, flow_method: str = 'd8',
                      facc_threshold: float = 1e5,
                      **kwargs):
        """
        Compute river network properties
        Args:
            preprocess_rivers (bool, optional): Whether to compute
                river network from given DEM. Requires whitebox_workflows
                package. Defaults to False.
            **kwargs: Additional arguments for the river network preprocessing
                function.
        """
        # Flow derived params
        if preprocess_rivers:
            super()._process_flow(return_streams=True,
                                  carve_dist=carve_dist,
                                  flow_method=flow_method,
                                  facc_threshold=facc_threshold,
                                  **kwargs)

        if self.rivers is None or self.rivers.empty:
            warnings.warn('No river network found. Please provide a river '
                          'network or set preprocess_rivers=True to compute '
                          'it from the DEM.')
            return

        # Main river: longest flow path through the network to the outlet.
        # For a DEM derived network the outlet is the cell with the largest
        # flow accumulation, where the network actually drains.
        if preprocess_rivers:
            facc = self.dem.facc.where(self.dem.elevation.notnull())
            imax = np.unravel_index(int(facc.fillna(-1).argmax()),
                                    facc.shape)
            outlet = Point(facc.x.values[imax[1]], facc.y.values[imax[0]])
        else:
            outlet = Point(self.get_parameter('outlet_x'),
                           self.get_parameter('outlet_y'))
        mainriver = get_main_river(self.rivers, outlet=outlet)
        self.main_river = mainriver

        # Main river stats
        mriverlen = self.main_river.length.sum()/1e3
        if mriverlen.item() != 0:
            mriverlen = mriverlen.item()
            mriverslope = raster_cross_section(self.dem.slope, mainriver)
            mriverslope = mriverslope.mean().item()
        else:
            mriverlen = np.nan
            mriverslope = np.nan

        cumlen = self.rivers.length.sum() / 1e3
        area = self.get_parameter('area')
        self.flow_params = pd.Series([], dtype=float)
        self.flow_params['mriverslope'] = mriverslope
        self.flow_params['mriverlen'] = mriverlen
        self.flow_params['drainage_density'] = cumlen/area
        self.set_parameter(self.flow_params.index.to_list(),
                           self.flow_params.to_list())

    def compute_params(self, preprocess_rivers=False,
                       geography_kwargs: dict = {},
                       terrain_kwargs: dict = {},
                       lulc_kwargs: dict = {},
                       flow_kwargs: dict = {}) -> pd.DataFrame:
        """
        Compute basin geomorphological properties:

            1) Geographical properties: centroid coordinates, area, etc.
               See self._process_geography.
            2) Land cover properties: average land cover class values and
               percentage of area belonging to each class.
               See LULC._process_lulc.
            3) Terrain properties: DEM-derived properties like minimum,
               maximum, or mean height, etc.
               See Terrain._process_terrain.
            4) Flow derived properties: Main river length using graph theory,
               drainage density, and shape factor.
               See src.geomorphology.get_main_river.

        Args:
            terrain_kwargs (dict, optional): Additional arguments for the terrain
                preprocessing function. Defaults to {}.
            geography_kwargs (dict, optional): Additional arguments for the
                geography preprocessing routine. Defaults to {}.
            lulc_kwargs (dict, optional): Additional arguments for the land
                cover preprocessing routine. Defaults to {}.
            flow_kwargs (dict, optional): Additional arguments for the
                main river finding routine. Defaults to {}.
        """
        self.geoparams = _empty_params(self.fid)

        # Geographical parameters
        self._process_geography(**geography_kwargs)
        # Update terrain properties
        self._process_terrain(**terrain_kwargs)
        # Flow derived params
        self._process_flow(preprocess_rivers=preprocess_rivers, **flow_kwargs)
        # Update land cover properties
        self._process_lulc(**lulc_kwargs)

    def clip(self, poly_mask: gpd.GeoSeries | gpd.GeoDataFrame,
             hard: bool = False, **kwargs: Any):
        """
        Clips the watershed data to a specified polygonal mask and returns a
        new RiverBasin object with updated geomorphometric parameters.

        Args:
            poly_mask (gpd.GeoSeries | gpd.GeoDataFrame): The polygon mask
                defining the clipping boundary. Must share the same coordinate
                reference system (CRS) as the watershed data.
            hard (bool, optional): If True, updates the current instance with
                the new clipped data. If False, only updates the geoparams.
                Defaults to False. 
            **kwargs (Any): Additional keyword arguments for compute_params().
        """
        poly_mask = poly_mask.dissolve()
        self.mask_vector = clip_vector(self.basin, poly_mask)
        self.mask_raster = rasterize(self.mask_vector, self.dem.elevation)

        basin_kwargs = {
            'fid': self.fid,
            'basin': self.mask_vector,
            'dem': self.dem.where(self.mask_raster),
        }
        if self.lulc is not None:
            basin_kwargs['lulc'] = self.lulc.where(self.mask_raster)
        if self.rivers is not None and not self.rivers.empty:
            nrivers = clip_vector(self.rivers, self.mask_vector)
            nrivers = nrivers[nrivers.geometry.geom_type.isin(
                ['LineString', 'MultiLineString'])]
            basin_kwargs['rivers'] = nrivers
        nwshed = RiverBasin(**basin_kwargs)
        nwshed.loss, nwshed.transform = self.loss, self.transform
        nwshed.baseflow = self.baseflow
        nwshed.compute_params(**kwargs)
        if hard:
            self.__dict__.update(nwshed.__dict__)
        else:
            self.geoparams = nwshed.geoparams.copy()
        del nwshed

    def update_snowlimit(self, snowlimit: int | float,
                         clean_perc: float = 0.1,
                         polygonize_kwargs: dict = {},
                         **kwargs: Any):
        """
        Updates the RiverBasin object to represent only the pluvial (rain-fed)
        portion of the watershed below a specified snow limit elevation.

        Args:
            snowlimit (int|float): Elevation threshold (in the same units as
            the DEM) that defines the rain/snow transition zone.
            clean_perc (float): Minimum polygon area (as a percentage of the
                total basin area) to be included in the target zone. Defaults
                to 0.1%.
            polygonize_kwargs (dict, optional): Additional keyword arguments
            passed to the polygonize function. Defaults to {}.
            **kwargs: Additional keyword arguments passed to the clip method.

        Raises:
            TypeError: If the snowlimit argument is not numeric.

        Returns:
            RiverBasin: The updated RiverBasin object containing only the
            pluvial portion of the original watershed below the snow limit.
        """
        if not isinstance(snowlimit, (int, float)):
            raise TypeError("snowlimit must be numeric")
        min_elev = self.dem.elevation.min().item()
        max_elev = self.dem.elevation.max().item()
        if snowlimit < min_elev:
            warnings.warn(f"snowlimit: {snowlimit} below hmin: {min_elev}")
            self.geoparams = xr.zeros_like(self.geoparams)
            self.mask_raster = xr.DataArray(np.full(self.mask_raster.shape,
                                                    False),
                                            dims=self.mask_raster.dims,
                                            coords=self.mask_raster.coords)
            self.mask_vector = gpd.GeoDataFrame()
        elif snowlimit > max_elev:
            warnings.warn(f"snowlimit: {snowlimit} above hmax: {max_elev}")
            self.compute_params(**kwargs)
            self.mask_vector = self.basin
            self.mask_raster = ~self.dem.elevation.isnull()
        else:
            # Create pluvial area mask
            nshp = polygonize(self.dem.elevation <= snowlimit,
                              **polygonize_kwargs)
            # Filter out polygons with less than X% of the basin total area
            valid_areas = nshp.area * 100 / self.basin.area.item() > clean_perc
            nshp = nshp[valid_areas]
            # Clip and save
            self.clip(nshp, **kwargs)

    def run(self, storm: Any) -> xr.Dataset:
        """
        Run the basin model (loss -> transform -> baseflow) for a storm.

        Args:
            storm (RainStorm | xr.DataArray): Computed design storm, or a
                precipitation rate (mm/hr) with a regular 'time' dimension in
                hours starting at the storm onset (value NaN or 0 at t=0).
                Extra dimensions (e.g. durations, return periods) are kept.

        Returns:
            xr.Dataset: On the hydrograph time axis (longer than the storm):
                pr, loss, pr_eff (mm/hr), q_direct, q_base, q (m3/s).
                Attributes record the basin and the methods used.
        """
        if self.loss is None or self.transform is None:
            raise RuntimeError(
                'Set the basin methods before run(), e.g. '
                'basin.loss = hydrocivil.loss.SCS(); '
                'basin.transform = hydrocivil.transform.SCS()')
        pr = getattr(storm, 'pr', storm)
        if not isinstance(pr, xr.DataArray):
            raise TypeError('storm must be a computed RainStorm or an '
                            'xr.DataArray of precipitation rate (mm/hr)')
        pr = pr.copy()
        pr.attrs.setdefault('units', 'mm/hr')

        pr_eff, loss = self.loss.compute(pr, basin=self)
        q_direct = self.transform.compute(pr_eff, basin=self)
        time = q_direct['time']

        def extend(da):
            # after the storm the rates are zero (t=0 stays undefined)
            da = da.reindex(time=time)
            return da.where(time <= pr['time'].max(), 0.0)

        if self.baseflow is None:
            from .baseflow import Constant
            q_base = Constant(0).compute(time, basin=self)
        else:
            q_base = self.baseflow.compute(time, basin=self)
        q = (q_direct + q_base).rename('q')
        q.attrs = {'standard_name': 'streamflow', 'units': 'm3/s'}

        out = xr.Dataset({'pr': extend(pr), 'loss': extend(loss),
                          'pr_eff': extend(pr_eff), 'q_direct': q_direct,
                          'q_base': q_base, 'q': q})
        out = out.transpose('time', ...)
        out['pr'].attrs = {'standard_name': 'precipitation rate',
                           'units': 'mm/hr'}
        out['time'].attrs = {'standard_name': 'time', 'units': 'hr'}
        out.attrs = {'basin': str(self.fid),
                     'loss': repr(self.loss),
                     'transform': repr(self.transform),
                     'baseflow': repr(self.baseflow)}
        return out

    def plot(self, show_rivers=False, show_mriver=True,
             figsize=(8, 8), cbar_kwargs={'label': 'Elevation (m)'},
             dem_kwargs={'cmap': 'gist_earth'}):
        """
        Plot a map of the basin showing the DEM, basin boundary, outlet,
        main river, river network, and optionally a mask (e.g. snow area).

        Args:
            show_rivers (bool, optional): If True, plot all river segments.
                Defaults to False.
            show_mriver (bool, optional): If True, plot the main river.
                Defaults to True.
            figsize (tuple, optional): Figure size. Defaults to (8, 8).
            cbar_kwargs (dict, optional): Colorbar keyword arguments.
                Defaults to {'label':'Elevation (m)'}.
            dem_kwargs (dict, optional): Additional kwargs for DEM plotting.
                Defaults to {}.

        Returns:
            tuple: (fig, ax, cbar) - Matplotlib figure, axis, and colorbar.
        """
        if 'area' not in self.geoparams.data_vars:
            raise RuntimeError('Geoparams are required for plotting. '
                               'Run compute_params() with a valid river network first or '
                               'provide river parameters manually in geoparams attribute.')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=figsize)
        self.basin.boundary.plot(ax=ax, edgecolor='k', zorder=2)
        ax.scatter(self.basin['outlet_x'], self.basin['outlet_y'],
                   label='Outlet', zorder=3, ec='k', color='tab:red')
        m = self.dem['elevation'].plot.imshow(ax=ax, zorder=0,
                                              add_colorbar=False, **dem_kwargs)
        cbar = add_colorbar(m, fig, ax, **cbar_kwargs)
        self.dem['hillshade'].plot.imshow(ax=ax, zorder=1, cmap='gray',
                                          alpha=0.2, add_colorbar=False)
        self.dem['elevation'].plot.contour(ax=ax, zorder=1, colors='k',
                                           linewidths=0.5, alpha=0.5,
                                           levels=cbar.get_ticks())
        if self.totalcells != self.mask_raster.sum().item():
            mask = self.mask_raster
            nanmask = self.dem.elevation.isnull()
            mask.where(~nanmask).where(~mask).plot.contourf(
                ax=ax, zorder=3, colors='none', alpha=0.4, add_colorbar=False,
                hatches='XXX')
            ax.plot([], [], label='Snowy Area', color='k')

        if len(self.main_river) > 0 and show_mriver:
            self.main_river.plot(ax=ax, label='Main River', zorder=2,
                                 color='tab:red')

        if len(self.rivers) > 0 and show_rivers:
            self.rivers.plot(ax=ax, label='Rivers', zorder=2,
                             color='tab:red', alpha=0.5)

        title = f'{self.fid} - A = {self.get_parameter("area"):.2f} km²'
        ax.set_title(title, weight='bold')
        centergraph2polygon(self.basin, ax)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlabel(''), ax.set_ylabel('')
        ax.legend()
        return fig, ax, cbar

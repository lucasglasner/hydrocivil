"""
Bridge between hydrocivil (xarray / geopandas) and whitebox_workflows (>= 2).

Data exchange
-------------
whitebox_workflows 2.x has no Python access to vector geometries and its
numpy conversions copy element by element, so data is exchanged through
files in a private temporary folder: GeoTIFF for rasters and GeoPackage for
vectors. This is faster than the in-memory alternatives (e.g. 0.4 s vs 2.7 s
for a 12 million cell raster) and keeps the grid, CRS and nodata exactly.

Tools are called through the category namespaces of WbEnvironment
(``wbe.hydrology.*``, ``wbe.streams.*``) with keyword arguments only, as
required by whitebox_workflows 2.x.
"""

import atexit
import os
import shutil
import tempfile
import uuid
import warnings
from functools import cache
from typing import Any, Tuple

import numpy as np
import xarray as xr
import rioxarray  # noqa: F401  (registers the .rio accessor)
import geopandas as gpd

WBW_MIN_VERSION = (2, 0, 6)
WBW_MAX_VERSION = (3, 0, 0)  # exclusive
TOOL_NAMESPACES = ('hydrology', 'streams', 'terrain', 'raster', 'vector',
                   'conversion')


# ------------------------------- Environment -------------------------------- #
def _version_tuple(version: str) -> tuple:
    parts = []
    for p in version.split('.')[:3]:
        digits = ''.join(c for c in p if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


@cache
def get_environment():
    """
    Return the (single, lazily created) whitebox_workflows environment.

    Raises:
        ImportError: If whitebox_workflows is missing or its version is not
            supported.
    """
    try:
        import whitebox_workflows as wbw
        from importlib.metadata import version
    except ImportError as e:
        raise ImportError('whitebox_workflows (>= 2.0.6) is required for '
                          'this functionality: pip install '
                          '"whitebox-workflows>=2.0.6,<3"') from e
    current = _version_tuple(version('whitebox-workflows'))
    if not WBW_MIN_VERSION <= current < WBW_MAX_VERSION:
        raise ImportError(f'whitebox_workflows {current} is not supported; '
                          f'hydrocivil needs >= {WBW_MIN_VERSION} and '
                          f'< {WBW_MAX_VERSION}.')
    wbe = wbw.WbEnvironment()
    wbe.verbose = False
    return wbe


# Category namespace of the tools used by hydrocivil. Accessing a tool on a
# category costs ~0.25 s (whitebox builds it from its catalog), so tools are
# resolved once per session and cached.
TOOL_CATEGORY = {
    **dict.fromkeys(['sink', 'fill_depressions',
                     'breach_depressions_least_cost', 'd8_pointer',
                     'rho8_pointer', 'dinf_pointer', 'fd8_pointer',
                     'd8_flow_accum', 'rho8_flow_accum', 'dinf_flow_accum',
                     'fd8_flow_accum', 'mdinf_flow_accum',
                     'quinn_flow_accumulation', 'qin_flow_accumulation',
                     'snap_pour_points', 'watershed'], 'hydrology'),
    **dict.fromkeys(['extract_streams', 'raster_streams_to_vector',
                     'strahler_stream_order'], 'streams'),
}


@cache
def tool(name: str):
    """
    Get (and cache) a whitebox_workflows tool by name from its category
    namespace. Tools must be called with keyword arguments only.
    """
    wbe = get_environment()
    if name in TOOL_CATEGORY:
        return getattr(getattr(wbe, TOOL_CATEGORY[name]), name)
    for namespace in TOOL_NAMESPACES:
        ns = getattr(wbe, namespace, None)
        if ns is not None and name in dir(ns):
            return getattr(ns, name)
    raise AttributeError(f"whitebox_workflows tool '{name}' not found")


# ------------------------------ Scratch folder ------------------------------ #
@cache
def _scratch_dir() -> str:
    path = tempfile.mkdtemp(prefix='hydrocivil_wbw_')
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def _scratch_path(extension: str) -> str:
    # whitebox writes corrupt GeoPackages for layer names starting with a digit
    return os.path.join(_scratch_dir(), f'hc_{uuid.uuid4().hex}{extension}')


def _remove(path: str) -> None:
    """Best effort removal (files may still be held open on Windows)."""
    try:
        os.remove(path)
    except OSError:
        pass


# --------------------------------- Rasters ---------------------------------- #
def xarray2wbRaster(da: xr.DataArray):
    """
    Convert a 2D georeferenced xarray.DataArray to a whitebox_workflows
    Raster. NaN cells become nodata.

    Args:
        da (xr.DataArray): 2D raster with a CRS (rioxarray).

    Returns:
        whitebox_workflows.Raster
    """
    da = da.squeeze(drop=True)
    if da.ndim != 2:
        raise ValueError(f'Expected a 2D raster, got dims {da.dims}')
    if da.rio.crs is None:
        raise ValueError('Raster has no CRS (use da.rio.write_crs)')
    da = da.astype('float64')
    da = da.rio.write_nodata(np.nan, encoded=False)
    da.attrs.pop('_FillValue', None)
    path = _scratch_path('.tif')
    da.rio.to_raster(path)
    return get_environment().read_raster(path)


def wbRaster2xarray(raster, like: xr.DataArray = None,
                    name: str = None) -> xr.DataArray:
    """
    Convert a whitebox_workflows Raster to an xarray.DataArray. Nodata cells
    become NaN.

    Args:
        raster (whitebox_workflows.Raster): Input raster.
        like (xr.DataArray, optional): Reference raster. If given, the output
            must share its grid (checked) and takes its exact coordinates and
            CRS.
        name (str, optional): Name of the output DataArray.

    Returns:
        xr.DataArray
    """
    path = _scratch_path('.tif')
    get_environment().write_raster(raster, path)
    with rioxarray.open_rasterio(path, masked=True) as src:
        da = src.squeeze(drop=True).load()
    _remove(path)
    if like is not None:
        like = like.squeeze(drop=True)
        same = (da.shape == like.shape
                and np.allclose(da['x'].values, like['x'].values)
                and np.allclose(da['y'].values, like['y'].values))
        if not same:
            raise RuntimeError('whitebox output grid does not match the '
                               'reference raster grid')
        da = da.assign_coords(x=like['x'], y=like['y'])
        if like.rio.crs is not None:
            da = da.rio.write_crs(like.rio.crs)
    da.attrs = {}
    if name is not None:
        da.name = name
    return da


# --------------------------------- Vectors ---------------------------------- #
def geopandas2wbVector(gdf: gpd.GeoDataFrame | gpd.GeoSeries):
    """
    Convert a GeoDataFrame (or GeoSeries) to a whitebox_workflows Vector.
    """
    if isinstance(gdf, gpd.GeoSeries):
        gdf = gdf.to_frame(name='geometry')
    path = _scratch_path('.gpkg')
    gdf.to_file(path, driver='GPKG')
    return get_environment().read_vector(path)


def wbVector2geopandas(vector, crs: Any = None) -> gpd.GeoDataFrame:
    """
    Convert a whitebox_workflows Vector to a GeoDataFrame.

    Args:
        vector (whitebox_workflows.Vector): Input vector.
        crs (optional): CRS to assign when the vector has none.
    """
    path = _scratch_path('.gpkg')
    get_environment().write_vector(vector, path)
    gdf = gpd.read_file(path)
    _remove(path)
    if crs is not None:
        if gdf.crs is None:
            gdf = gdf.set_crs(crs)
        elif not gdf.crs.equals(crs):
            gdf = gdf.to_crs(crs)
    return gdf


# ------------------------------- Hydrology ---------------------------------- #
# flow method: (pointer tool, accumulation tool, accumulation from pointer?)
FLOW_METHODS = {
    'd8': ('d8_pointer', 'd8_flow_accum', True),
    'rho8': ('rho8_pointer', 'rho8_flow_accum', True),
    'dinf': ('dinf_pointer', 'dinf_flow_accum', True),
    'fd8': ('fd8_pointer', 'fd8_flow_accum', False),
    'mdinf': ('dinf_pointer', 'mdinf_flow_accum', False),
    'quinn1995': ('fd8_pointer', 'quinn_flow_accumulation', False),
    'qin2007': ('fd8_pointer', 'qin_flow_accumulation', False),
}


def wbDEMfill(dem, carve_dist: float = 0, fill_kws: dict = None,
              breach_kws: dict = None) -> Any:
    """
    Remove topographic depressions from a DEM.

    Args:
        dem (whitebox_workflows.Raster): Input DEM.
        carve_dist (float, optional): Maximum breaching distance in cells.
            If 0 (default) depressions are only filled; otherwise they are
            breached (least cost) first and the remaining ones filled.
        fill_kws (dict, optional): Extra arguments for fill_depressions.
        breach_kws (dict, optional): Extra arguments for
            breach_depressions_least_cost.

    Returns:
        whitebox_workflows.Raster: Depressionless DEM.
    """
    if carve_dist:
        dem = tool('breach_depressions_least_cost')(
            dem=dem, max_dist=int(carve_dist), **(breach_kws or {}))
    return tool('fill_depressions')(dem=dem, **(fill_kws or {}))


def wbDEMflow(dem_no_deps, method: str = 'd8') -> Tuple[Any, Any]:
    """
    Flow direction and flow accumulation (catchment area, m2) of a
    depressionless DEM.

    Args:
        dem_no_deps (whitebox_workflows.Raster): Depressionless DEM.
        method (str, optional): Flow routing algorithm. Options: 'd8',
            'rho8', 'dinf', 'fd8', 'mdinf', 'quinn1995', 'qin2007'
            (case insensitive). Defaults to 'd8'.

    Returns:
        (tuple): flow direction (pointer) and flow accumulation rasters.
    """
    key = method.lower()
    if key not in FLOW_METHODS:
        raise ValueError(f"'{method}': Unknown flow direction method! "
                         f"Options: {list(FLOW_METHODS)}")
    pointer_name, accum_name, from_pointer = FLOW_METHODS[key]
    fdir = tool(pointer_name)(dem=dem_no_deps)
    if from_pointer:
        facc = tool(accum_name)(input=fdir, input_is_pointer=True,
                                out_type='ca')
    else:
        facc = tool(accum_name)(dem=dem_no_deps, out_type='ca')
    return fdir, facc


def wbDEMstreams(d8_pointer, facc, facc_threshold: float = 1e5,
                 crs: Any = None) -> Tuple[gpd.GeoDataFrame, Any]:
    """
    Extract the stream network from a D8 pointer and a flow accumulation
    raster (catchment area in m2).

    Args:
        d8_pointer (whitebox_workflows.Raster): D8 flow pointer.
        facc (whitebox_workflows.Raster): Flow accumulation (m2).
        facc_threshold (float, optional): Minimum catchment area (m2) of a
            stream cell. Defaults to 1e5 (0.1 km2).
        crs (optional): CRS of the output network.

    Returns:
        (tuple): stream network as a GeoDataFrame (one line per stream link,
            digitized downstream, with its Strahler order) and the stream
            raster.
    """
    streams_r = tool('extract_streams')(flow_accumulation=facc,
                                        threshold=float(facc_threshold),
                                        zero_background=True)
    streams_v = tool('raster_streams_to_vector')(d8_pntr=d8_pointer,
                                                 streams_raster=streams_r)
    streams = wbVector2geopandas(streams_v, crs=crs)
    order = tool('strahler_stream_order')(d8_pntr=d8_pointer,
                                          streams=streams_r,
                                          zero_background=True)
    order = wbRaster2xarray(order)
    # Order of each link: value at the second vertex (inside the link)
    if len(streams):
        import shapely
        pts = shapely.get_point(np.asarray(streams.geometry.values),
                                np.minimum(1, shapely.get_num_points(
                                    np.asarray(streams.geometry.values)) - 1))
        xy = shapely.get_coordinates(pts)
        values = order.sel(x=xr.DataArray(xy[:, 0]),
                           y=xr.DataArray(xy[:, 1]), method='nearest')
        streams['strahler_order'] = values.values.astype(float)
    streams = streams.drop(columns=['FID', 'STRM_VAL'], errors='ignore')
    return streams, streams_r


def wbDEMpreprocess(dem: xr.DataArray,
                    carve_dist: float = 0,
                    flow_method: str = 'd8',
                    return_streams: bool = False,
                    facc_threshold: float = 1e5,
                    fill_kws: dict = None,
                    breach_kws: dict = None
                    ) -> Tuple[xr.Dataset, gpd.GeoDataFrame | None]:
    """
    Hydrological preprocessing of a DEM with whitebox_workflows:
    depressionless DEM, depression depth, flow direction, flow accumulation
    and, optionally, the stream network.

    Args:
        dem (xr.DataArray): Input DEM (2D, with CRS).
        carve_dist (float, optional): Maximum breaching distance in cells
            (0 = fill only). Defaults to 0.
        flow_method (str, optional): Flow routing algorithm for fdir and
            facc. See wbDEMflow. Defaults to 'd8'. Streams always use D8.
        return_streams (bool, optional): Whether to extract the stream
            network. Defaults to False.
        facc_threshold (float, optional): Minimum catchment area (m2) of a
            stream cell. Defaults to 1e5.
        fill_kws (dict, optional): Extra arguments for fill_depressions.
        breach_kws (dict, optional): Extra arguments for
            breach_depressions_least_cost.

    Returns:
        (tuple): xr.Dataset with 'elevation_nodeps', 'sink_depth' (m of
            fill, 0 outside depressions), 'fdir', 'facc' (catchment area, m2)
            (and 'streams') on the DEM grid, and the stream network
            GeoDataFrame (None if return_streams is False).
    """
    dem = dem.squeeze(drop=True)
    wb_dem = xarray2wbRaster(dem)
    dem_no_deps = wbDEMfill(wb_dem, carve_dist=carve_dist,
                            fill_kws=fill_kws, breach_kws=breach_kws)
    fdir, facc = wbDEMflow(dem_no_deps, method=flow_method)

    rasters = {'elevation_nodeps': dem_no_deps, 'fdir': fdir, 'facc': facc}
    streams_v = None
    if return_streams:
        d8 = fdir if flow_method.lower() == 'd8' else \
            tool('d8_pointer')(dem=dem_no_deps)
        streams_v, streams_r = wbDEMstreams(d8, facc,
                                            facc_threshold=facc_threshold,
                                            crs=dem.rio.crs)
        rasters['streams'] = streams_r

    valid = dem.notnull()
    out = {}
    for name, raster in rasters.items():
        da = wbRaster2xarray(raster, like=dem, name=name)
        out[name] = da.where(valid)
    out['sink_depth'] = (out['elevation_nodeps'] - dem).clip(min=0)
    out = xr.Dataset(out).rio.write_crs(dem.rio.crs)
    return out, streams_v


def wbDEMwatershed(dem: xr.DataArray, outlet: Any, snap_dist: float = None,
                   carve_dist: float = 0) -> xr.DataArray:
    """
    Delineate the watershed draining to an outlet point.

    Args:
        dem (xr.DataArray): Input DEM (2D, with CRS).
        outlet (shapely Point | GeoSeries | GeoDataFrame): Outlet point in
            the DEM CRS.
        snap_dist (float, optional): Maximum distance (map units) to snap
            the outlet to the cell with the largest flow accumulation.
            Defaults to 5 cells.
        carve_dist (float, optional): Maximum breaching distance in cells
            (0 = fill only). Defaults to 0.

    Returns:
        xr.DataArray: Boolean watershed mask on the DEM grid.
    """
    from shapely.geometry.base import BaseGeometry
    dem = dem.squeeze(drop=True)
    if isinstance(outlet, BaseGeometry):
        outlet = gpd.GeoSeries([outlet], crs=dem.rio.crs)
    outlet = outlet.to_crs(dem.rio.crs)
    if snap_dist is None:
        snap_dist = 5 * max(abs(r) for r in dem.rio.resolution())

    dem_no_deps = wbDEMfill(xarray2wbRaster(dem), carve_dist=carve_dist)
    d8, facc = wbDEMflow(dem_no_deps, method='d8')
    pour_pts = geopandas2wbVector(outlet)
    snapped_path = _scratch_path('.gpkg')
    snapped = tool('snap_pour_points')(pour_pts=pour_pts, flow_accum=facc,
                                       snap_dist=float(snap_dist),
                                       output=snapped_path)
    if snapped is None or isinstance(snapped, str):
        snapped = get_environment().read_vector(snapped_path)
    basin = tool('watershed')(d8_pntr=d8, pour_pts=snapped)
    basin = wbRaster2xarray(basin, like=dem, name='watershed')
    mask = (basin.fillna(0) > 0) & dem.notnull()
    if not bool(mask.any()):
        warnings.warn('Empty watershed: check the outlet location.')
    return mask

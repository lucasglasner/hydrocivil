"""
Raster utilities (xarray / rioxarray / GDAL).
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from osgeo import gdal
from osgeo import gdal_array
from shapely.geometry import Point
from shapely.geometry import shape
from typing import Any, Tuple

from ..global_vars import GDAL_EXCEPTIONS

if GDAL_EXCEPTIONS:
    gdal.UseExceptions()
else:
    gdal.DontUseExceptions()



def read_raster(path: str, name: str = None, drop_band: bool = False,
                **kwargs: Any) -> xr.DataArray:
    """
    Read a single band raster into memory and close the file.

    Rasters opened lazily with rioxarray stay open (and locked on Windows)
    until they are garbage collected; files still open when Python exits are
    closed during interpreter shutdown, which prints an empty
    "Error in sys.excepthook" message. Reading eagerly avoids both.

    Args:
        path (str): Raster file path.
        name (str, optional): Name of the output DataArray.
        drop_band (bool, optional): Drop the scalar 'band' coordinate.
            Defaults to False.
        **kwargs: Extra arguments for rioxarray.open_rasterio (masked=True
            by default).

    Returns:
        xr.DataArray: 2D raster (NaN where nodata when masked).
    """
    import rioxarray
    kwargs.setdefault('masked', True)
    with rioxarray.open_rasterio(path, **kwargs) as src:
        da = src.squeeze(drop=drop_band).load()
    if name is not None:
        da.name = name
    return da


def process_gdaldem(dem: xr.DataArray, varname: str, **kwargs: Any
                    ) -> xr.DataArray:
    """
    Processes a Digital Elevation Model (DEM) using the GDAL DEMProcessing
    utility. This method utilizes the GDAL DEMProcessing command line
    utility to derive various properties from a DEM. The output is returned
    as an xarray Dataset.

    Args:
        dem (xr.DataArray): Digital elevation model
        varname (str): The name of the DEM derived property to compute.
            Options include: 'hillshade', 'slope', 'aspect', 'color-relief',
            'TRI', 'TPI', 'Roughness'
        **kwargs (Any): Additional keyword arguments to pass to the GDAL
            DEMProcessing https://gdal.org/en/stable/programs/gdaldem.html. 

    Returns:
        xr.Dataset: An xarray Dataset containing the DEM derived property.
    """
    dem_gdal = xarray2gdal(dem)

    # Create in-memory output GDAL dataset
    dtype = gdal_array.NumericTypeCodeToGDALTypeCode(dem.dtype)
    mem_driver = gdal.GetDriverByName('MEM')
    out_ds = mem_driver.Create('', dem.sizes['x'], dem.sizes['y'], 1,
                               dtype)
    out_ds.SetGeoTransform(dem.rio.transform().to_gdal())
    out_ds.SetProjection(dem.rio.crs.to_wkt())

    # Process DEM using gdal.DEMProcessing
    out_ds = gdal.DEMProcessing(out_ds.GetDescription(), dem_gdal, varname,
                                format='MEM', computeEdges=True, **kwargs)
    out_ds = gdal2xarray(out_ds).to_dataset(name=varname)
    out_ds.coords['y'] = dem.coords['y']
    out_ds.coords['x'] = dem.coords['x']
    out_ds = out_ds.where(~dem.isnull())
    return out_ds


def raster_cross_section(raster: xr.DataArray, line: gpd.GeoSeries,
                         **kwargs: Any) -> Tuple[pd.Series, gpd.GeoSeries]:
    """
    Sample values from a raster at specified points along a line
    (or multiple lines) and return the sampled data along with the points.

    Parameters:
    - raster (xr.DataArray): A 2D xarray containing the raster data
        (with dimensions 'x' and 'y').
    - line (gpd.GeoSeries): A GeoSeries containing the geometries of lines
        (LineString or MultiLineString) for sampling locations.
    - **kwargs (Any): Additional keyword arguments passed to the interpolation
        method for raster sampling.

    Returns:
    - Tuple[pd.Series, gpd.GeoSeries]: A tuple where:
        - The first element is a pandas Series containing the interpolated
          values at each point along the line(s).
        - The second element is a GeoSeries of Points representing the
          locations where the raster was sampled.
    """
    # Get coordinates of line points
    line_coords = []
    for segment in line.geometry:
        if segment.geom_type == "MultiLineString":
            for single_line in segment.geoms:
                line_coords.extend(list(single_line.coords))
        else:  # If it's already a LineString
            line_coords.extend(list(segment.coords))

    # Get point and x,y coordinates
    points = [Point(p[0], p[1]) for p in line_coords]
    dist = [points[i].distance(points[i+1]) for i in range(len(points)-1)]
    dist = np.hstack((0, np.cumsum(dist)))
    if dist[-1] - line.length.sum() > 1e-5:
        raise ValueError("Line length and cumulative distance do not match. "
                         "Check the line geometry.")
    xs, ys = zip(*[(p.x, p.y) for p in points])

    # Sample raster with points with interpolation
    xs = xr.DataArray(list(xs), dims=('points'))
    ys = xr.DataArray(list(ys), dims=('points'))
    data = raster.interp(x=xs, y=ys, **kwargs)
    data.coords['points'] = range(len(points))
    data.coords['dist'] = ('points', dist)
    data = data.swap_dims({'points': 'dist'})
    return data


def raster_counts(raster: xr.DataArray,
                  output_type: int = 1) -> pd.DataFrame:
    """
    Computes area distributions of rasters (% of the basin area with the
    X raster property)
    Args:
        raster (xarray.DataArray): Raster with basin properties
            (e.g land cover classes, soil types, etc)
        output_type (int, optional): Output type:
            Option 1:
                Returns a table with this format:
                +-------+----------+----------+
                | INDEX | CLASS    | FRACTION |
                +-------+----------+----------+
                |     0 | A        |          |
                |     1 | B        |          |
                |     2 | C        |          |
                +-------+----------+----------+

            Option 2:
                Returns a table with this format:
                +-------------+----------+
                |    INDEX    | FRACTION |
                +-------------+----------+
                | fPROPERTY_A |          |
                | fPROPERTY_B |          |
                | fPROPERTY_C |          |
                +-------------+----------+

            Defaults to 1.
    Returns:
        counts (pandas.DataFrame): Results table with columns 'class' and
            'fraction' (option 1) or 'fraction' (option 2), sorted from the
            most to the least frequent class. NaN cells are ignored.
    """
    name = raster.name if raster.name is not None else 'raster'
    values = np.asarray(raster.values).ravel()
    if values.dtype.kind == 'f':
        values = values[~np.isnan(values)]
    classes, counts = np.unique(values, return_counts=True)
    order = np.argsort(-counts, kind='stable')  # most frequent class first
    fractions = counts[order] / max(counts.sum(), 1)
    classes = classes[order]
    if output_type == 1:
        return pd.DataFrame({'class': classes, 'fraction': fractions})
    elif output_type == 2:
        index = [f'f{name}_{c}' for c in classes]
        return pd.DataFrame({'fraction': fractions}, index=index)
    raise RuntimeError(f'output_type={output_type} must only be 1 or 2.')


def rasterize(vector: gpd.GeoDataFrame, raster: xr.DataArray, **kwargs
              ) -> xr.DataArray:
    """
    Rasterize a vector layer.

    Args:
        vector (GeoDataFrame): The vector layer to rasterize.
        raster (xarray.DataArray): A reference raster to define the output
            shape and transform.

    Returns:
        (xarray.DataArray): Rasterized vector layer as a boolean xarray.
    """
    import rioxarray  # noqa: F401  (lazy: registers the .rio accessor)
    from rasterio.features import rasterize as riorasterize
    mask_array = riorasterize(
        [(geom, 1) for geom in vector.geometry],
        out_shape=raster.shape,
        transform=raster.rio.transform(),
        fill=0,
        dtype='uint8',
        **kwargs
    )
    mask_xarray = xr.DataArray(mask_array,
                               coords=raster.coords,
                               dims=raster.dims, name='mask')
    mask_xarray = mask_xarray.rio.write_crs(raster.rio.crs)
    mask_xarray = mask_xarray.astype(bool)
    return mask_xarray


def polygonize(da: xr.DataArray, filter_areas: float = 0) -> gpd.GeoDataFrame:
    """
    Polygonize a boolean rioxarray raster
    Args:
        da (xarray.DataArray): Loaded raster as an xarray object. This should
            have typical rioxarray attributes like da.rio.crs
            and da.rio.transform
        filter_areas (float, optional): Remove polygons with an area less than
            the given value. Defaults to 0.

    Returns:
        (geopandas.GeoDataFrame): polygonized boolean raster
    """
    import rioxarray  # noqa: F401  (lazy: registers the .rio accessor)
    from rasterio.features import shapes
    da = da.astype("int32")
    polygons = []
    for s, v in shapes(da, transform=da.rio.transform()):
        if v == 1:
            polygons.append(shape(s))
    polygons = gpd.GeoSeries(polygons)
    polygons = gpd.GeoDataFrame(geometry=polygons, crs=da.rio.crs)

    if filter_areas > 0:
        polygons = polygons.where(polygons.area > filter_areas).dropna()

    return polygons


def xarray2gdal(da: xr.DataArray) -> gdal.Dataset:
    """
    Convert an xarray dataset to a GDAL in-memory dataset.

    Args:
        da (xarray.DataArray): Input data array.

    Returns:
        (osgeo.gdal.Dataset): GDAL in-memory dataset
    """
    import rioxarray  # noqa: F401  (lazy: registers the .rio accessor)
    # Get the data and metadata
    data = da.values
    meta = da.rio.crs.to_wkt()
    transform = da.rio.transform()
    dtype = gdal_array.NumericTypeCodeToGDALTypeCode(data.dtype)

    # Write the data to a GDAL in-memory dataset
    driver = gdal.GetDriverByName('MEM')
    outRaster = driver.Create('', da.sizes['x'], da.sizes['y'], 1, dtype)

    # Set geotransform, projection and inner data
    outRaster.SetGeoTransform(transform.to_gdal())
    outRaster.SetProjection(meta)
    outRaster.GetRasterBand(1).WriteArray(data)

    return outRaster


def get_coordinates_from_gdal(gdal_ds: gdal.Dataset
                              ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get x, y coordinates from a GDAL in-memory dataset.

    Args:
        gdal_ds (osgeo.gdal.Dataset): GDAL in-memory dataset.

    Returns:
        (np.ndarray, np.ndarray): Tuple with arrays of x,y coordinates.
    """
    # Get geotransform
    transform = gdal_ds.GetGeoTransform()

    # Get raster size
    cols = gdal_ds.RasterXSize
    rows = gdal_ds.RasterYSize

    # Calculate x coordinates (for each column)
    x_coords = np.array([transform[0] + j * transform[1] for j in range(cols)])

    # Calculate y coordinates (for each row)
    y_coords = np.array([transform[3] + i * transform[5] for i in range(rows)])

    return x_coords, y_coords


def gdal2xarray(gdal_ds: gdal.Dataset) -> xr.DataArray:
    """
    Convert a GDAL in-memory dataset to an xarray dataset.

    Args:
        gdal_ds (osgeo.gdal.Dataset): Input GDAL in-memory dataset.

    Returns:
        (xarray.DataArray): Output xarray data array.
    """
    import rioxarray  # noqa: F401  (lazy: registers the .rio accessor)
    from affine import Affine
    # Get data and metadata
    data = gdal_ds.GetRasterBand(1).ReadAsArray()
    transform = Affine(*gdal_ds.GetGeoTransform())
    crs = gdal_ds.GetProjection()
    nodata = gdal_ds.GetRasterBand(1).GetNoDataValue()

    # Get raster coordinates
    x, y = get_coordinates_from_gdal(gdal_ds)

    # Write the data to an xarray dataarray
    da = xr.DataArray(data, dims=['y', 'x'], coords={'y': y, 'x': x})
    da = da.rio.set_spatial_dims(x_dim='x', y_dim='y')
    da = da.rio.write_crs(crs).rio.write_transform(transform)
    da.rio.update_attrs({'_FillValue': nodata})
    return da


def raster_distribution(raster: xr.DataArray, **kwargs: Any) -> pd.Series:
    """
    Given a raster this function computes the histogram

    Args:
        raster (xarray.DataArray): raster

    Returns:
        (pandas.Series): Histogram with data in index and pdf in values
    """
    total_pixels = raster.size
    total_pixels = total_pixels-np.isnan(raster).sum()
    total_pixels = total_pixels.item()

    values = raster.squeeze().values.flatten()
    values = values[~np.isnan(values)]
    dist, values = np.histogram(values, **kwargs)
    dist, values = dist/total_pixels, 0.5*(values[:-1]+values[1:])
    return pd.Series(dist, index=values, name=f'{raster.name}_dist')


def sharegrids(ds1, ds2, dimnames={'x': 'x', 'y': 'y'}):
    """
    Check if two rasters have the same grid.

    Parameters
    ----------
    ds1, ds2 : xarray.DataArray
        Raster arrays to compare.
    dimnames : dict, optional
        Dictionary mapping 'x' and 'y' to coordinate names.

    Returns
    -------
    bool
        True if both rasters have the same shape and coordinates, else False.
    """
    if ds1.shape != ds2.shape:
        return False

    x1, y1 = ds1[dimnames['x']], ds1[dimnames['y']]
    x2, y2 = ds2[dimnames['x']], ds2[dimnames['y']]
    if (x1 != x2).sum() > 0:
        return False
    if (y1 != y2).sum() > 0:
        return False
    return True

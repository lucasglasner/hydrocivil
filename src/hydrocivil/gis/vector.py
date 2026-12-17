"""
Vector utilities (geopandas / shapely).
"""

import geopandas as gpd
import numpy as np
from shapely import get_coordinates
from shapely.geometry import MultiPolygon
from shapely.geometry import Polygon
from typing import Any


def minradius_from_centroid(polygon: gpd.GeoDataFrame):
    """
    Return the minimum radius of a circle centered at the polygon centroid
    that completely encloses the polygon.

    The radius is the maximum distance from the centroid to any polygon
    vertex. Works for both Polygon and MultiPolygon geometries.

    Parameters
    ----------
    polygon : GeoDataFrame, GeoSeries, Polygon or MultiPolygon
        Input geometry. If a GeoDataFrame contains multiple rows, they are
        dissolved into a single geometry.

    Returns
    -------
    radius : float
        Radius in the CRS units.

    centroid : shapely.geometry.Point
        Polygon centroid.
    """

    # Extract geometry
    if isinstance(polygon, gpd.GeoDataFrame):
        if polygon.crs is not None and polygon.crs.is_geographic:
            raise ValueError(
                "CRS is geographic. Reproject to a projected CRS first."
            )
        geom = polygon.dissolve().geometry.iloc[0]

    elif isinstance(polygon, gpd.GeoSeries):
        if polygon.crs is not None and polygon.crs.is_geographic:
            raise ValueError(
                "CRS is geographic. Reproject to a projected CRS first."
            )
        geom = polygon.unary_union

    elif isinstance(polygon, (Polygon, MultiPolygon)):
        geom = polygon

    else:
        raise TypeError(
            "polygon must be a GeoDataFrame, GeoSeries, Polygon or MultiPolygon."
        )

    centroid = geom.centroid

    # Coordinates of every polygon vertex (exterior + holes + multipolygons)
    coords = get_coordinates(geom)

    dx = coords[:, 0] - centroid.x
    dy = coords[:, 1] - centroid.y

    radius = np.hypot(dx, dy).max()

    return float(radius), centroid


def clip_vector(gdf: gpd.GeoDataFrame | gpd.GeoSeries,
                mask: gpd.GeoDataFrame | gpd.GeoSeries
                ) -> gpd.GeoDataFrame | gpd.GeoSeries:
    """
    Clip vector geometries with a polygon mask. Same result as
    geopandas.clip but much faster for many features and complex masks
    (e.g. polygonized rasters): only the geometries that cross the mask
    boundary are intersected, the ones completely inside are kept as they
    are.

    Args:
        gdf (gpd.GeoDataFrame | gpd.GeoSeries): Geometries to clip.
        mask (gpd.GeoDataFrame | gpd.GeoSeries): Polygon mask in the same CRS.

    Returns:
        Clipped geometries (features outside the mask are dropped).
    """
    import shapely
    if len(gdf) == 0:
        return gdf.copy()
    mask_geom = shapely.union_all(np.asarray(mask.geometry.values))
    shapely.prepare(mask_geom)
    geoms = np.asarray(gdf.geometry.values)
    hits = shapely.intersects(mask_geom, geoms)
    inside = shapely.contains_properly(mask_geom, geoms)
    crossing = hits & ~inside
    new_geoms = geoms.copy()
    new_geoms[crossing] = shapely.intersection(geoms[crossing], mask_geom)
    out = gdf.copy()
    out = out.set_geometry(gpd.GeoSeries(new_geoms, index=gdf.index,
                                         crs=gdf.crs)) \
        if isinstance(out, gpd.GeoDataFrame) else \
        gpd.GeoSeries(new_geoms, index=gdf.index, crs=gdf.crs)
    out = out[hits]
    return out[~out.geometry.is_empty]


def chile_region(point: gpd.GeoSeries, regions: gpd.GeoDataFrame) -> Any:
    """
    Given a geopandas point and region/states polygones
    this function returns the ID of the polygon where the point belongs
    (as long as an ID column exists in the region polygons)
    If an ID column doesnt exist in the region polygons this function 
    will return the polygon index.

    Args:
        point (geopandas.Series): point 
        regions (geopandas.GeoDataFrame): collection of polygons that
            represents regions or states.

    Returns:
        (Any): ID of the polygon that contains the point
    """
    if 'ID' not in regions.columns:
        regions['ID'] = regions.index

    point = point.to_crs(regions.crs)
    mask = []
    for i in range(len(regions)):
        geom = regions.geometry.iloc[i]
        mask.append(point.within(geom))
    region = regions.iloc[mask, :]['ID']
    return region.item()

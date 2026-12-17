'''
 Author: Lucas Glasner (lgvivanco96@gmail.com)
 Create Time: 1969-12-31 21:00:00
 Modified by: Lucas Glasner, 
 Modified time: 2024-05-06 09:56:20
 Description:
 Dependencies:
'''

import pandas as pd
import numpy as np
import geopandas as gpd
import xarray as xr
import rioxarray  # noqa: F401  (registers the .rio accessor)
import warnings

from typing import Any
from osgeo import gdal, gdal_array
from shapely.geometry import Point
from shapely.ops import split as shapely_split

from .misc import gdal2xarray, xarray2gdal, rasterize
from .surface import SCS_MaximumRetention


# ------------------------ Geomorphological properties ----------------------- #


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


# ---------------------- River network quality control ----------------------- #


def qc_null_geometries(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Remove features with null or empty geometries from a river network.

    Args:
        gdf (gpd.GeoDataFrame): Input river network.

    Returns:
        gpd.GeoDataFrame: GeoDataFrame with null/empty geometries removed.
    """
    mask = gdf.geometry.isna() | gdf.geometry.is_empty
    n_removed = int(mask.sum())
    if n_removed:
        warnings.warn(
            f"qc_null_geometries: removed {n_removed} feature(s) with "
            "null or empty geometry."
        )
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    return gdf[~mask].reset_index(drop=True)


def qc_check_connectivity(gdf: gpd.GeoDataFrame,
                          tolerance: float = 1.0) -> list:
    """
    Identify near-miss connectivity errors in a river network. Segment
    endpoints that are within *tolerance* of another endpoint but not
    exactly coincident indicate a digitization gap that would break graph
    connectivity. Issues are reported via warnings; the network is not
    modified.

    Args:
        gdf (gpd.GeoDataFrame): River network (lines).
        tolerance (float): Distance threshold in CRS units. Endpoint pairs
            within this distance (exclusive of 0) are flagged.
            Defaults to 1.0.

    Returns:
        list[tuple]: List of (seg_id_a, seg_id_b, distance) tuples for
            each detected issue.
    """
    ep_records = []
    for idx, row in gdf.iterrows():
        coords = list(row.geometry.coords)
        ep_records.append({'seg_id': idx, 'geometry': Point(coords[0])})
        ep_records.append({'seg_id': idx, 'geometry': Point(coords[-1])})

    ep_gdf = gpd.GeoDataFrame(ep_records, crs=gdf.crs)
    sindex = ep_gdf.sindex

    issues = []
    for i, ep_row in ep_gdf.iterrows():
        pt = ep_row.geometry
        candidates = list(sindex.query(pt.buffer(tolerance)))
        for j in candidates:
            if i >= j:
                continue
            other = ep_gdf.iloc[j]
            if ep_row['seg_id'] == other['seg_id']:
                continue
            dist = pt.distance(other.geometry)
            if 0 < dist <= tolerance:
                pair = (ep_row['seg_id'], other['seg_id'], float(dist))
                issues.append(pair)
                warnings.warn(
                    f"Connectivity issue: segments {pair[0]} and {pair[1]} "
                    f"have endpoints {pair[2]:.4f} CRS units apart."
                )
    return issues


def _has_interior_intersections(gdf: gpd.GeoDataFrame) -> bool:
    """
    Return True if *gdf* contains any interior intersections.

    Checks for X-intersections (two lines crossing at interior points) and
    T-intersections (endpoint of one line on the interior of another).
    """
    # X-intersections
    cross_join = gpd.sjoin(gdf[['geometry']], gdf[['geometry']],
                           predicate='crosses', how='inner')
    if len(cross_join[cross_join.index != cross_join['index_right']]) > 0:
        return True

    # T-intersections: endpoint of one segment within interior of another
    ep_records = []
    for idx, row in gdf.iterrows():
        coords = list(row.geometry.coords)
        ep_records.append({'seg_id': idx, 'geometry': Point(coords[0])})
        ep_records.append({'seg_id': idx, 'geometry': Point(coords[-1])})
    ep_gdf = gpd.GeoDataFrame(ep_records, crs=gdf.crs)
    t_join = gpd.sjoin(ep_gdf, gdf[['geometry']], predicate='within',
                       how='inner')
    return len(t_join[t_join['seg_id'] != t_join['index_right']]) > 0


def _find_cut_points(geom, candidates: list) -> list:
    """
    Return the list of interior intersection points between *geom* and a
    list of candidate geometries. Points that coincide with *geom*'s own
    endpoints are excluded.
    """
    ep1 = Point(geom.coords[0])
    ep2 = Point(geom.coords[-1])
    cut_points = []
    seen_coords: set = set()

    for other in candidates:
        inter = geom.intersection(other)
        if inter.is_empty:
            continue
        pts: list = []
        if inter.geom_type == 'Point':
            pts = [inter]
        elif inter.geom_type in ('MultiPoint', 'GeometryCollection'):
            pts = [g for g in inter.geoms if g.geom_type == 'Point']
        for pt in pts:
            coord = tuple(pt.coords[0])
            if coord in seen_coords:
                continue
            if pt.distance(ep1) < 1e-10 or pt.distance(ep2) < 1e-10:
                continue
            seen_coords.add(coord)
            cut_points.append(pt)

    return cut_points


def _split_at_points(geom, cut_points: list) -> list:
    """
    Split *geom* at each point in *cut_points* and return the resulting
    list of LineString pieces. If a cut point projects outside the line
    or the split fails, the piece is kept intact.
    """
    pieces = [geom]
    for pt in cut_points:
        next_pieces = []
        for piece in pieces:
            t = piece.project(pt)
            if t <= 0 or t >= piece.length:
                next_pieces.append(piece)
                continue
            on_line = piece.interpolate(t)
            try:
                next_pieces.extend(list(shapely_split(piece, on_line).geoms))
            except Exception:
                next_pieces.append(piece)
        pieces = next_pieces
    return pieces


def qc_fix_interior_intersections(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Split line segments at interior intersection points so that every
    junction is anchored at a segment endpoint. This converts
    T-intersections (where a tributary meets the middle of a mainstem
    segment) into proper topological nodes.

    Segment attributes are preserved; split pieces inherit the attributes
    of their parent segment. For networks with no interior intersections
    the function returns immediately without any modification.

    Args:
        gdf (gpd.GeoDataFrame): River network (lines).

    Returns:
        gpd.GeoDataFrame: Network with segments split at all interior
            intersections.
    """
    gdf = gdf.reset_index(drop=True).copy()

    if not _has_interior_intersections(gdf):
        return gdf

    sindex = gdf.sindex
    new_rows = []
    for idx in gdf.index:
        geom = gdf.at[idx, 'geometry']
        row_data = gdf.loc[idx].to_dict()

        candidates = [gdf.iloc[j].geometry
                      for j in sindex.query(geom) if j != idx]
        cut_points = _find_cut_points(geom, candidates)

        if not cut_points:
            new_rows.append(row_data)
            continue

        for piece in _split_at_points(geom, cut_points):
            new_row = row_data.copy()
            new_row['geometry'] = piece
            new_rows.append(new_row)

    return gpd.GeoDataFrame(new_rows, crs=gdf.crs).reset_index(drop=True)


def rivers2graph(gdf_segments: gpd.GeoDataFrame, multigraph=False
                 ) -> 'nx.DiGraph':
    """
    Generate a networkx directed graph following a geodataframe with river
    segments. 

    Args:
        gdf_segments (gpd.GeoDataFrame): River segments.
        multigraph (bool, optional): Whether to build the graph as a 
        multigraph or not. A multigraph accepts multiple edges between node
        so it is suitable only for braided rivers. Defaults to False.

    Returns:
        tuple[nx.DiGraph | nx.MultiDiGraph, gpd.GeoDataFrame]: River network
            as a directed graph and the processed segments GeoDataFrame
            with topological order.
    """
    # Explode geodataframe into all possible segments
    gdf_segments = gdf_segments.explode(index_parts=False)

    # Remove empty geometries and compute length
    gdf_segments = gdf_segments[~gdf_segments['geometry'].is_empty]
    gdf_segments = gdf_segments.reset_index(drop=True)
    gdf_segments['length'] = gdf_segments.geometry.length

    # Create a networkx directed acyclic graph. Nodes are the first and last
    # vertex of each segment (segments must be digitized downstream). Only
    # the segment id and length are stored in the edges: the rest of the
    # attributes stay in gdf_segments (vectorized, no per-row Python loop).
    import networkx as nx
    import shapely
    G = nx.MultiDiGraph() if multigraph else nx.DiGraph()
    G.graph["crs"] = gdf_segments.crs

    geoms = np.asarray(gdf_segments.geometry.values)
    first = shapely.get_coordinates(shapely.get_point(geoms, 0))
    last = shapely.get_coordinates(shapely.get_point(geoms, -1))
    first = list(map(tuple, first))
    last = list(map(tuple, last))
    ids = gdf_segments.index.to_numpy()
    lengths = gdf_segments['length'].to_numpy()
    if multigraph:
        G.add_edges_from(
            (u, v, k, {'segment_id': i, 'length': L})
            for k, (u, v, i, L) in enumerate(zip(first, last, ids, lengths)))
    else:
        G.add_edges_from(
            (u, v, {'segment_id': i, 'length': L})
            for u, v, i, L in zip(first, last, ids, lengths))

    # Assign a topological order
    topo_order = list(nx.topological_sort(G))
    node_topo_order = {node: i for i, node in enumerate(topo_order)}
    if multigraph:
        edge_topo_order = {(u, v, k): node_topo_order[u]
                           for u, v, k in G.edges(keys=True)}
        nx.set_edge_attributes(G, edge_topo_order, "topological_order")
        seg_topo = {G.edges[u, v, k]['segment_id']: topo
                    for (u, v, k), topo in edge_topo_order.items()}
    else:
        edge_topo_order = {(u, v): node_topo_order[u] for u, v in G.edges()}
        nx.set_edge_attributes(G, edge_topo_order, "topological_order")
        seg_topo = {G.edges[u, v]['segment_id']: topo
                    for (u, v), topo in edge_topo_order.items()}
    gdf_segments['topological_order'] = gdf_segments.index.map(seg_topo)
    gdf_segments = gdf_segments.sort_values(by='topological_order')
    return G, gdf_segments


def get_main_river(river_network: gpd.GeoSeries | gpd.GeoDataFrame,
                   outlet: Point = None, snap_decimals: int = 3
                   ) -> gpd.GeoDataFrame:
    """
    Main river of a river network: the longest flow path through the
    network that ends at the outlet.

    The network is handled as an undirected graph whose nodes are the end
    vertices of the segments (rounded to snap_decimals to join segments that
    almost touch). Every segment of the main river is then oriented towards
    the outlet, so the result does not depend on the digitizing direction of
    the input segments.

    Args:
        river_network (GeoDataFrame | GeoSeries): River network (lines).
        outlet (shapely Point, optional): Basin outlet. The network node
            closest to it is used as the outlet. If None, the outlet is the
            node where segments end without continuing (digitized direction)
            in the largest connected part of the network.
        snap_decimals (int, optional): Decimals used to round the segment end
            coordinates (map units). Defaults to 3.

    Returns:
        (GeoDataFrame): Main river segments ordered from the source to the
            outlet and digitized downstream.
    """
    import networkx as nx
    import shapely

    if isinstance(river_network, gpd.GeoSeries):
        river_network = river_network.to_frame(name='geometry')
    gdf = river_network.explode(index_parts=False)
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notnull()]
    gdf = gdf.reset_index(drop=True)
    if gdf.empty:
        return gdf

    geoms = np.asarray(gdf.geometry.values)
    first = np.round(shapely.get_coordinates(shapely.get_point(geoms, 0)),
                     snap_decimals)
    last = np.round(shapely.get_coordinates(shapely.get_point(geoms, -1)),
                    snap_decimals)
    first, last = list(map(tuple, first)), list(map(tuple, last))
    lengths = shapely.length(geoms)

    G = nx.MultiGraph()
    G.add_edges_from((u, v, i, {'length': L})
                     for i, (u, v, L) in enumerate(zip(first, last, lengths)))

    # Outlet node
    if outlet is not None:
        nodes = list(G.nodes)
        xy = np.asarray(nodes)
        dist2 = (xy[:, 0] - outlet.x)**2 + (xy[:, 1] - outlet.y)**2
        outlet_node = nodes[int(np.argmin(dist2))]
    else:
        component_length = {}
        for comp in nx.connected_components(G):
            total = sum(d['length'] for *_, d in
                        G.subgraph(comp).edges(data=True))
            component_length.update({n: total for n in comp})
        starts = set(first)
        sinks = [n for n in dict.fromkeys(last) if n not in starts]
        candidates = sinks if sinks else list(G.nodes)
        outlet_node = max(candidates, key=lambda n: component_length[n])

    # Longest path to the outlet (shortest-path distances along the network)
    distance, paths = nx.single_source_dijkstra(G, outlet_node,
                                                weight='length')
    source = max(distance, key=distance.get)
    path = paths[source][::-1]  # source -> outlet

    segment_ids, segment_geoms = [], []
    for upstream, downstream in zip(path[:-1], path[1:]):
        edges = G.get_edge_data(upstream, downstream)
        key = min(edges, key=lambda k: edges[k]['length'])
        geom = geoms[key]
        if first[key] != upstream:
            geom = shapely.reverse(geom)
        segment_ids.append(key)
        segment_geoms.append(geom)

    main_river = gdf.loc[segment_ids].copy()
    main_river = main_river.set_geometry(
        gpd.GeoSeries(segment_geoms, index=main_river.index, crs=gdf.crs))
    main_river['length'] = shapely.length(np.asarray(segment_geoms))
    main_river['order_from_source'] = np.arange(len(main_river))
    return main_river.reset_index(drop=True)


def basin_outlet(basin, dem):
    """
    This function computes the basin outlet point defined as the
    point of minimum elevation along the basin boundary.

    Args:
      basin (geopandas.GeoDataFrame): basin polygon
      dem (xarray.DataArray): Digital elevation model

    Returns:
      outlet_point (shapely.geometry.Point): Snapped outlet point on boundary.
    """
    basin_boundary = basin.boundary
    mask = rasterize(basin_boundary, dem)
    dem_boundary = dem.where(mask)
    outlet_point = dem_boundary.isel(**dem_boundary.argmin(['y', 'x']))
    x, y, z = outlet_point.x.item(), outlet_point.y.item(), outlet_point.item()
    distance = basin_boundary.project(Point(x, y, z))
    outlet_point = basin_boundary.interpolate(distance).iloc[0]
    return outlet_point


def terrain_exposure(aspect: xr.DataArray,
                     direction_ranges={'N_exposure': (337.5, 22.5),
                                       'S_exposure': (157.5, 202.5),
                                       'E_exposure': (67.5, 112.5),
                                       'W_exposure': (247.5, 292.5),
                                       'NE_exposure': (22.5, 67.5),
                                       'SE_exposure': (112.5, 157.5),
                                       'SW_exposure': (202.5, 247.5),
                                       'NW_exposure': (292.5, 337.5)},
                     **kwargs) -> pd.DataFrame:
    """
    Compute terrain exposure from an aspect raster.

    Calculates the percentage of the raster area that faces each of the 
    eight cardinal and intercardinal directions (N, S, E, W, NE, SE, SW, NW),
    based on aspect values.

    Args:
        aspect: An xarray.DataArray representing terrain aspect in degrees.
                Values should range from 0 to 360, where 0/360 = North, 
                90 = East, 180 = South, and 270 = West.
        direction_ranges: A dictionary mapping direction labels to tuples
                          defining angular ranges in degrees. Defaults to
                          standard 8-direction bins.
        **kwargs are passed to pandas.Series constructor
    """
    # Direction of exposure
    # Calculate percentages for each direction
    tot_pixels = np.size(aspect.values) - \
        np.isnan(aspect.values).sum()
    dir_perc = {}

    for direction, (min_angle, max_angle) in direction_ranges.items():
        if min_angle > max_angle:
            exposure = np.logical_or(
                (aspect.values >= min_angle) & (
                    aspect.values <= 360),
                (aspect.values >= 0) & (aspect.values <= max_angle)
            )
        else:
            exposure = (aspect.values >= min_angle) & (
                aspect.values <= max_angle)

        direction_pixels = np.sum(exposure)
        dir_perc[direction] = (direction_pixels/tot_pixels)
    dir_perc = pd.Series(dir_perc.values(),
                         index=dir_perc.keys(), **kwargs)
    return dir_perc
# -------------------- Concentration time for rural basins ------------------- #


def tc_SCS(mriverlen: float, meanslope: float,
           cn: float, cn2: float = None, **kwargs: Any) -> float:
    """
    USA Soil Conservation Service (SCS) method.
    Valid for rural basins ¿?.

    The curve number acts here as a retardance factor of the watershed
    surface, so it corresponds to normal antecedent moisture conditions
    (AMC II), not to the moisture-adjusted value used for runoff.

    Reference:
        Part 630 National Engineering Handbook. Chapter 15. NRCS 
        United States Department of Agriculture.

    Args:
        mriverlen (float): Main river length in (km)
        meanslope (float): Mean slope in m/m
        cn (float): Basin curve number (dimensionless)
        cn2 (float, optional): Basin curve number for AMC II. If given it is
            used instead of cn.
        **kwargs do nothing

    Returns:
        Tc (float): Concentration time (minutes)
    """
    if cn2 is not None:
        cn = cn2
    mriverlen_ft = 3280.84*mriverlen
    potentialstorage_inch = SCS_MaximumRetention(cn, cfactor=1)
    slope_perc = meanslope*100
    numerator = mriverlen_ft**0.8*((potentialstorage_inch+1) ** 0.7)
    denominator = 1140*slope_perc**0.5
    Tc = numerator/denominator*60  # 60 minutes = 1 hour
    return Tc


# def tc_SCSshallow(mriverlen: float, meanslope: float, roughness: float,
#                    **kwargs: Any) -> float:
#     """
#     SCS shallow concentrated flow method.
#     Valid for rural basins ¿?.
#     Reference:
#         Part 630 National Engineering Handbook. Chapter 15. NRCS
#     Args:
#         mriverlen (float): Main river length in (km)
#         meanslope (float): Mean slope in m/m
#         roughness (float): Roughness coefficient (dimensionless)
#         **kwargs do nothing
#     Returns:
#         Tc (float): Concentration time (minutes)
#     """
#     Tc = roughness * mriverlen * meanslope ** -0.5
#     return Tc

def tc_SCSsheet(mriverlen: float, meanslope: float, roughness: float,
                precipitation: float, **kwargs: Any) -> float:
    """
    SCS sheet flow method.
    Reference:
        Part 630 National Engineering Handbook. Chapter 15. NRCS
    Args:
        mriverlen (float): Main river length in (km)
        meanslope (float): Mean slope in m/m
        roughness (float): Roughness coefficient (dimensionless)
        precipitation (float): 2-year Precipitation (mm)
        **kwargs do nothing
    Returns:
        Tc (float): Concentration time (minutes)
    """
    Tc = 22.91 * roughness ** 0.8 * precipitation ** -0.5
    Tc = Tc * mriverlen ** 0.8 * meanslope ** -0.4
    return Tc


def tc_kirpich(mriverlen: float, meanslope: float,
               **kwargs: Any) -> float:
    """
    Kirpich equation method.
    Valid for small and rural basins ¿?.

    Reference:
        ???

    Args:
        mriverlen (float): Main river length in (km)
        meanslope (float): Mean slope in m/m
        **kwargs do nothing

    Returns:
        Tc (float): Concentration time (minutes)
    """
    Tc = 3.97*(mriverlen ** 0.77)*(meanslope ** -0.385)
    return Tc


def tc_giandotti(mriverlen: float, hmean: float,
                 hmin: float, area: float,
                 validate: bool = True,
                 **kwargs: Any) -> float:
    """
    Giandotti equation method.
    Valid for small basins with high slope ¿?. 

    Reference:
        Volumen 3, Manual de Carreteras 1995. Tabla 3.702.501A
        Giandotti, M., 1934. Previsione delle piene e delle magre dei corsi
            d’acqua. Istituto Poligrafico dello Stato, 8, 107–117.

    Args:
        mriverlen (float): Main river length in (km)
        hmean (float): Basin mean height (meters)
        hmin (float): Basin minimum height (meters)
        area (float): Basin area (km2)
        **kwargs do nothing

    Returns:
        Tc (float): Concentration time (minutes)
    """
    a = (4*area**0.5+1.5*mriverlen)
    b = (0.8*(hmean-hmin)**0.5)
    Tc = a/b

    if (Tc >= mriverlen/5.4) and (Tc <= mriverlen/3.6):
        return Tc*60
    else:
        if validate:
            text = "Giandotti: The condition 'L/3.6 >= Tc >= L/5.4' was not met!"
            warnings.warn(text)
            return np.nan
        else:
            return Tc*60


def tc_california(mriverlen: float, hmax: float,
                  hmin: float, **kwargs: Any) -> float:
    """
    California Culverts Practice (1942) equation.
    Valid for mountain basins ¿?.

    Reference: 
        ???

    Args:
        mriverlen (float): Main river length in (km)
        hmax (float): Basin maximum height (m)
        hmin (float): Basin minimum height (m)
        **kwargs do nothing

    Returns:
        Tc (float): Concentration time (minutes)

    """
    deltaheights = hmax-hmin
    Tc = 57*(mriverlen**3/deltaheights)**0.385
    return Tc


def tc_spain(mriverlen: float, meanslope: float,
             **kwargs: Any) -> float:
    """
    Equation of Spanish/Spain regulation.

    Reference:
        ???

    Args:
        mriverlen (float): Main river length in (km)
        meanslope (float): Mean slope in m/m
        **kwargs do nothing

    Returns:
        Tc (float): Concentration time (minutes)
    """
    Tc = 18*(mriverlen**0.76)/((meanslope)**0.19)
    return Tc


def tc_bransbywilliams(area: float,
                       mriverlen: float,
                       meanslope: float) -> float:
    """
    Calculates the concentration time (Tc) using the Bransby Williams formula.

    Args:
        area (float): Drainage area in (km2).
        mriverlen (float): Main river length in (km)
        meanslope (float): Mean slope in m/m
    Returns:
        Tc (float): Concentration time (minutes).
    """
    Tc = 14.46 * (mriverlen) / (meanslope ** 0.2) / (area ** 0.1)
    return Tc


def tc_morgalilinsley(mriverlen: float, meanslope: float,
                      roughness: float, precipitation_rate: float,
                      **kwargs: Any) -> float:
    """
    Linsley-Morgali equation method. Kinematic wave method ¿?.  

    Reference:
        ???
    """
    a = (mriverlen * roughness) ** 0.6
    b = (precipitation_rate ** 0.4) * (meanslope ** 0.3)
    Tc = 420 * a / b
    return Tc


# def tc_kerby(mriverlen: float, meanslope: float, roughness: float,
#              **kwargs: Any) -> float:
#     """
#     Kerby equation method. Used for overland sheet flow in small basins and
#     hillslopes.

#     Reference:
#         ???
#     """
#     Tc = 36.36 * roughness ** 0.467 * mriverlen ** 0.467 * meanslope ** -0.234
#     return Tc


@np.vectorize
def concentration_time(method: str, **kwargs: Any) -> float:
    """
    General function for computing the concentration time with different
    formulas. This version supports both scalar and vectorized inputs.

    Args:
        method (str): Concentration time formula:
            Options:
                California, Giandotti, Kirpich, SCS, Spain, BransbyWilliams,
                MorgaliLinsley
        **kwargs are given to the respective concentration time formula

    Raises:
        ValueError: If user asks for an unknown method

    Returns:
        (float): Concentration time (minutes)
    """
    methods = {
        'California': tc_california,
        'Giandotti': tc_giandotti,
        'Kirpich': tc_kirpich,
        'SCS': tc_SCS,
        'Spain': tc_spain,
        'BransbyWilliams': tc_bransbywilliams,
        'MorgaliLinsley': tc_morgalilinsley
    }

    if method not in methods:
        raise ValueError(f'"{method}": Unknown tc method!')

    return methods[method](**kwargs)

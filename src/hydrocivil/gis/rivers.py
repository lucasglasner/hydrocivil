"""
River network quality control, graph and main river.
"""

import geopandas as gpd
import numpy as np
import warnings
from shapely.geometry import Point
from shapely.ops import split as shapely_split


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

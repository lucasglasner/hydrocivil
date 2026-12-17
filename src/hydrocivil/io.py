"""
Read basins, storms and basin model methods from files and plain
dictionaries (used by the command line interface and model files).
"""

from typing import Any, List

import geopandas as gpd
import numpy as np
import xarray as xr


def _read_raster(path: str, name: str) -> xr.DataArray:
    import rioxarray
    da = rioxarray.open_rasterio(path, masked=True).squeeze(drop=True)
    if da.ndim != 2:
        raise ValueError(f'{path}: expected a single band raster')
    da.name = name
    return da


def read_basins(basins: str | gpd.GeoDataFrame, dem: str | xr.DataArray,
                lulc: str | xr.DataArray = None,
                rivers: str | gpd.GeoDataFrame = None,
                id_field: str = None, lulc_name: str = 'cn',
                compute: bool = True, **params_kwargs: Any) -> List[Any]:
    """
    Build one RiverBasin per polygon of a vector layer. The DEM, land cover
    raster and river network are clipped to each polygon.

    Args:
        basins (str | GeoDataFrame): Basin polygons (file path or layer).
        dem (str | DataArray): Digital elevation model.
        lulc (str | DataArray, optional): Land cover raster. Defaults to None.
        rivers (str | GeoDataFrame, optional): River network lines.
        id_field (str, optional): Attribute with the basin names. Defaults to
            the row index.
        lulc_name (str, optional): Variable name of the land cover raster.
            Defaults to 'cn' (curve number for AMC II).
        compute (bool, optional): Run compute_params() on each basin.
            Defaults to True.
        **params_kwargs: Arguments for RiverBasin.compute_params (e.g.
            preprocess_rivers=True).

    Returns:
        list[RiverBasin]
    """
    from .basin import RiverBasin
    from .gis.vector import clip_vector

    if isinstance(basins, str):
        basins = gpd.read_file(basins)
    if isinstance(rivers, str):
        rivers = gpd.read_file(rivers)
    if isinstance(dem, str):
        dem = _read_raster(dem, 'elevation')
    if isinstance(lulc, str):
        lulc = _read_raster(lulc, lulc_name)
    if dem.rio.crs is None:
        raise ValueError('The DEM has no coordinate reference system')

    basins = basins.to_crs(dem.rio.crs)
    basins = basins[basins.geometry.notnull() & ~basins.geometry.is_empty]
    if id_field is not None:
        if id_field not in basins.columns:
            raise KeyError(f"id_field '{id_field}' not found. Available: "
                           f'{list(basins.columns)}')
        names = basins[id_field].astype(str).tolist()
    else:
        names = [str(i) for i in basins.index]
    if len(set(names)) != len(names):
        raise ValueError('Basin names must be unique')
    if rivers is not None:
        rivers = rivers.to_crs(dem.rio.crs)

    out = []
    for name, (_, row) in zip(names, basins.iterrows()):
        polygon = gpd.GeoDataFrame(geometry=[row.geometry], crs=basins.crs)
        geoms = polygon.geometry.values
        bdem = dem.rio.clip(geoms, drop=True)
        blulc = None if lulc is None else \
            lulc.rio.clip(geoms, drop=True)
        brivers = gpd.GeoDataFrame()
        if rivers is not None:
            brivers = clip_vector(rivers, polygon)
            brivers = brivers[brivers.geometry.geom_type.isin(
                ['LineString', 'MultiLineString'])]
        basin = RiverBasin(basin=polygon, dem=bdem, lulc=blulc, fid=name,
                           rivers=brivers)
        if compute:
            basin.compute_params(**params_kwargs)
        out.append(basin)
    return out


# ------------------------------ Model methods ------------------------------- #
def _registry(kind: str) -> dict:
    if kind == 'loss':
        from . import loss as module
        names = ['SCS', 'Horton', 'Philip', 'GreenAmpt']
    elif kind == 'transform':
        from . import transform as module
        names = ['SCS', 'Clark', 'Linsley', 'Gray']
    elif kind == 'baseflow':
        from . import baseflow as module
        names = ['Constant', 'Recession']
    else:
        raise ValueError(kind)
    return {n.lower(): getattr(module, n) for n in names}


def method_from_dict(kind: str, spec: dict) -> Any:
    """
    Build a loss / transform / baseflow method from a dictionary, e.g.
    {'method': 'Clark', 'X': 0.5}.

    Args:
        kind (str): 'loss', 'transform' or 'baseflow'.
        spec (dict): 'method' name (case insensitive) and its parameters.
    """
    spec = dict(spec)
    if 'method' not in spec:
        raise ValueError(f"[{kind}] needs a 'method' entry")
    name = str(spec.pop('method'))
    registry = _registry(kind)
    if name.lower() not in registry:
        options = [c.__name__ for c in registry.values()]
        raise ValueError(f"[{kind}] unknown method '{name}'. "
                         f'Options: {options}')
    try:
        return registry[name.lower()](**spec)
    except TypeError as e:
        raise ValueError(f'[{kind}] {name}: {e}') from e


def storm_from_dict(spec: dict) -> Any:
    """
    Build and compute a RainStorm from a dictionary:

        {'type': 'SCS_II24', 'timestep': 0.5, 'rain24': 100,
         'duration': 24, 'onset': 0, 'tail': 0, 'fit': {...}}

    'rain24' and 'duration' can be lists (extra storm dimensions).
    """
    from .meteo.storm import RainStorm
    spec = dict(spec)
    required = ['type', 'timestep', 'rain24', 'duration']
    missing = [k for k in required if k not in spec]
    if missing:
        raise ValueError(f'[storm] missing entries: {missing}')
    unknown = set(spec) - set(required) - {'onset', 'tail', 'fit'}
    if unknown:
        raise ValueError(f'[storm] unknown entries: {sorted(unknown)}')

    def dimension(value, name):
        # lists become a named dimension of the storm
        if np.ndim(value) == 0:
            return float(value)
        value = np.asarray(value, dtype=float)
        return xr.DataArray(value, dims=name, coords={name: value})

    storm = RainStorm(spec['type'], timestep=float(spec['timestep']),
                      rain24=dimension(spec['rain24'], 'rain24'))
    storm.fit(**spec.get('fit', {}))
    storm.compute(dimension(spec['duration'], 'duration'),
                  onset_time=spec.get('onset', 0),
                  tail_duration=spec.get('tail', 0))
    return storm

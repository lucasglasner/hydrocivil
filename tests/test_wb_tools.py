"""
Tests of the whitebox_workflows bridge (hydrocivil.wb_tools) and of the main
river extraction (hydrocivil.geomorphology.get_main_river).
"""
import numpy as np
import pytest
import shapely
import geopandas as gpd
from shapely.geometry import LineString, Point

from helpers import EXAMPLE_KINDS
from hydrocivil.geomorphology import get_main_river

wb_tools = pytest.importorskip('hydrocivil.wb_tools')
pytest.importorskip('whitebox_workflows')


# ------------------------------ get_main_river ------------------------------ #
@pytest.fixture
def toy_network():
    # Main stem A(0,30)->B(0,20)->C(0,10)->O(0,0); tributaries T1 (5 m) at B,
    # T2 (15 m) at C, both shorter than the upstream main stem.
    lines = [LineString([(0, 30), (0, 20)]),
             LineString([(0, 20), (0, 10)]),
             LineString([(0, 10), (0, 0)]),
             LineString([(5, 20), (0, 20)]),
             LineString([(15, 10), (0, 10)])]
    return gpd.GeoDataFrame(geometry=lines, crs=32719)


def test_main_river_toy(toy_network):
    main = get_main_river(toy_network, outlet=Point(0, -1))
    assert main.length.sum() == pytest.approx(30)
    # ordered from the source and digitized downstream
    assert shapely.get_coordinates(main.geometry.iloc[0])[0].tolist() \
        == [0, 30]
    assert shapely.get_coordinates(main.geometry.iloc[-1])[-1].tolist() \
        == [0, 0]


def test_main_river_toy_without_outlet(toy_network):
    assert get_main_river(toy_network).length.sum() == pytest.approx(30)


def test_main_river_independent_of_digitizing_direction(toy_network):
    flipped = toy_network.copy()
    flipped.geometry = shapely.reverse(np.asarray(flipped.geometry.values))
    main = get_main_river(flipped, outlet=Point(0, 0))
    assert main.length.sum() == pytest.approx(30)
    coords = shapely.get_coordinates(main.geometry.iloc[-1])
    assert coords[-1].tolist() == [0, 0]


def test_main_river_longest_tributary_wins(toy_network):
    # a 40 m tributary at C is longer than the 20 m main stem above C
    net = toy_network.copy()
    net.loc[4, 'geometry'] = LineString([(40, 10), (0, 10)])
    main = get_main_river(net, outlet=Point(0, 0))
    assert main.length.sum() == pytest.approx(50)


# ------------------------------- Data bridge -------------------------------- #
@pytest.fixture(scope='module')
def small_dem():
    from hydrocivil.resources import load_example_data
    return load_example_data('small')[2].squeeze(drop=True)


def test_raster_roundtrip_is_exact(small_dem):
    dem = small_dem.where(small_dem > small_dem.quantile(0.1))  # add NaNs
    back = wb_tools.wbRaster2xarray(wb_tools.xarray2wbRaster(dem))
    assert back.shape == dem.shape
    np.testing.assert_allclose(back.x, dem.x)
    np.testing.assert_allclose(back.y, dem.y)
    np.testing.assert_allclose(back.values, dem.values, equal_nan=True)
    assert back.rio.crs == dem.rio.crs


def test_vector_roundtrip():
    gdf = gpd.GeoDataFrame({'v': [1.5, 2.5]},
                           geometry=[LineString([(0, 0), (1, 1)]),
                                     LineString([(1, 1), (2, 0)])],
                           crs=32719)
    back = wb_tools.wbVector2geopandas(wb_tools.geopandas2wbVector(gdf))
    assert back.crs == gdf.crs
    assert len(back) == 2
    assert back.geometry.geom_equals_exact(gdf.geometry, 1e-9).all()


def test_unknown_flow_method(small_dem):
    with pytest.raises(ValueError):
        wb_tools.wbDEMpreprocess(small_dem, flow_method='nope')


# ------------------------------- Hydrology ---------------------------------- #
@pytest.fixture(scope='module')
def small_preprocessed(small_dem):
    return wb_tools.wbDEMpreprocess(small_dem, return_streams=True)


def test_preprocess_outputs(small_dem, small_preprocessed):
    rasters, streams = small_preprocessed
    assert {'elevation_nodeps', 'sink_depth', 'fdir', 'facc',
            'streams'} <= set(rasters.data_vars)
    assert rasters.rio.crs == small_dem.rio.crs
    np.testing.assert_allclose(rasters.x, small_dem.x)
    valid = small_dem.notnull()
    assert (rasters.elevation_nodeps.where(valid)
            >= small_dem.where(valid) - 1e-6).sum() == valid.sum()
    assert float(rasters.sink_depth.min()) >= 0
    # flow accumulation is a catchment area: it can not exceed the DEM area
    cell = abs(np.prod(small_dem.rio.resolution()))
    assert float(rasters.facc.max()) <= int(valid.sum()) * cell * 1.0001
    assert streams.crs == small_dem.rio.crs
    assert streams.strahler_order.min() >= 1


def test_streams_are_digitized_downstream(small_dem, small_preprocessed):
    _, streams = small_preprocessed
    geoms = np.asarray(streams.geometry.values)
    xy0 = shapely.get_coordinates(shapely.get_point(geoms, 0))
    xy1 = shapely.get_coordinates(shapely.get_point(geoms, -1))

    def z(xy):
        return small_dem.sel(x=xy[:, 0], y=xy[:, 1], method='nearest') \
            .values.diagonal()
    assert np.all(z(xy0) >= z(xy1))


def test_watershed_from_outlet():
    from make_baselines import build_basin
    wshed = build_basin('small')
    outlet = Point(wshed.geoparams.loc['outlet_x'].item(),
                   wshed.geoparams.loc['outlet_y'].item())
    mask = wb_tools.wbDEMwatershed(wshed.dem.elevation, outlet)
    cell = abs(np.prod(wshed.dem.elevation.rio.resolution()))
    area = float(mask.sum()) * cell / 1e6
    assert area == pytest.approx(wshed.geoparams.loc['area'].item(), rel=0.1)


# ------------------------------- RiverBasin --------------------------------- #
@pytest.mark.slow
@pytest.mark.parametrize('kind', EXAMPLE_KINDS)
def test_riverbasin_main_river(kind):
    from make_baselines import build_basin
    given = build_basin(kind)
    expected = given.geoparams.loc['mriverlen'].item()

    # main river of the given network does not depend on digitizing direction
    flipped = build_basin(kind)
    flipped.rivers = flipped.rivers.copy()
    geoms = np.asarray(flipped.rivers.geometry.values)
    flipped.rivers.geometry = [shapely.reverse(g) if i % 2 else g
                               for i, g in enumerate(geoms)]
    flipped.compute_params()
    assert flipped.geoparams.loc['mriverlen'].item() == \
        pytest.approx(expected)

    # DEM derived network
    derived = build_basin(kind)
    derived.compute_params(preprocess_rivers=True)
    mriverlen = derived.geoparams.loc['mriverlen'].item()
    assert 0 < mriverlen <= derived.rivers.length.sum() / 1e3
    assert {'facc', 'fdir', 'elevation_nodeps'} <= set(derived.dem.data_vars)
    # main river ends at the network outlet (largest flow accumulation)
    end = shapely.get_point(derived.main_river.geometry.iloc[-1], -1)
    facc = derived.dem.facc.sel(x=end.x, y=end.y, method='nearest')
    assert float(facc) >= 0.9 * float(derived.dem.facc.max())

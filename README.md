## hydrocivil: a package for hydrological methods in civil and environmental engineering

Typical tasks related to water resources and engineering require quick calculations of hydrological phenomena such as storm hyetographs, soil infiltration, flood hydrographs and flood routing through channels or reservoirs. hydrocivil performs these calculations, usually done in tedious spreadsheets, in a fast pythonic way. It gives the engineer tools to calculate hydrologic processes with the methods and techniques he/she deems convenient, such as different varieties of synthetic unit hydrographs, synthetic storms or basin geomorphometric parameters. The package is not intended to replace larger hydrological models (e.g. HEC-HMS), but to be a fast, customizable and automatic alternative for multi-basin calculations.

The package is largely oriented to Chilean national standards, however many methods originally come from the USA NRCS National Engineering Handbook.

Version 2.0 organizes the package like HEC-HMS: a `RiverBasin` characterizes the basin and loss, transform and baseflow methods are attached to it. It breaks compatibility with 1.x: see the [CHANGELOG](CHANGELOG.md) for the migration table.

## Features

| Component | Methods |
|---|---|
| Basin characterization (`RiverBasin`) | area, perimeter, outlet, centroid, elevations, slopes, main river (longest flow path), drainage density, curve number (AMC I/II/III), hypsometric curve, terrain exposure, snow limit clipping |
| GIS (`hydrocivil.gis`) | whitebox-workflows 2.x bridge: depression filling/breaching, flow direction and accumulation, stream network with Strahler order, watershed delineation from an outlet |
| Storms (`RainStorm`) | IDF/RDF curves, duration coefficients (Grunsky, Bell, Chilean gauges), SCS, Espíldora, Benítez, Varas, alternating block, triangular and scipy distribution hyetographs; N-dimensional (many rainfall amounts, durations, onsets) |
| Losses (`hydrocivil.loss`) | SCS curve number, Horton, Philip, Green-Ampt |
| Transform (`hydrocivil.transform`) | SCS, Clark, Linsley and Gray synthetic unit hydrographs (with Chilean DGA regional parameters) |
| Baseflow (`hydrocivil.baseflow`) | constant, exponential recession |
| Routing (`hydrocivil.routing`) | reservoirs (level pool) |
| Command line (`hydrocivil`) | basin parameters, storms and basin models from a TOML file |

## Installation

hydrocivil needs Python >= 3.12 and the geospatial stack (GDAL, rasterio, rioxarray, geopandas, shapely, networkx) plus [whitebox-workflows](https://www.whiteboxgeo.com/) 2.x. GDAL is easier to install with conda, so the recommended way is to create the environment from the given *.yml* and then install the package:

```shell
mamba env create -f hydrocivil.yml        # or: conda env create -f hydrocivil.yml
conda activate hydrocivil
pip install --no-deps hydrocivil
```

If the dependencies are already installed, `pip install hydrocivil` is enough. For development, clone the repository and install it in editable mode with `pip install --no-deps -e .`.

## Example Use

```python
from hydrocivil import RainStorm, RiverBasin, loss, transform
from hydrocivil.data import load_example_data
```

#### Compute basin properties

```python
# ---------------------- Load example data (or your own) --------------------- #

# from hydrocivil.gis.raster import read_raster
# dem = read_raster('/path/to/dem.tif', name='elevation')
# curvenumber = read_raster('path/to/cn.tif', name='cn')   # AMC II
# rivernetwork = gpd.read_file('path/to/rivers.shp')
# basin_polygon = gpd.read_file('path/to/basin.shp')
basin, rnetwork, dem, cn = load_example_data()

# Create RiverBasin object and compute properties
wshed = RiverBasin(fid='Example', basin=basin, dem=dem, rivers=rnetwork, lulc=cn)
wshed.compute_params()   # geomorphological parameters (SI units)
wshed.params_table()     # parameters with units and description
wshed.plot()             # basin polygon, DEM, outlet and main river
```

![png](image/wshed_plot_outputexample.png)

Without a river network, `wshed.compute_params(preprocess_rivers=True)` derives it from the DEM with whitebox-workflows. `wshed.geoparams` is an `xarray.Dataset` along a `basin` dimension, so the parameters of many basins can be joined with `hydrocivil.basin.concat_params`.

#### Create a hypothetical storm

```python
# A 100 mm, 24 hours, SCS type I storm with pulses every half an hour
storm = RainStorm('SCS_I24', timestep=0.5, rain24=100)
storm.fit(ref_pgauge='Grunsky')
storm.compute(target_duration=24)
storm.pr   # rainfall intensity (mm/hr); NaN at t=0, the storm onset
```

`rain24`, `target_duration` and `onset_time` also accept arrays (or named `xarray.DataArray`): the storm then gets one dimension per array and every result downstream keeps it.

#### Estimate the basin response (flood hydrograph)

As in HEC-HMS, the basin model is made of a loss method, a transform method and (optionally) a baseflow method attached to the basin:

```python
wshed.loss = loss.SCS(amc='III')      # basin mean curve number for wet conditions
wshed.transform = transform.SCS()     # 484 peak rate factor, SCS lag formula
# from hydrocivil import baseflow; wshed.baseflow = baseflow.Constant(2.0)

results = wshed.run(storm)  # xr.Dataset: pr, loss, pr_eff, q_direct, q_base, q
results.q.plot()
```

![png](image/example_storm.png)

![png](image/example_hydrograph.png)

Other methods: `loss.Horton(f0, fc, k)`, `loss.Philip(S, K)`, `loss.GreenAmpt(K, p, theta_s, psi)`, `transform.Clark(R=... or X=...)`, `transform.Linsley(dga=True)`, `transform.Gray(dga=True)`, `baseflow.Recession(q0, k)`. Parameters not given to a method are taken from the basin parameters.

## Example notebooks

The [examples](examples/) folder has executed notebooks (in Spanish) that walk through the package:

- [01_caracterizacion_cuencas](examples/01_caracterizacion_cuencas.ipynb): basin parameters, DEM derived river network, several basins, snow limit.
- [02_tormentas_diseno](examples/02_tormentas_diseno.ipynb): design storms, storm types and N-dimensional storms.
- [03_modelo_cuenca](examples/03_modelo_cuenca.ipynb): loss, transform and baseflow methods, `run`, comparison of unit hydrographs and loss methods.

## Command line interface

The same workflow is available from the terminal (`hydrocivil` or `python -m hydrocivil`):

```bash
# Geomorphological parameters of every polygon in a layer
hydrocivil params --basin basins.gpkg --id-field name --dem dem.tif --lulc cn.tif --rivers rivers.gpkg -o params.csv

# Design storm hyetograph(s)
hydrocivil storm --type SCS_II24 --timestep 0.5 --rain24 80 100 --duration 24 -o storm.csv

# Basin model described in a TOML file
hydrocivil run model.toml -o results.nc
```

A model file describes the basins, the storm and the methods (relative paths are relative to the model file):

```toml
[basins]
file = "basins.gpkg"        # one or many polygons
id_field = "name"
dem = "dem.tif"
lulc = "cn.tif"             # curve number for normal conditions (AMC II)
rivers = "rivers.gpkg"      # or preprocess_rivers = true

[storm]
type = "SCS_II24"
timestep = 0.5
rain24 = [80, 100]          # lists add a dimension to the results
duration = 24

[loss]
method = "SCS"
amc = "III"

[transform]
method = "Clark"
X = 0.5

[baseflow]                  # optional
method = "Constant"
q = 1.0

[output]
path = "results.nc"         # .nc (all variables) or .csv (streamflow)
```

`run` prints the peak flow and its time for every basin and storm.

## Development

```shell
python -m pytest                      # test suite (tests/)
python tests/make_baselines.py        # regenerate regression baselines (only for intended changes)
python docs/make_readme_figures.py    # regenerate the README figures
```

Regression baselines in `tests/data` hold the parameters and unit hydrographs of the four example basins; when a result changes on purpose, regenerate them and review the CSV diff in the same commit. Tests run on GitHub Actions for Linux and Windows.

## License

MIT

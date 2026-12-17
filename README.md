## hydrocivil: a package for hydrological methods in civil and enviromental engineering

Typical tasks related to water resources and engineering require quick calculations of hydrological phenomena such as: storm hyetographs, soil infiltration, flood hydrographs, flood routing through channels or reservoirs, etc. With this purpose in mind, the package is presented as an alternative to perform calculations that are usually done in tedious spreadsheets in a fast pythonic way. The purpose is to give tools to the engineer to calculate hydrologic processes with methods and techniques he/she deems convenient, such as different varieties of synthetic unit hydrographs, synthetic storms or basin geomorphometric parameters. The package isnt intended to be a replacement of larger hydrological models (e.g. HEC-HMS), but rather a fast customizable and automatic alternative for multi-basin calculations.

The package is largely oriented to Chilean national standards, however many methods originally come from the USA NCRS National Engineering Handbook.

## Dependencies

Before installing, check your environment for the following packages:

* numpy, pandas, scipy, matplotlib
* xarray, rasterio, rioxarray
* shapely, geopandas
* networkx
* whitebox_workflows

## Installation

The package can be installed via pip:

```shell
pip install --force-reinstall --no-deps hydrocivil
```

Or locally from a fresh enviroment using the given *.yml*:

```shell
conda create -n myenv
conda activate myenv
conda env update --file hydrocivil.yml --prune
```

## Example Use

```python
from hydrocivil import RainStorm, RiverBasin, loss, transform
from hydrocivil.data import load_example_data
import matplotlib.pyplot as plt
```

#### Compute basin properties

```python
# ---------------------- Load example data (or your own) --------------------- #

# dem = rxr.open_rasterio('/path/to/dem.tif')
# curvenumber = rxr.open_rasterio('path/to/cn.tif')
# rivernetwork = gpd.read_file('path/to/rivers.shp')
# basin_polygon = gpd.read_file('path/to/basin.shp')
basin, rnetwork, dem, cn = load_example_data()

# Create RiverBasin object and compute properties
wshed = RiverBasin(fid='Example', basin=basin, dem=dem, rivers=rnetwork, lulc=cn)
wshed.compute_params()  # <- compute geomorphological parameters (SI units)
wshed.plot() # Check results (e.g basin polygon, identified main river, etc)
```

    <Axes: title={'left': 'Example'}>

 ![png](image/wshed_plot_outputexample.png)

#### Create an hypothetical storm

```python
# Create a 100 milimeter, 24 hours duration, SCS type I storm with pulses every half an hour
storm = RainStorm('SCS_I24', timestep=0.5, rain24=100)
storm.fit(ref_pgauge='Grunsky')
storm.compute(target_duration=24)
storm.pr.to_series().plot(kind='bar', width=1, ec='k')
```

    <Axes: >

![png](image/example_storm.png)

#### Estimate the basin response (flood hydrograph)

As in HEC-HMS, the basin model is made of a loss method, a transform method
and (optionally) a baseflow method attached to the basin:

```python
# SCS curve number losses with the basin mean curve number for wet conditions
wshed.loss = loss.SCS(amc='III')
# SCS unit hydrograph (484 peak rate factor, SCS lag formula)
wshed.transform = transform.SCS()

results = wshed.run(storm)  # xr.Dataset: pr, loss, pr_eff, q_direct, q_base, q
results.q.plot()
```

    <Axes: >

![png](image/example_hydrograph.png)

## Command line interface

The same workflow is available from the terminal (`hydrocivil` or
`python -m hydrocivil`):

```bash
# Geomorphological parameters of every polygon in a layer
hydrocivil params --basin basins.gpkg --id-field name --dem dem.tif --lulc cn.tif --rivers rivers.gpkg -o params.csv

# Design storm hyetograph(s)
hydrocivil storm --type SCS_II24 --timestep 0.5 --rain24 80 100 --duration 24 -o storm.csv

# Basin model described in a TOML file
hydrocivil run model.toml -o results.nc
```

A model file describes the basins, the storm and the methods:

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

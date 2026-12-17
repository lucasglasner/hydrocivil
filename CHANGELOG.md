# Changelog

## 2.0.0

hydrocivil 2.0 restructures the package around a HEC-HMS like basin model and
breaks compatibility with 1.x.

### New
- Basin model: `RiverBasin` characterizes the basin; hydrological methods are
  attached to it and run with `RiverBasin.run(storm)`, which returns an
  `xr.Dataset` with `pr`, `loss`, `pr_eff`, `q_direct`, `q_base` and `q`
  (extra storm dimensions are kept).
  - `basin.loss`: `loss.SCS(amc=...)`, `loss.Horton`, `loss.Philip`,
    `loss.GreenAmpt`.
  - `basin.transform`: `transform.SCS`, `transform.Clark(R=... or X=...)`,
    `transform.Linsley(dga=True)`, `transform.Gray(dga=True)`.
  - `basin.baseflow`: `baseflow.Constant`, `baseflow.Recession`.
- Command line interface `hydrocivil` (`params`, `storm`, `run` with a TOML
  model file) and `hydrocivil.io.read_basins` for layers with many basins.
- `wb_tools` replaced by `gis.wbw` for whitebox-workflows 2.x:
  exact raster/vector exchange, `wbDEMwatershed` to delineate a basin from an
  outlet, Strahler order in DEM derived networks.
- `RiverBasin.geoparams` is an `xr.Dataset` with a `basin` dimension and
  units; `get_parameter`, `parameters`, `params_table`, `concat_params`.

### Fixed
- Storms always accumulate the rainfall they were built with; cumulative
  curves start at 0 and intensities / pulses are NaN at t=0.
- Unit hydrograph convolution of rates: hydrograph volume equals the
  effective rainfall for any time step.
- Antecedent moisture correction applied once; SCS lag formula uses the
  AMC II curve number.
- Main river independent of the digitizing direction of the network; faster
  graph building, clipping and imports.

### Breaking changes (migration from 1.x)
| 1.x | 2.0 |
|---|---|
| `RiverBasin(..., amc='wet')` | `basin.loss = loss.SCS(amc='III')` |
| `basin.infiltrate(pr, method='SCS')` | `basin.loss.compute(pr, basin)` or `basin.run(storm)` |
| `basin.SynthUnitHydro('SCS', timestep=dt)` + `basin.UnitHydro.convolve(pr_eff)` | `basin.transform = transform.SCS()`; `basin.run(storm)` |
| `basin.geoparams.loc['area', fid]` | `basin.get_parameter('area')` |
| `geoparams['cn']` (corrected by amc), `cn2` | `cn` (AMC II), `cn1`, `cn3` |
| `hydrocivil.resources` | `hydrocivil.data` |
| `hydrocivil.rain` | `hydrocivil.meteo` |
| `hydrocivil.watersheds` | `hydrocivil.basin` |
| `hydrocivil.unithydrographs` | `hydrocivil.transform` |
| `hydrocivil.surface` | `hydrocivil.loss`, `hydrocivil.landcover` |
| `hydrocivil.reservoirs`, `hydrocivil.channels` | `hydrocivil.routing` |
| `hydrocivil.misc` | `hydrocivil.gis.raster`, `gis.vector`, `utils` |
| `hydrocivil.geomorphology.get_main_river` | `hydrocivil.gis.rivers.get_main_river` |
| `hydrocivil.wb_tools` | `hydrocivil.gis.wbw` |
| `whitebox_workflows==1.3.5` | `whitebox-workflows>=2.0.6,<3` |
| default `flow_method='rho8'` | `'d8'` (deterministic) |

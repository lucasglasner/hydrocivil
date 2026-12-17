"""
hydrocivil command line interface.

    hydrocivil params --basin basins.gpkg --dem dem.tif [--lulc cn.tif]
                      [--rivers rivers.gpkg] [--id-field NAME] -o params.csv
    hydrocivil storm --type SCS_II24 --timestep 0.5 --rain24 100
                     --duration 24 -o storm.csv
    hydrocivil run model.toml [-o results.nc]

A model file (TOML) describes basins, storm and methods, e.g.:

    [basins]
    file = "basins.gpkg"        # one or many polygons
    id_field = "name"           # optional
    dem = "dem.tif"
    lulc = "cn.tif"             # optional, curve number (AMC II)
    rivers = "rivers.gpkg"      # optional
    preprocess_rivers = false   # derive the network from the DEM

    [storm]
    type = "SCS_II24"
    timestep = 0.5
    rain24 = [80, 100]          # a list adds a dimension
    duration = 24
    # onset = 0, tail = 0, fit = {ref_pgauge = "Grunsky"}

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
    path = "results.nc"         # .nc (all variables) or .csv (q)

Relative paths are relative to the model file.
"""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, List

if TYPE_CHECKING:
    import pandas as pd

EXIT_ERROR = 1


# --------------------------------- Writers ---------------------------------- #
def _flat_table(da) -> 'pd.DataFrame':
    """2D table of a DataArray: time in rows, other dims in columns."""
    other = [d for d in da.dims if d != 'time']
    if not other:
        return da.to_series().to_frame(da.name or 'value')
    df = da.transpose('time', *other).to_series().unstack(other)
    if len(other) == 1:
        df.columns = [f'{other[0]}={c}' for c in df.columns]
    else:
        df.columns = ['|'.join(f'{d}={v}' for d, v in zip(other, c))
                      for c in df.columns]
    return df


def _check_suffix(path: Path, allowed: tuple) -> str:
    suffix = path.suffix.lower()
    if suffix not in allowed:
        raise ValueError(f'{path}: output format must be one of {allowed}')
    return suffix


def write_params(basins: List[Any], path: Path) -> None:
    from .basin import concat_params
    import pandas as pd
    suffix = _check_suffix(path, ('.csv', '.nc'))
    if suffix == '.nc':
        concat_params(basins).to_netcdf(path)
        return
    tables = [b.params_table() for b in basins]
    table = pd.concat([t[[b.fid]] for t, b in zip(tables, basins)], axis=1)
    info = pd.concat([t[['units', 'description']] for t in tables])
    info = info[~info.index.duplicated()]
    table = table.join(info)
    table.index.name = 'parameter'
    table.to_csv(path)


def write_storm(storm: Any, path: Path) -> None:
    import xarray as xr
    suffix = _check_suffix(path, ('.csv', '.nc'))
    if suffix == '.nc':
        names = ['pr', 'pr_depth', 'pr_cum']
        xr.Dataset({n: getattr(storm, n) for n in names
                    if getattr(storm, n, None) is not None}).to_netcdf(path)
    else:
        _flat_table(storm.pr.rename('pr')).to_csv(path)


def write_results(results: Any, path: Path) -> None:
    suffix = _check_suffix(path, ('.csv', '.nc'))
    if suffix == '.nc':
        results.to_netcdf(path)
    else:
        _flat_table(results['q']).to_csv(path)


def peak_table(results: Any) -> 'pd.DataFrame':
    """Peak flow (m3/s) and its time (hr) for every basin and storm."""
    q = results['q']
    peaks = q.max('time').to_series().rename('qpeak_m3s')
    tpeak = q.fillna(-1).idxmax('time').to_series().rename('tpeak_hr')
    return peaks.to_frame().join(tpeak)


# -------------------------------- Commands ---------------------------------- #
def cmd_params(args: argparse.Namespace) -> None:
    from .io import read_basins
    basins = read_basins(args.basin, args.dem, lulc=args.lulc,
                         rivers=args.rivers, id_field=args.id_field,
                         preprocess_rivers=args.preprocess_rivers)
    if args.output:
        write_params(basins, Path(args.output))
        print(f'{len(basins)} basin(s) -> {args.output}')
    else:
        import pandas as pd
        print(pd.concat([b.parameters() for b in basins], axis=1)
              .to_string())


def cmd_storm(args: argparse.Namespace) -> None:
    from .io import storm_from_dict
    spec = {'type': args.type, 'timestep': args.timestep,
            'rain24': args.rain24 if len(args.rain24) > 1 else args.rain24[0],
            'duration': args.duration if len(args.duration) > 1
            else args.duration[0],
            'onset': args.onset, 'tail': args.tail}
    if args.ref_pgauge:
        spec['fit'] = {'ref_pgauge': args.ref_pgauge}
    storm = storm_from_dict(spec)
    if args.output:
        write_storm(storm, Path(args.output))
        print(f'storm -> {args.output}')
    else:
        print(_flat_table(storm.pr.rename('pr')).to_string())


def load_model(path: Path) -> dict:
    import tomllib
    with open(path, 'rb') as f:
        model = tomllib.load(f)
    for section in ('basins', 'storm', 'loss', 'transform'):
        if section not in model:
            raise ValueError(f'{path}: missing [{section}] section')
    known = {'basins', 'storm', 'loss', 'transform', 'baseflow', 'output'}
    unknown = set(model) - known
    if unknown:
        raise ValueError(f'{path}: unknown sections {sorted(unknown)}')
    return model


def run_model(model: dict, base_dir: Path = Path('.')) -> Any:
    """
    Run a model description (dictionary with the TOML structure) and return
    an xr.Dataset with the results of every basin along 'basin', plus the
    basin parameters.
    """
    import xarray as xr
    from .basin import concat_params
    from .io import method_from_dict, read_basins, storm_from_dict

    def resolve(p):
        return None if p is None else str((base_dir / p).resolve())

    spec = dict(model['basins'])
    for key in ('file', 'dem'):
        if key not in spec:
            raise ValueError(f"[basins] needs a '{key}' entry")
    options = {'preprocess_rivers', 'facc_threshold', 'carve_dist'}
    known = {'file', 'dem', 'lulc', 'rivers', 'id_field', 'lulc_name'}
    unknown = set(spec) - known - options
    if unknown:
        raise ValueError(f'[basins] unknown entries: {sorted(unknown)}')
    flow_kwargs = {k: spec[k] for k in ('facc_threshold', 'carve_dist')
                   if k in spec}
    basins = read_basins(resolve(spec['file']), resolve(spec['dem']),
                         lulc=resolve(spec.get('lulc')),
                         rivers=resolve(spec.get('rivers')),
                         id_field=spec.get('id_field'),
                         lulc_name=spec.get('lulc_name', 'cn'),
                         preprocess_rivers=spec.get('preprocess_rivers',
                                                    False),
                         flow_kwargs=flow_kwargs)
    storm = storm_from_dict(model['storm'])
    results = []
    for basin in basins:
        basin.loss = method_from_dict('loss', model['loss'])
        basin.transform = method_from_dict('transform', model['transform'])
        if 'baseflow' in model:
            basin.baseflow = method_from_dict('baseflow', model['baseflow'])
        results.append(basin.run(storm).expand_dims(basin=[basin.fid]))
    attrs = results[0].attrs
    out = xr.concat(results, dim='basin', join='outer',
                    combine_attrs='drop_conflicts')
    out.attrs = {k: v for k, v in attrs.items() if k != 'basin'}
    params = concat_params(basins)
    return out.merge(params.rename({v: f'param_{v}'
                                    for v in params.data_vars}))


def cmd_run(args: argparse.Namespace) -> None:
    path = Path(args.model)
    model = load_model(path)
    results = run_model(model, base_dir=path.parent)
    output = args.output or model.get('output', {}).get('path')
    if output:
        output = Path(output) if args.output else path.parent / output
        write_results(results, output)
        print(f'results -> {output}')
    print(peak_table(results).to_string())


# ---------------------------------- Parser ---------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    parser = argparse.ArgumentParser(
        prog='hydrocivil',
        description='Hydrological modelling of basins with simple methods '
                    'used in engineering practice.')
    parser.add_argument('--version', action='version',
                        version=f'hydrocivil {__version__}')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('params', help='geomorphological parameters of '
                                      'basins')
    p.add_argument('--basin', required=True,
                   help='vector file with basin polygon(s)')
    p.add_argument('--dem', required=True, help='DEM raster')
    p.add_argument('--lulc', help='curve number raster (AMC II)')
    p.add_argument('--rivers', help='river network vector file')
    p.add_argument('--id-field', help='attribute with the basin names')
    p.add_argument('--preprocess-rivers', action='store_true',
                   help='derive the river network from the DEM '
                        '(whitebox_workflows)')
    p.add_argument('-o', '--output', help='output file (.csv or .nc)')
    p.set_defaults(func=cmd_params)

    p = sub.add_parser('storm', help='design storm hyetograph')
    p.add_argument('--type', required=True,
                   help='storm type, e.g. SCS_II24, G2_Espildora1979, '
                        'alternating_block, norm')
    p.add_argument('--timestep', type=float, required=True,
                   help='time step (hours)')
    p.add_argument('--rain24', type=float, nargs='+', required=True,
                   help='24 hour rainfall (mm); several values allowed')
    p.add_argument('--duration', type=float, nargs='+', required=True,
                   help='storm duration (hours); several values allowed')
    p.add_argument('--onset', type=float, default=0,
                   help='storm onset time (hours)')
    p.add_argument('--tail', type=float, default=0,
                   help='dry time added after the storm (hours)')
    p.add_argument('--ref-pgauge',
                   help='duration coefficients (e.g. Grunsky, Bell or a '
                        'gauge name)')
    p.add_argument('-o', '--output', help='output file (.csv or .nc)')
    p.set_defaults(func=cmd_storm)

    p = sub.add_parser('run', help='run a basin model file (TOML)')
    p.add_argument('model', help='model file (.toml)')
    p.add_argument('-o', '--output',
                   help='output file (.nc or .csv); overrides [output]')
    p.set_defaults(func=cmd_run)
    return parser


def main(argv: List[str] = None) -> int:
    import warnings
    parser = build_parser()
    args = parser.parse_args(argv)
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    try:
        args.func(args)
    except (ValueError, KeyError, TypeError, FileNotFoundError,
            RuntimeError) as e:
        message = e.args[0] if isinstance(e, KeyError) and e.args else e
        print(f'hydrocivil: error: {message}', file=sys.stderr)
        return EXIT_ERROR
    return 0


if __name__ == '__main__':
    sys.exit(main())

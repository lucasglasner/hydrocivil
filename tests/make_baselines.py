"""
Regenerate the regression baselines used by test_riverbasin.py.

Run from the repository root only when a change in results is intended:

    python tests/make_baselines.py

and review the diff of tests/data/*.csv before committing.
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings('ignore')

from helpers import DATA_DIR, EXAMPLE_KINDS, lapack_works  # noqa: E402
from hydrocivil import RiverBasin  # noqa: E402
from hydrocivil.resources import load_example_data  # noqa: E402

UH_METHODS = {'SCS': {}, 'Clark': {'X': 0.5}, 'Linsley': {'DGAChileParams': True},
              'Gray': {'DGAChileParams': True}}


def build_basin(kind: str) -> RiverBasin:
    basin, rivers, dem, cn = load_example_data(kind)
    wshed = RiverBasin(fid=kind, basin=basin, dem=dem, rivers=rivers,
                       lulc=cn, amc='wet')
    wshed.compute_params()
    return wshed


def main():
    DATA_DIR.mkdir(exist_ok=True)
    geoparams, snow, uh = {}, {}, {}
    for kind in EXAMPLE_KINDS:
        wshed = build_basin(kind)
        geoparams[kind] = wshed.geoparams[kind]

        snowy = wshed.copy()
        snowy.update_snowlimit(wshed.geoparams.loc['hmean', kind])
        snow[kind] = snowy.geoparams[kind]

        if lapack_works():
            for method, kwargs in UH_METHODS.items():
                try:
                    wshed.SynthUnitHydro(method, timestep=0.5, **kwargs)
                    params = wshed.UnitHydro.params
                    for key, val in params.items():
                        uh[(kind, method, key)] = val
                except Exception as e:  # outside the method's domain
                    print(f'{kind} {method}: {type(e).__name__}: {e}')
        print(f'{kind}: done')

    pd.DataFrame(geoparams).to_csv(DATA_DIR / 'baseline_geoparams.csv')
    pd.DataFrame(snow).to_csv(DATA_DIR / 'baseline_snowlimit_hmean.csv')
    if uh:
        s = pd.Series(uh, name='value')
        s.index.names = ['kind', 'method', 'param']
        s.to_csv(DATA_DIR / 'baseline_unithydrographs.csv')
    else:
        print('LAPACK not working: unit hydrograph baseline not generated')


if __name__ == '__main__':
    main()

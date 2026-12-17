'''
 hydrocivil: a package for hydrological methods in civil and enviromental engineering.
 For more information see: https://github.com/lucasglasner/hydrocivil

 Author: Lucas Glasner (lgvivanco96@gmail.com)
 Create Time: 2024-09-DD 16:42:58
 Modified by: Lucas Glasner, 
 Modified time: 2024-10-DD 18:49:12
 Dependencies: numpy, pandas, scipy, matplotlib, rioxarray, rasterio, xarray,
 shapely, geopandas, networkx, whitebox_workflows.
'''


import importlib
from typing import Any, List

# Submodules and classes are imported lazily (PEP 562) so that
# "import hydrocivil" is fast and heavy dependencies (rioxarray, scipy,
# networkx, matplotlib, whitebox_workflows) load only when needed.
_SUBMODULES = {
    # Model components
    'basin', 'landcover', 'geomorphology', 'meteo', 'loss', 'transform',
    'baseflow', 'routing', 'gis',
    # Utilities
    'data', 'utils', 'web', 'global_vars', 'graphical',
}

_CLASSES = {
    'Terrain': 'basin',
    'RiverBasin': 'basin',
    'LandSurface': 'landcover',
    'IDF': 'meteo.idf',
    'RainStorm': 'meteo.storm',
    'InfiltrationModel': 'loss.model',
    'LumpedUnitHydrograph': 'transform.unithydrograph',
    'Reservoir': 'routing.reservoir',
    'RiverReach': 'routing.reach',
}


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        module = importlib.import_module(f'.{name}', __name__)
    elif name in _CLASSES:
        module = importlib.import_module(f'.{_CLASSES[name]}', __name__)
        module = getattr(module, name)
    else:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = module  # cache for next access
    return module


def __dir__() -> List[str]:
    return sorted(list(globals()) + list(_SUBMODULES) + list(_CLASSES))


__version__ = "1.2.0"
__author__ = "Lucas Glasner"
__email__ = "lgvivanco96@gmail.com"
__license__ = "MIT"

__all__: List[str] = [
    'Terrain',
    'LandSurface',
    'IDF',
    'InfiltrationModel',
    'RiverBasin',
    'LumpedUnitHydrograph',
    'RainStorm',
    'Reservoir',
    'RiverReach',
]

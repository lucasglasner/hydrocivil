"""
Transform methods: effective rainfall -> direct runoff through synthetic unit
hydrographs.

Methods to attach to a basin (``basin.transform = ...``): SCS, Clark,
Linsley, Gray.
"""

from .base import TransformMethod
from .scs import SCS, SUH_SCS
from .clark import Clark, SUH_Clark
from .linsley import Linsley, SUH_Linsley
from .gray import Gray, SUH_Gray
from .unithydrograph import LumpedUnitHydrograph

__all__ = [
    'TransformMethod',
    'SCS',
    'Clark',
    'Linsley',
    'Gray',
    'LumpedUnitHydrograph',
    'SUH_SCS',
    'SUH_Clark',
    'SUH_Linsley',
    'SUH_Gray',
]

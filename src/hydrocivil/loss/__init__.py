"""
Loss (infiltration) methods.

Methods to attach to a basin (``basin.loss = ...``): SCS, Horton, Philip,
GreenAmpt.
"""

from .base import LossMethod
from .scs import (SCS, cn_correction, SCS_MaximumRetention,
                  SCS_EffectiveRainfall, SCS_Abstractions,
                  SCS_EquivalentCurveNumber)
from .horton import Horton, Horton_Abstractions, Horton_EffectiveRainfall
from .philip import Philip, Philip_Abstractions, Philip_EffectiveRainfall
from .greenampt import (GreenAmpt, GreenAmpt_Abstractions,
                        GreenAmpt_EffectiveRainfall)
from .model import InfiltrationModel

__all__ = [
    'LossMethod',
    'SCS',
    'Horton',
    'Philip',
    'GreenAmpt',
    'InfiltrationModel',
    'cn_correction',
    'SCS_MaximumRetention',
    'SCS_EffectiveRainfall',
    'SCS_Abstractions',
    'SCS_EquivalentCurveNumber',
    'Horton_Abstractions',
    'Horton_EffectiveRainfall',
    'Philip_Abstractions',
    'Philip_EffectiveRainfall',
    'GreenAmpt_Abstractions',
    'GreenAmpt_EffectiveRainfall',
]

"""
Loss (infiltration) methods.
"""

from .scs import cn_correction, SCS_MaximumRetention, SCS_EffectiveRainfall, SCS_Abstractions, SCS_EquivalentCurveNumber
from .horton import Horton_Abstractions, Horton_EffectiveRainfall
from .philip import Philip_Abstractions, Philip_EffectiveRainfall
from .greenampt import GreenAmpt_Abstractions, GreenAmpt_EffectiveRainfall
from .model import InfiltrationModel

__all__ = [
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

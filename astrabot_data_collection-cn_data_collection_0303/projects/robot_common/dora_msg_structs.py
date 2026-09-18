"""
Stores messages structures for Dora, e.g. action meta, etc.
"""

from dataclasses import dataclass
from robot_common.data_structs import DictStruct
from typing import Tuple


@dataclass
class ActionMessageMeta(DictStruct):
    """
    Meta data for the action message.
    """
    action_steps: int = None
    is_valid: bool = True


@dataclass
class HighDimArrayMessageMeta(DictStruct):
    """
    Meta data for the high dim array message.
    """
    shape: Tuple[int, ...] = None
    dtype: str = None

"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-14 10:00:00
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-20 15:16:01
FilePath: /rndcode/projects/robot_data_collection/umi/hardware/transform.py
Description:
"""

import draccus
from dataclasses import dataclass, field
import numpy as np


@dataclass
class BaseFixedTransform(draccus.ChoiceRegistry):
    T_left_finger_to_tag: np.ndarray  # 4x4
    T_right_finger_to_tag: np.ndarray  # 4x4
    T_ee_to_middle_gripper_tag: np.ndarray  # 4x4


@BaseFixedTransform.register_subclass("quest_umi_left_transform")
@dataclass
class QuestUmiLeftTransform(BaseFixedTransform):
    T_left_finger_to_tag: np.ndarray = field(
        default_factory=lambda: np.array(
            [[1, 0, 0, 22.0], [0, 1, 0, 114.0], [0, 0, 1, -15.0], [0, 0, 0, 1]]
        )
    )
    T_right_finger_to_tag: np.ndarray = field(
        default_factory=lambda: np.array(
            [[1, 0, 0, -22.0], [0, 1, 0, 114.0], [0, 0, 1, -15.0], [0, 0, 0, 1]]
        )
    )
    T_ee_to_middle_gripper_tag: np.ndarray = field(
        default_factory=lambda: np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        )
    )


@BaseFixedTransform.register_subclass("quest_umi_right_transform")
@dataclass
class QuestUmiRightTransform(BaseFixedTransform):
    T_left_finger_to_tag: np.ndarray = field(
        default_factory=lambda: np.array(
            [[1, 0, 0, 22.0], [0, 1, 0, 114.0], [0, 0, 1, -15.0], [0, 0, 0, 1]]
        )
    )
    T_right_finger_to_tag: np.ndarray = field(
        default_factory=lambda: np.array(
            [[1, 0, 0, -22.0], [0, 1, 0, 114.0], [0, 0, 1, -15.0], [0, 0, 0, 1]]
        )
    )
    T_ee_to_middle_gripper_tag: np.ndarray = field(
        default_factory=lambda: np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        )
    )

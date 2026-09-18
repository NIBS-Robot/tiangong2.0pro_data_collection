"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-14 10:00:00
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-02 20:03:50
FilePath: /rndcode/projects/robot_data_collection/umi/hardware/gripper.py
Description:
"""

import draccus
from dataclasses import dataclass, field


@dataclass
class BaseGripper(draccus.ChoiceRegistry):
    gripper_action_max: float
    gripper_action_min: float
    gripper_width_max: float
    gripper_width_min: float

    def get_gripper_width(self, gripper_action: float) -> float:
        """Get the gripper width from gripper action.

        Maps gripper_action from [gripper_action_min, gripper_action_max]
        to gripper_width [gripper_width_max, gripper_width_min] (inverse mapping).
        """
        # Normalize action to [0, 1] range
        normalized_action = (gripper_action - self.gripper_action_min) / (
            self.gripper_action_max - self.gripper_action_min
        )
        # Map to width (inverse: action=1 -> width_min, action=0 -> width_max)
        return self.gripper_width_min + (
            self.gripper_width_max - self.gripper_width_min
        ) * (1 - normalized_action)

    def get_gripper_action(self, gripper_width: float) -> float:
        """Get the gripper action from gripper width.

        Maps gripper_width from [gripper_width_min, gripper_width_max]
        to gripper_action [gripper_action_max, gripper_action_min] (inverse mapping).
        """
        # Normalize width to [0, 1] range
        normalized_width = (gripper_width - self.gripper_width_min) / (
            self.gripper_width_max - self.gripper_width_min
        )
        # Map to action (inverse: width=1 -> action_min, width=0 -> action_max)
        return self.gripper_action_min + (
            self.gripper_action_max - self.gripper_action_min
        ) * (1 - normalized_width)


# @BaseGripper.register_subclass("umi_gripper")
# @dataclass
# class UmiGripper(BaseGripper):
#     gripper_action_max: float = field(default=1.0)
#     gripper_action_min: float = field(default=0.0)
#     gripper_width_max: float = field(default=85.0)
#     gripper_width_min: float = field(default=0.0)
#     gripper_tag_offset: float = field(default=42.0)
#     gripper_tag_width_factor: float = field(default=127 / 85)
@BaseGripper.register_subclass("umi_gripper")
@dataclass
class UmiGripper(BaseGripper):
    gripper_action_max: float = field(default=1.0)
    gripper_action_min: float = field(default=0.0)
    # gripper_width_max: float = field(default=80.0)
    gripper_width_max: float = field(default=88.0)
    gripper_width_min: float = field(default=0.0)
    # gripper_tag_offset: float = field(default=38.0)
    gripper_tag_offset: float = field(default=42.0)
    # gripper_tag_width_factor: float = field(default=118 / 80)
    gripper_tag_width_factor: float = field(default=130 / 88)



@BaseGripper.register_subclass("wsg_gripper")
@dataclass
class WsgGripper(BaseGripper):
    gripper_action_max: float = field(default=1.0)
    gripper_action_min: float = field(default=0.0)
    gripper_width_max: float = field(default=110.0)
    gripper_width_min: float = field(default=0.0)


@BaseGripper.register_subclass("xarm_gripper")
@dataclass
class XarmGripper(BaseGripper):
    gripper_action_max: float = field(default=1.0)
    gripper_action_min: float = field(default=0.0)
    gripper_width_max: float = field(default=85.0)
    gripper_width_min: float = field(default=0.0)


if __name__ == "__main__":
    gripper = UmiGripper()
    print(gripper.get_gripper_width(0))
    print(gripper.get_gripper_width(1))
    print(gripper.get_gripper_action(85))
    print(gripper.get_gripper_action(0))

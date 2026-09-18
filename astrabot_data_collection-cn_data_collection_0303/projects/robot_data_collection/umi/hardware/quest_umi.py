"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-14 10:00:00
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-03 00:36:07
FilePath: /rndcode/projects/robot_data_collection/umi/hardware/quest_umi.py
Description:
"""

import draccus
from dataclasses import dataclass, field
from robot_data_collection.umi.hardware.gripper import (
    BaseGripper,
    UmiGripper,
    # XarmGripper,
)
from robot_data_collection.umi.hardware.camera import (
    BaseCamera,
    LeftCamera,
    RightCamera,
)
from robot_data_collection.umi.hardware.tag import (
    BaseArucoTag,
    LeftArucoTag,
    RightArucoTag,
)
from robot_data_collection.umi.hardware.transform import (
    BaseFixedTransform,
    QuestUmiLeftTransform,
    QuestUmiRightTransform,
)


@dataclass
class QuestUmi(draccus.ChoiceRegistry):
    gripper: BaseGripper = field(default=None)
    camera: BaseCamera = field(default=None)
    tag_left: BaseArucoTag = field(default=None)
    tag_right: BaseArucoTag = field(default=None)
    fixed_transform: BaseFixedTransform = field(default=None)

    def __post_init__(self):
        self.T_tag_to_camera = None
        self.T_ee_to_camera = None
        self.gripper_width = self.gripper.gripper_width_max

    def get_gripper_width(self, gripper_action: float) -> float:
        return self.gripper.get_gripper_width(gripper_action)

    def get_gripper_action(self, gripper_width: float) -> float:
        return self.gripper.get_gripper_action(gripper_width)

    def get_camera_info(self, image_width: int, image_height: int) -> dict:
        return self.camera.get_camera_info(image_width, image_height)

    def get_left_tag_info(self) -> dict:
        return self.tag_left.get_tag_info()

    def get_right_tag_info(self) -> dict:
        return self.tag_right.get_tag_info()

    def get_fixed_transform(self) -> BaseFixedTransform:
        return self.fixed_transform


@QuestUmi.register_subclass("quest_umi_left")
@dataclass
class QuestUmiLeft(QuestUmi):
    gripper: BaseGripper = field(default_factory=lambda: UmiGripper())
    camera: BaseCamera = field(default_factory=lambda: LeftCamera())
    tag_left: BaseArucoTag = field(default_factory=lambda: LeftArucoTag(tag_id=0))
    tag_right: BaseArucoTag = field(default_factory=lambda: RightArucoTag(tag_id=1))
    fixed_transform: BaseFixedTransform = field(
        default_factory=lambda: QuestUmiLeftTransform()
    )


@QuestUmi.register_subclass("quest_umi_right")
@dataclass
class QuestUmiRight(QuestUmi):
    gripper: BaseGripper = field(default_factory=lambda: UmiGripper())
    camera: BaseCamera = field(default_factory=lambda: RightCamera())
    tag_left: BaseArucoTag = field(default_factory=lambda: LeftArucoTag(tag_id=6))
    tag_right: BaseArucoTag = field(default_factory=lambda: RightArucoTag(tag_id=7))
    fixed_transform: BaseFixedTransform = field(
        default_factory=lambda: QuestUmiRightTransform()
    )

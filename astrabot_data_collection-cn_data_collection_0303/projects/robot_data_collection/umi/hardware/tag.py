"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-14 10:00:00
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-14 10:00:00
FilePath: /rndcode/projects/robot_data_collection/umi/hardware/tag.py
Description:
"""

import cv2
import draccus
from dataclasses import dataclass, field


@dataclass
class BaseArucoTag(draccus.ChoiceRegistry):
    aruco_type: str = field(default="DICT_4X4_50")
    tag_size: float = field(default=16.0)  # mm
    tag_id: int = field(default=0)  # 0-1000

    def get_tag_info(self) -> dict:
        return {
            "tag_id": self.tag_id,
            "tag_size": self.tag_size,
            "aruco_type": self.aruco_type,
        }


@BaseArucoTag.register_subclass("left_aruco_tag")
@dataclass
class LeftArucoTag(BaseArucoTag):
    aruco_type: str = field(default="DICT_4X4_50")
    tag_size: float = field(default=16.0)  # mm
    tag_id: int = field(default=0)  # 0-1000


@BaseArucoTag.register_subclass("right_aruco_tag")
@dataclass
class RightArucoTag(BaseArucoTag):
    aruco_type: str = field(default="DICT_4X4_50")
    tag_size: float = field(default=16.0)  # mm
    tag_id: int = field(default=1)  # 0-1000


if __name__ == "__main__":
    from robot_data_collection.umi.common.cv_utils import visual_tag_frame

    visual_tag_frame()

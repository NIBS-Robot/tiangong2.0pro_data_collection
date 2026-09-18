"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-25 19:01:20
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-02 20:27:57
FilePath: /rndcode/projects/robot_data_collection/umi/common/state_utils.py
Description: This file contains the utils for action conversion at quest-umi

"""

import numpy as np
from robot_common.data_types import RotationRepr
from robot_common.utils.transform_util import Transform, Rotation


def quest_state_to_umi_state(
    quest_state: np.ndarray,
    from_repr: RotationRepr = RotationRepr.QUAT,
    to_repr: RotationRepr = RotationRepr.QUAT,
) -> np.ndarray:
    """
    Convert the umi state (x, y, z, euler/rotation_6d, gripper_states) in umi gripper frame
    to the robot state (x, y, z, euler/rotation_6d, gripper_states) in robot gripper frame.
    """
    assert from_repr in RotationRepr, "Invalid rotation representation"
    assert to_repr in RotationRepr, "Invalid rotation representation"

    umi_state = np.concatenate(
        [quest_state[:3] * 1000.0, quest_state[3:]]
    )  # convert to mm

    # umi action is in the base frame.
    tf_umi = Transform.from_rep(
        tf=umi_state[:7],
        from_rep=from_repr,
    )

    # calculate the fix frame transform from the quest frame to the robot frame.
    fixed_tf_to_ee = Transform(
        rotation=Rotation.from_euler(
            seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
        ),
        translation=np.zeros(3),
    )

    # calculate the robot action in the base frame
    tf_robot = tf_umi * fixed_tf_to_ee.inverse()

    # Convert to rotation representation
    robot_state = tf_robot.to_rep(to_rep=to_repr)

    # keep the gripper state
    robot_state = np.concatenate([robot_state, umi_state[7:]])

    return robot_state

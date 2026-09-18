"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-25 19:01:20
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-13 15:43:04
FilePath: /rndcode/projects/robot_data_collection/scripts/umi_data_utils.py
Description:

"""

import numpy as np
from robot_common.utils.transform_util import Transform, Rotation
from robot_common.data_types import RotationRepr


def quest_action_to_umi_action(quest_action: np.ndarray) -> np.ndarray:
    """
    Convert the quest action (x, y, z, euler/rotation_6d, gripper_states) in quest gripper frame
    to the umi action (x, y, z, euler/rotation_6d, gripper_states) in umi gripper frame.

    Args:
        quest_action (np.ndarray): The quest action in quest gripper frame.

    Returns:
    """

    # change the quest action to the umi action
    # xarm needs mm.
    quest_action_converted = np.concatenate(
        [quest_action[:3] * 1000.0, quest_action[3:]]
    )
    return quest_action_converted


def umi_action_to_robot_action(
    umi_action: np.ndarray, data_type: str = "quat"
) -> np.ndarray:
    """
    Convert the umi action (x, y, z, euler/rotation_6d, gripper_states) in umi gripper frame
    to the robot action (x, y, z, euler/rotation_6d, gripper_states) in robot gripper frame.
    """
    assert data_type in ["euler", "rotation_6d", "quat", "test"], "Invalid data type"

    if data_type == "euler":
        # change the umi action to tf
        umi_action_translation = umi_action[:3]
        umi_action_rotation = umi_action[3:6]
        tf_umi = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=umi_action_rotation[[2, 1, 0]], degrees=True
            ),
            translation=umi_action_translation,
        )

        # calculate the fix frame transform
        fixed_tf_to_ee = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
            ),
            translation=np.zeros(3),
        )

        # calculate the robot action with change of frame
        tf_robot = tf_umi * fixed_tf_to_ee.inverse()

        target_robot_ee = tf_robot.to_rep(
            to_rep=RotationRepr.EULER, seq="ZYX", degrees=True, euler_in_rpy=True
        )

        # keep the gripper state
        robot_action = np.concatenate([target_robot_ee, umi_action[6:]])

    elif data_type == "rotation_6d":
        umi_action_translation = umi_action[:3]
        umi_action_rotation = umi_action[3:9]

        # Create transform from umi action using from_rep method
        tf_umi = Transform.from_rep(
            tf=np.concatenate([umi_action_translation, umi_action_rotation]),
            from_rep=RotationRepr.ROTATION_6D,
        )

        # calculate the fix frame transform
        fixed_tf_to_ee = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
            ),
            translation=np.zeros(3),
        )

        # calculate the robot action with change of frame
        tf_robot = tf_umi * fixed_tf_to_ee.inverse()

        # Convert to rotation_6d representation
        robot_action = tf_robot.to_rep(to_rep=RotationRepr.ROTATION_6D)

        # keep the gripper state
        robot_action = np.concatenate([robot_action, umi_action[9:]])

    elif data_type == "test":
        umi_action_translation = umi_action[:3]
        umi_action_rotation = umi_action[3:9]

        # Create transform from umi action using from_rep method
        tf_umi = Transform.from_rep(
            tf=np.concatenate([umi_action_translation, umi_action_rotation]),
            from_rep=RotationRepr.ROTATION_6D,
        )

        # calculate the fix frame transform
        fixed_tf_to_ee = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
            ),
            translation=np.zeros(3),
        )

        # calculate the robot action with change of frame
        tf_robot = tf_umi * fixed_tf_to_ee.inverse()

        target_robot_ee = tf_robot.to_rep(
            to_rep=RotationRepr.EULER, seq="ZYX", degrees=True, euler_in_rpy=True
        )

        # keep the gripper state
        robot_action = np.concatenate([target_robot_ee, umi_action[9:]])

    elif data_type == "quat":
        # umi action is in the base frame.
        tf_umi = Transform.from_rep(
            tf=umi_action[:7],
            from_rep=RotationRepr.QUAT,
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

        # Convert to quat representation
        robot_action = tf_robot.to_rep(to_rep=RotationRepr.QUAT)

        # keep the gripper state
        robot_action = np.concatenate([robot_action, umi_action[7:]])

    return robot_action

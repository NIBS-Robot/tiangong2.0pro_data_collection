"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 21:44:23
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-13 16:44:40
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/xarm_robot_configs.py
Description:
1. Xarm related configs.
"""

from dataclasses import dataclass, field
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_types import FeatureType, RotationRepr, PoseControlRepr
from robot_common.constants import (
    OBS_IMAGE_PREFIX,
    # OBS_STATE_PREFIX,
    OBS_STATE_JOINT,
    OBS_STATE_POSE,
    OBS_STATE_GRIPPER,
    ACTION_PREFIX,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
)
from robot_common.data_types import ActionType
from robot_common.robot_setups.robot_configs import RobotConfig


@RobotConfig.register_subclass("xarm_wsg")
@dataclass(frozen=True)
class XarmWsgConfig(RobotConfig):
    """
    Single Xarm with WSG gripper.
    TODO: How to handle different control modes for the same robot, i.e. joint and pose control?
    """

    # ip: str = "192.168.10.239"
    # gripper_ip: str = "192.168.10.240"
    # gripper_port: int = 1000
    # control_class: str = "robot_learning.robot.xarm.control.xarm_wsg_robot.XarmWsgRobot"
    # Observations comming out of this robot config.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{'gopro'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{'d455'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            OBS_STATE_JOINT: PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            OBS_STATE_POSE: PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                rep=RotationRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(6,),
                fps=50,
            ),
            OBS_STATE_GRIPPER: PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
        }
    )
    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,  # TODO: Deprecate this.
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(7,),
                fps=200,
            )
        }
    )
    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}": OBS_STATE_POSE,
        }
    )


# @RobotConfig.register_subclass("xarm_wsg_joint")
# @dataclass(frozen=True)
# class XarmWsgJointConfig(RobotConfig):
#     """
#     Single Xarm with WSG gripper.
#     TODO: How to handle different control modes for the same robot, i.e. joint and pose control?
#     """

#     # ip: str = "192.168.10.239"
#     # gripper_ip: str = "192.168.10.240"
#     # gripper_port: int = 1000
#     # control_class: str = "robot_learning.robot.xarm.control.xarm_wsg_robot.XarmWsgRobot"
#     # Observations comming out of this robot config.
#     _obs_features: dict[str, PolicyFeatureMeta] = field(
#         default_factory=lambda: {
#             f"{OBS_IMAGE_PREFIX}_{'gopro'}": PolicyFeatureMeta(
#                 dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
#             ),
#             f"{OBS_IMAGE_PREFIX}_{'d455'}": PolicyFeatureMeta(
#                 dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
#             ),
#             OBS_STATE_JOINT: PolicyFeatureMeta(
#                 dtype=FeatureType.STATE, shape=(7,), fps=50
#             ),
#             OBS_STATE_POSE: PolicyFeatureMeta(
#                 dtype=FeatureType.STATE,
#                 rep=RotationRepr.EULER,
#                 rep_kwargs={
#                     "seq": "ZYX",
#                     "degrees": False,
#                     "euler_in_rpy": True,
#                 },
#                 shape=(6,), fps=50
#             ),
#             OBS_STATE_GRIPPER: PolicyFeatureMeta(
#                 dtype=FeatureType.STATE, shape=(1,), fps=50
#             ),
#         }
#     )
#     # Desired action input to robot.
#     _actions: dict[str, PolicyFeatureMeta] = field(
#         default_factory=lambda: {
#             f"{ACTION_PREFIX}": PolicyFeatureMeta(
#                 dtype=ActionType.JOINT,
#                 shape=(7,),
#                 fps=200,
#             )
#         }
#     )


# TODO: Dual xarm can be created by using double single xarm configs.
@RobotConfig.register_subclass("xarm_dual")
@dataclass(frozen=True)
class XarmDualConfig(RobotConfig):
    """
    Dual Xarm with stock gripper.
    """

    # ip_left: str = "192.168.10.239"
    # ip_right: str = "192.168.10.240"
    # control_class: str = "robot_learning.robot.xarm.control.xarm_wsg_robot.XarmWsgRobot"
    # Observations comming out of this robot config.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_{'wrist'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'wrist'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{'right_eye'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{'left_eye'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{'chest'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_POSE}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                rep=RotationRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(6,),
                fps=50,
            ),
            f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                rep=RotationRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(6,),
                fps=50,
            ),
            f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
            f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
        }
    )
    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(7,),
                fps=200,
            ),
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(7,),
                fps=200,
            ),
        }
    )
    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": f"{ACTION_PREFIX}_{LEFT_SUFFIX}",
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
        }
    )


@RobotConfig.register_subclass("xarm_mobile_dual")
@dataclass(frozen=True)
class XarmMobileDualConfig(RobotConfig):
    """
    Dual Xarm with WSG gripper and mobile base.
    """

    # ip_left: str = "192.168.10.239"
    # ip_right: str = "192.168.10.240"
    # control_class: str = "robot_learning.robot.xarm.control.xarm_wsg_robot.XarmWsgRobot"

    # Observations comming out of this robot config.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            # f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_{'wrist'}": PolicyFeatureMeta(
            #     dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            # ),
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'wrist'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_{'eye'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),  # not collected
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{'chest'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_POSE}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                rep=RotationRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(6,),
                fps=50,
            ),
            f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                rep=RotationRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(6,),
                fps=50,
            ),
            f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
            f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
        }
    )
    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(7,),
                fps=200,
            ),
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(7,),
                fps=200,
            ),
        }
    )
    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
        }
    )


@RobotConfig.register_subclass("xarm_mobile_dual_mask")
@dataclass(frozen=True)
class XarmMobileDualMaskConfig(RobotConfig):
    """
    Dual Xarm with WSG gripper and mobile base with head masks.
    """

    # ip_left: str = "192.168.10.239"
    # ip_right: str = "192.168.10.240"
    # control_class: str = "robot_learning.robot.xarm.control.xarm_wsg_robot.XarmWsgRobot"

    # Observations comming out of this robot config.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            # f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_{'wrist'}": PolicyFeatureMeta(
            #     dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            # ),
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'wrist'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_{'eye'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),  # not collected
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye_masks'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{'chest'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_POSE}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                rep=RotationRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(6,),
                fps=50,
            ),
            f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                rep=RotationRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(6,),
                fps=50,
            ),
            f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
            f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
        }
    )
    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(7,),
                fps=200,
            ),
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(7,),
                fps=200,
            ),
        }
    )
    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
        }
    )


# TODO: Experimental config should go to experimental folder.
@RobotConfig.register_subclass("xarm_table_top_dual_wrist_camera_single_xarm")
@dataclass(frozen=True)
class XarmTableTopDualWristCameraSingleXarmConfig(RobotConfig):
    """
    Single xArm with dual wrist cameras (top and bottom) and head cameras (ZED stereo + fisheye).
    Uses _right suffix for state and action keys for consistency with data collection.
    """

    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            # Wrist cameras
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_top_wrist": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_bottom_wrist": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            # Head cameras (ZED stereo)
            f"{OBS_IMAGE_PREFIX}_right_eye": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_left_eye": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            # Chest camera (fisheye)
            f"{OBS_IMAGE_PREFIX}_chest": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            # Robot states
            f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                rep=RotationRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(6,),
                fps=50,
            ),
            f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
        }
    )
    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(7,),
                fps=200,
            )
        }
    )
    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
        }
    )

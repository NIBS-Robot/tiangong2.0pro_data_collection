"""
Author: Si-Yuan Huang
Date: 2025-04-11 06:05:49
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-14 23:28:20
FilePath: /code/policy_learning_pipline/robot_learning/robot/evt/evt_robot_configs.py
Description: Evt series robot configs.

"""

from dataclasses import dataclass, field
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_types import FeatureType, RotationRepr, PoseControlRepr
from robot_common.constants import (
    OBS_IMAGE_PREFIX,
    # OBS_STATE_PREFIX,
    OBS_STATE_JOINT,
    OBS_STATE_POSE,
    # OBS_STATE_GRIPPER,
    OBS_STATE_PREFIX,
    ACTION_PREFIX,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
)
from robot_common.data_types import ActionType
from robot_common.robot_setups.robot_configs import RobotConfig


@RobotConfig.register_subclass("sim_astrabot")
@dataclass(frozen=True)
class SimAstrabotConfig(RobotConfig):
    """
    Sim Astrabot Robot.
    """
    # Observations comming out of this robot config.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_left_wrist": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_right_wrist": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_head": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_chest": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_STATE_JOINT}_left": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_JOINT}_right": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_POSE}_left": PolicyFeatureMeta(
                dtype=FeatureType.STATE, rep=RotationRepr.EULER, shape=(6,), fps=50
            ),
            f"{OBS_STATE_POSE}_right": PolicyFeatureMeta(
                dtype=FeatureType.STATE, rep=RotationRepr.EULER, shape=(6,), fps=50
            ),
            f"{OBS_STATE_PREFIX}_gripper_left": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
            f"{OBS_STATE_PREFIX}_gripper_right": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
            f"{OBS_STATE_POSE}_chassis": PolicyFeatureMeta(
                dtype=FeatureType.STATE, rep=RotationRepr.EULER, shape=(6,), fps=50
            ),
        }
    )
    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                shape=(7,),
                fps=200,
            ),
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                shape=(7,),
                fps=200,
            ),
            f"{ACTION_PREFIX}_chassis": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                shape=(6,),
                fps=200,
            ),
        }
    )
    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
            f"{ACTION_PREFIX}_chassis": f"{OBS_STATE_POSE}_chassis",
        }
    )

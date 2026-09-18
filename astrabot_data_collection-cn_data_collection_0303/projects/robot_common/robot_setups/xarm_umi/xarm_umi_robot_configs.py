"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-24 17:04:34
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-18 22:32:58
FilePath: /rndcode/projects/robot_common/robot_setups/xarm_umi/xarm_umi_robot_configs.py
Description:

"""

from robot_common.constants import (
    ACTION_PREFIX,
    OBS_IMAGE_PREFIX,
    OBS_STATE_JOINT,
    RIGHT_SUFFIX,
    OBS_STATE_PREFIX,
    LEFT_SUFFIX,
    OBS_STATE_POSE,
    OBS_STATE_GRIPPER,
)
from dataclasses import dataclass, field
from robot_common.data_types import PoseControlRepr, FeatureType, RotationRepr
from robot_common.robot_setups.robot_configs import RobotConfig
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_types import ActionType


@RobotConfig.register_subclass("xarm_umi_calibration")
@dataclass(frozen=True)
class XarmUmiCalibrationConfig(RobotConfig):
    """
    Single UMI gripper with umi gripper as observation.
    """

    # UMI has visual observation and gripper width as observation.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
        }
    )

    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}_umi": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.QUAT,
                shape=(8,),
                fps=200,
            ),
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}_robot": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                shape=(7,),
                fps=200,
            ),
        }
    )

    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}_umi": f"{ACTION_PREFIX}_{RIGHT_SUFFIX}_umi",
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}_robot": f"{ACTION_PREFIX}_{RIGHT_SUFFIX}_robot",
        }
    )


@RobotConfig.register_subclass("xarm_umi")
@dataclass(frozen=True)
class XarmUmiConfig(RobotConfig):
    """
    Single UMI gripper with umi gripper as observation.
    """

    # UMI has visual observation and gripper width as observation.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
        }
    )

    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.QUAT,
                shape=(8,),
                fps=200,
            )
        }
    )

    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
        }
    )


@RobotConfig.register_subclass("xarm_umi_visual_only")
@dataclass(frozen=True)
class XarmUmiVisualOnlyConfig(RobotConfig):
    """
    Single UMI gripper with visual observation only.
    """

    # only observe the visual observation
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
        }
    )

    # robot control action (rotation 6d + gripper)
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
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
        }
    )


@RobotConfig.register_subclass("xarm_umi_visual_only_deploy")
@dataclass(frozen=True)
class XarmUmiVisualOnlyDeployConfig(RobotConfig):
    """
    Single UMI gripper with visual observation only.
    """

    # only observe the visual observation
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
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

    # robot control action (rotation 6d + gripper)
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
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}",
        }
    )


@RobotConfig.register_subclass("xarm_umi_visual_abs_state")
@dataclass(frozen=True)
class XarmUmiVisualAbsStateConfig(RobotConfig):
    """
    Single UMI gripper with visual observation and state.
    """

    # visual observation and state
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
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

    # robot control action (rotation 6d + gripper)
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
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}",
        }
    )


@RobotConfig.register_subclass("xarm_umi_visual_abs_state_deploy")
@dataclass(frozen=True)
class XarmUmiVisualAbsStateDeployConfig(RobotConfig):
    """
    Single UMI gripper with visual observation and state.
    """

    # visual observation and state
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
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

    # robot control action (rotation 6d + gripper)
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
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}",
        }
    )


@RobotConfig.register_subclass("xarm_umi_dual")
@dataclass(frozen=True)
class XarmUmiDualConfig(RobotConfig):
    """
    Dual UMI gripper with umi gripper as observation.
    """

    mode: str = field(default="data_collection")  # ["data_collection", "deploy"]

    def __post_init__(self):
        # Set _obs_features based on mode
        if self.mode == "data_collection":
            obs_features = {
                f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                    dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
                ),
                f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                    dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
                ),
            }
        elif self.mode == "deploy":
            obs_features = {
                f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                    dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
                ),
                f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                    dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
                ),
                f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}_gripper_width": PolicyFeatureMeta(
                    dtype=FeatureType.STATE, shape=(1,), fps=50
                ),
                f"{OBS_STATE_PREFIX}_{LEFT_SUFFIX}_gripper_width": PolicyFeatureMeta(
                    dtype=FeatureType.STATE, shape=(1,), fps=50
                ),
            }
        else:
            raise ValueError(
                f"Invalid mode: {self.mode}. Must be 'data_collection' or 'deploy'"
            )

        # Use object.__setattr__ to bypass frozen dataclass restriction
        object.__setattr__(self, "_obs_features", obs_features)

    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.QUAT,
                shape=(8,),
                fps=200,
            ),
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.QUAT,
                shape=(8,),
                fps=200,
            ),
        }
    )

    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
        }
    )


@RobotConfig.register_subclass("xarm_umi_dual_visual_only")
@dataclass(frozen=True)
class XarmUmiDualVisualOnlyConfig(RobotConfig):
    """
    Single UMI gripper with visual observation only.
    """

    # only observe the visual observation
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
        }
    )

    # robot control action (rotation 6d + gripper)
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
            ),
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
        }
    )

    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": f"{ACTION_PREFIX}_{LEFT_SUFFIX}",
        }
    )


@RobotConfig.register_subclass("xarm_umi_dual_visual_only_deploy")
@dataclass(frozen=True)
class XarmUmiDualVisualOnlyDeployConfig(RobotConfig):
    """
    Single UMI gripper with visual observation only.
    """

    # only observe the visual observation
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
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
            f"{OBS_STATE_PREFIX}_{LEFT_SUFFIX}": PolicyFeatureMeta(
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
            f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
        }
    )

    # robot control action (rotation 6d + gripper)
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
            ),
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
        }
    )

    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}",
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": f"{OBS_STATE_PREFIX}_{LEFT_SUFFIX}",
        }
    )

@RobotConfig.register_subclass("astrabot")
@dataclass(frozen=True)
class AstrabotConfig(RobotConfig):
    """
    Astrabot with stock gripper.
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
            f"{OBS_IMAGE_PREFIX}_{'head'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            # f"{OBS_IMAGE_PREFIX}_{'left_eye'}": PolicyFeatureMeta(
            #     dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            # ),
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
"""
Tiangong 2 Pro (天工2.0 Pro) robot configs.

Arms-only, same observability surface as the Astrabot XR1 arm config except:
- a single head camera (the robot's ROS2 /camera/color/image_raw topic),
- no chassis observations/actions (fixed-base MPC model, DefaultManipulator),
- head has 3 joints (head_yaw / head_pitch / head_roll).
"""

from dataclasses import dataclass, field
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_types import FeatureType, RotationRepr, PoseControlRepr
from robot_common.constants import (
    OBS_STATE_JOINT,
    OBS_STATE_POSE,
    OBS_STATE_PREFIX,
    OBS_IMAGE_PREFIX,
    ACTION_PREFIX,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
    HEAD_SUFFIX,
)
from robot_common.data_structs import ActionType
from robot_common.robot_setups.robot_configs import RobotConfig


@RobotConfig.register_subclass("tiangong2pro")
@dataclass(frozen=True)
class Tiangong2ProArmConfig(RobotConfig):
    """
    Tiangong 2 Pro robot with arms only (head camera, no chassis).
    """

    # Observations comming out of this robot config.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            # Head camera, from the robot's ROS2 topic (see head_camera in the graph).
            f"{OBS_IMAGE_PREFIX}_left_wrist": PolicyFeatureMeta(
                  dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_right_wrist": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_head": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_STATE_JOINT}_left": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_JOINT}_right": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            # head_yaw / head_pitch / head_roll.
            f"{OBS_STATE_JOINT}_{HEAD_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(3,), fps=50
            ),
            f"{OBS_STATE_POSE}_left": PolicyFeatureMeta(
                dtype=FeatureType.STATE, rep=RotationRepr.ROTATION_6D, shape=(9,), fps=50
            ),
            f"{OBS_STATE_POSE}_right": PolicyFeatureMeta(
                dtype=FeatureType.STATE, rep=RotationRepr.ROTATION_6D, shape=(9,), fps=50
            ),
            f"{OBS_STATE_PREFIX}_gripper_left": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
            f"{OBS_STATE_PREFIX}_gripper_right": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
        }
    )
    # Desired action input to robot.
    # Action format: [Δj1, ..., Δj7, gripper] — relative joint angle changes.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.JOINT,
                shape=(8,),  # 7 joint deltas + 1 gripper
                fps=200,
            ),
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.JOINT,
                shape=(8,),  # 7 joint deltas + 1 gripper
                fps=200,
            ),
        }
    )
    # Pose-based action representation: xyz(3) + rotation_6d(6) + gripper(1) = 10 dims.
    # Used for dual-writer mode to simultaneously record actions in pose space.
    _pose_actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.ROTATION_6D,
                shape=(10,),  # xyz(3) + rotation_6d(6) + gripper(1)
                fps=200,
            ),
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.ROTATION_6D,
                shape=(10,),  # xyz(3) + rotation_6d(6) + gripper(1)
                fps=200,
            ),
        }
    )

    @property
    def pose_actions(self) -> dict[str, PolicyFeatureMeta]:
        """Pose-based action features for dual-writer mode.

        Action format: xyz(3) + rotation_6d(6) + gripper(1) = 10 dims per arm.
        """
        return self._pose_actions

    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
        }
    )

"""
Franka DROID robot configuration.
Defines robot features for DROID-100 dataset.
"""

from dataclasses import dataclass, field
from robot_common.robot_setups.robot_configs import RobotConfig
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_types import FeatureType


@dataclass(frozen=True)
class FrankaDroidConfig(RobotConfig):
    """
    Robot config for Franka with DROID dataset format.

    DROID action space: [x, y, z, roll, pitch, yaw, gripper] (7D)
    DROID observation: joint positions (7D) + gripper (1D) = 8D
    """

    _obs_features: dict = field(
        default_factory=lambda: {
            # Joint positions (7 DOF)
            "observation_state_joint_position": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(7,),
            ),
            # Gripper position
            "observation_state_gripper_position": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(1,),
            ),
            # Cartesian position (for reference)
            "observation_state_cartesian_position": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(6,),
            ),
            # Wrist camera
            "observation_images_wrist_left": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL,
                shape=(180, 320, 3),
            ),
            # Exterior cameras
            "observation_images_exterior_1_left": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL,
                shape=(180, 320, 3),
            ),
            "observation_images_exterior_2_left": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL,
                shape=(180, 320, 3),
            ),
            # Reward signal
            "reward": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(1,),
            ),
        }
    )

    _actions: dict = field(
        default_factory=lambda: {
            # Main action: cartesian position + gripper (6+1 = 7D)
            "action": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(7,),
            ),
            # Joint position actions (7 DOF)
            "action_joint_position": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(7,),
            ),
            # Joint velocity actions
            "action_joint_velocity": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(7,),
            ),
            # Cartesian position actions
            "action_cartesian_position": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(6,),
            ),
            # Cartesian velocity actions
            "action_cartesian_velocity": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(6,),
            ),
            # Gripper actions
            "action_gripper_position": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(1,),
            ),
            "action_gripper_velocity": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                shape=(1,),
            ),
        }
    )

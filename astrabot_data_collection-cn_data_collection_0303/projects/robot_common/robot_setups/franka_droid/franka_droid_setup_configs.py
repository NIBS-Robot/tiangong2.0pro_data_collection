"""
Franka DROID dataset setup configuration.
Adapted for DROID-100 dataset from https://droid-dataset.github.io/
"""

from dataclasses import dataclass, field
from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig
from robot_common.robot_setups.franka_droid.franka_droid_robot_configs import (
    FrankaDroidConfig,
)
from robot_common.robot_setups.franka_droid.franka_droid_data_configs import (
    FrankaDroidDataCfg,
)
from robot_common.data_transform import DataTransformConfig
from robot_common.robot_setups.robot_configs import RobotConfig


@RobotSetupConfig.register_subclass("franka_droid")
@dataclass
class FrankaDroidSetupConfig(RobotSetupConfig):
    """
    Task config for Franka robot with DROID dataset format.
    """

    robot: RobotConfig = field(default_factory=FrankaDroidConfig)
    data_transform: DataTransformConfig = field(default_factory=FrankaDroidDataCfg)

"""
Tiangong 2 Pro (天工2.0 Pro) task config.
"""

from robot_common.robot_setups import RobotSetupConfig
from robot_common.robot_setups.tiangong2pro.tiangong2pro_robot_configs import (
    RobotConfig,
    Tiangong2ProArmConfig,
)
from robot_common.robot_setups.tiangong2pro.tiangong2pro_data_configs import (
    Tiangong2ProDataCfg,
    DataTransformConfig,
)
from dataclasses import dataclass, field


@RobotSetupConfig.register_subclass("tiangong2pro")
@dataclass
class Tiangong2ProTaskConfig(RobotSetupConfig):
    """
    The task config for the Tiangong 2 Pro arms.
    """

    robot: RobotConfig = field(default_factory=Tiangong2ProArmConfig)
    data_transform: DataTransformConfig = field(default_factory=Tiangong2ProDataCfg)

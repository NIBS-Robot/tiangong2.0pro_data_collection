'''
Author: Si-Yuan Huang
Date: 2025-04-11 06:05:49
LastEditors: connor.jiang
LastEditTime: 2025-08-29 11:32:54
FilePath: /code/projects/robot_learning/robot_learning/robot/evt/evt_task_configs.py
Description: EVT series task configs.

'''

from robot_common.robot_setups import RobotSetupConfig
from robot_common.robot_setups.astrabot.astrabot_robot_configs import (
    RobotConfig,
    AstrabotArmConfig
)
from robot_common.robot_setups.astrabot.astrabot_data_configs import (
    AstrabotDataCfg,
    DataTransformConfig,
)
from dataclasses import dataclass, field


@RobotSetupConfig.register_subclass("Astrabot")
@dataclass
class AstrabotTaskConfig(RobotSetupConfig):
    """
    The task config for the Astrabot arm.
    """
    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=AstrabotArmConfig)
    data_transform: DataTransformConfig = field(default_factory=AstrabotDataCfg)

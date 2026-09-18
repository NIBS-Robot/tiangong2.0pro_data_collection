'''
Author: Si-Yuan Huang
Date: 2025-04-11 06:05:49
LastEditors: connor.jiang
LastEditTime: 2025-08-28 20:00:33
FilePath: /code/projects/robot_learning/robot_learning/robot/evt/evt_task_configs.py
Description: EVT series task configs.

'''

from robot_common.robot_setups import RobotSetupConfig
from robot_common.robot_setups.robot_configs import RobotConfig
from robot_common.robot_setups.sim_astrabot.sim_astrabot_robot_configs import SimAstrabotConfig
from robot_common.robot_setups.sim_astrabot.sim_astrabot_data_configs import (
    SimAstrabotDataCfg,
    DataTransformConfig,
)
from dataclasses import dataclass, field


@RobotSetupConfig.register_subclass("sim_astrabot")
@dataclass
class SimAstrabotTaskConfig(RobotSetupConfig):
    """
    The task config for the Sim Astrabot.
    """
    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=SimAstrabotConfig)
    data_transform: DataTransformConfig = field(default_factory=SimAstrabotDataCfg)

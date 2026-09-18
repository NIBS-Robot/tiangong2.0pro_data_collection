'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-21 13:42:22
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-27 16:24:25
FilePath: /code/policy_learning_pipline/robot_learning/config/factory.py
Description: TODO: This is not used. 
Get registered policy, robot and task configs.

'''

import robot_common.robot_setups as robot
import robot_common.robot_setups as task
from policy_learning.policy.common.pretrained_policy import PreTrainedConfig

def get_robot_config(type: str, **kwargs) -> robot.RobotConfig:
    """
    kwargs is to override the default values in the robot config.
    """
    robot_config_cls = robot.RobotConfig.get_choice_class(type)
    return robot_config_cls(**kwargs)


def get_task_config(type: str, **kwargs) -> task.RobotSetupConfig:
    """
    kwargs is to override the default values in the task config.
    """
    task_config_cls = task.RobotSetupConfig.get_choice_class(type)
    return task_config_cls(**kwargs)


def get_policy_config(type: str, **kwargs) -> PreTrainedConfig:
    """
    kwargs is to override the default values in the policy config.
    """
    policy_config_cls = PreTrainedConfig.get_choice_class(type)
    return policy_config_cls(**kwargs)


if __name__ == "__main__":
    print(get_robot_config("xarm_wsg", ip="192.168.10.9", gripper_ip="192.168.10.240"))
    print(
        get_task_config("xarm_wsg"),
    )

"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-04 14:05:56
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-01-11 15:20:04
FilePath: /code/policy_learning_pipline/robot_learning/robot/base_robot.py
Description: Base robot interface.

activation
loop:
    teleop_convert
    step
reset
close
"""

from typing import Dict, Any
import numpy as np


class BaseRobotControl:
    def __init__(self):
        return

    def activation(self):
        # Activate the robot. should be called before any other operations.
        raise NotImplementedError

    def teleop_convert(self, teleop_tf: np.ndarray) -> np.ndarray:
        # Convert raw teleop action to the action that will be fed into step().
        # during data recording, this is the action that will be saved as the teleop action.
        # Note:
        raise NotImplementedError

    def step(self, action: np.ndarray):
        # Step the robot. The input can be the action from the policy, or converted teleop action.
        # The input should be the action that only needs some minor processing, like arry to list.
        raise NotImplementedError

    def reset(self):
        # Reset the robot to the home position.
        raise NotImplementedError

    def close(self):
        # Close the robot.
        raise NotImplementedError

    def get_state(self) -> Dict[str, Any]:
        # Get the current state of the robot.
        raise NotImplementedError

"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-28 11:39:01
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-28 11:49:02
FilePath: /code/policy_learning_pipline/robot_learning/robot/xarm/control/xarm_robot_joint.py
Description: Xarm robot interface for joint control.

"""

import numpy as np
from robot_common.robot_setups.xarm.control.xarm_gripper_robot_control import XarmGripperRobotControl


class XarmRobotJointControl(XarmGripperRobotControl):
    def __init__(self, xarm_ip: str, is_radian: bool = True):
        super().__init__(xarm_ip, is_radian)

    def teleop_convert(self, tf):
        raise NotImplementedError("No need for teleop conversion for joint control.")

    def step(self, action: np.ndarray):
        assert (
            len(action) == 8
        ), f"The action should be a 8-dim vector. 7 for joint angles, 1 for gripper position but got {len(action)}."
        self.arm.set_servo_angle_j(action[:7].tolist(), is_radian=self.is_radian)
        gripper_position = int(self.max_gripper_position - self.max_gripper_position * action[7])  # The gripper api take in int position in [0, 110].
        self.arm.set_gripper_position(gripper_position)

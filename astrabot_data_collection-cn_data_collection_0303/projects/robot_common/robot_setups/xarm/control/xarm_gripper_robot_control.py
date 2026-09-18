"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-03-02 15:06:00
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-09-15 11:53:15
FilePath: /rndcode/projects/common/robot_setups/xarm/control/xarm_w_gripper_robot_control.py
Description: Xarm-wsg robot interface.
"""

# import time
# from xarm.wrapper import XArmAPI
# from robot_learning.common.transform import Transform, Rotation
# from robot_common.robot_setups.xarm_wsg.control.wsg_binary_driver import WSGBinaryDriver
from robot_common.robot_setups.xarm.control.xarm_robot_control import XarmRobotControl
import numpy as np
from typing import Dict


class XarmGripperRobotControl(XarmRobotControl):
    """
    Robot set new home position.
    """

    def __init__(
        self,
        xarm_ip: str,
        is_g2_gripper: bool = False,
        is_radian: bool = True,
        is_gripper_enabled: bool = True,
    ):
        super().__init__(xarm_ip, is_radian)
        self.is_g2_gripper = is_g2_gripper
        if not is_g2_gripper:  # check if the xarm is mounted with the G2 Gripper
            self.last_gripper_position = 850.0  # Assume the gripper is open.
            self.max_gripper_position = 850
            self.is_gripper_enabled = is_gripper_enabled
        else:
            self.last_gripper_position = 850
            self.max_gripper_position = 84
            self.is_gripper_enabled = is_gripper_enabled

    def activation(self):
        super().activation()  # Activate xarm.

        if self.is_gripper_enabled:
            print("[XarmRobot_w_gripper] Activating gripper.")
            self.arm.set_gripper_mode(0)
            self.arm.set_gripper_enable(True)
            self.arm.set_gripper_speed(8000)

    def reset(self):
        super().reset()
        if self.is_gripper_enabled:
            if (
                not self.is_g2_gripper
            ):  # check if the xarm is mounted with the G2 Gripper
                self.arm.set_gripper_position(self.max_gripper_position)
            else:
                self.arm.set_gripper_g2_position(
                    self.max_gripper_position, wait=False, speed=225, force=80
                )

    def close(self):
        super().close()
        # TODO(xarm-wsg api): How to properly stop the gripper on keyboard interrupt?

    def teleop_convert(self, tf):
        """Takes in raw Quest3 teleop action, processes it and returns actual action.
        This will be the actions that will be saved for training.

        Args:
            tf (np.ndarray): (8,): (x, y, z, qx, qy, qz, qw, gripper_position)

        Returns:
            next_ee_pose (np.ndarray): (7,): (x, y, z, roll, pitch, yaw, gripper_position)
        """
        gripper = tf[7:]
        next_ee_pose = super().teleop_convert(tf[:7])  # (6,)
        return np.concatenate([next_ee_pose, gripper])  # (7,)

    def step_no_gripper(self, action: np.ndarray):
        """Step the robot and gripper

        Args:
            action (np.ndarray): (6,): (x, y, z, roll, pitch, yaw, gripper_position)
        """
        super().step(action[:6])

    def set_gripper(self, gripper_val: float):
        if not self.is_gripper_enabled:
            return

        gripper_position = int(
            self.max_gripper_position - self.max_gripper_position * gripper_val
        )  # The gripper api take in int position in [0, 110].
        if not self.is_g2_gripper:  # check if the xarm is mounted with the G2 Gripper
            self.arm.set_gripper_position(gripper_position)
        else:
            self.arm.set_gripper_g2_position(
                gripper_position, wait=False, speed=225, force=80
            )

    def step(self, action: np.ndarray):
        """Step the robot and gripper
            - This action can be converted teleop action or unnormalized action from policy model.

        Args:
            action (np.ndarray): (6,): (x, y, z, roll, pitch, yaw, gripper_position)
        """
        # TODO: Test this.
        super().step(action[:6])
        self.set_gripper(action[6])
        # info = self.arm.get_gripper_position()[1]
        # self.last_gripper_position = info # Get the actual gripper position.

    def get_state(self) -> Dict[str, np.ndarray]:
        """Get the current state (ee pose and joint angles of xarm,
            and WSG gripper position) of the robot.

        Returns:
            Dict[str, np.ndarray]: {"ee_pose": (6,), "joint_angle": (7,), "gripper_position": (1,)}
        """
        state = super().get_state()  # Get xarm state.
        if self.is_gripper_enabled:
            if (
                not self.is_g2_gripper
            ):  # check if the xarm is mounted with the G2 Gripper
                info = self.arm.get_gripper_position()[1]
                self.last_gripper_position = info  # Get the actual gripper position.
            else:
                info = self.arm.get_gripper_g2_position()[1]
                self.last_gripper_position = int(
                    info * 850 / self.max_gripper_position
                )  # Get the actual gripper position.
                # self.last_gripper_position = int(info*10)
                # print("Gripper position: ", self.last_gripper_position)
            state["gripper_position"] = np.array([self.last_gripper_position])
        else:
            state["gripper_position"] = np.array([self.max_gripper_position])
            
        return state

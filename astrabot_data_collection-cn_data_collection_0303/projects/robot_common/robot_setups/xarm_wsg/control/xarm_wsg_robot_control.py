"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-04 10:49:26
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-18 12:50:10
FilePath: /undefined/home/qtus-szx/code/policy_learning_pipline/robot_learning/robot/xarm_wsg/control/xarm_wsg_robot.py
Description: Xarm-wsg robot interface.
"""

# import time
# from xarm.wrapper import XArmAPI
# from robot_learning.common.transform import Transform, Rotation
from robot_common.robot_setups.xarm_wsg.control.wsg_binary_driver import WSGBinaryDriver
from robot_common.robot_setups.xarm.control.xarm_robot_control import XarmRobotControl
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class XarmWsgRobotControl(XarmRobotControl):
    """
    Robot set new home position.
    """

    def __init__(
        self,
        xarm_ip: str,
        enable_wsg=False,
        wsg_ip: str = "192.168.1.20",
        wsg_port: int = 1000,
        is_radian: bool = True,
    ):
        super().__init__(xarm_ip, is_radian)
        if enable_wsg:
            self.wsg = WSGBinaryDriver(hostname=wsg_ip, port=wsg_port)
        self.last_gripper_position = 110.0  # Assume the gripper is open.
        self.enable_wsg = enable_wsg

    def activation(self):
        super().activation()  # Activate xarm.
        if self.enable_wsg:
            print("[xarm_wsg_robot] Activating wsg.")
            self.wsg.start()  # Activate wsg.
            self.wsg.ack_fault()  # Clear Error

    def reset(self):
        super().reset()
        #print(f"Resetting wsg: {self.enable_wsg}")
        if self.enable_wsg:
            #
            try:
                #self.wsg.script_position_pd(position=110, velocity=400)
                self.wsg.ack_fault()
                self.wsg.homing()
            except Exception as e:
                logger.warning(f"Failed to home wsg: {e}")
        self.last_gripper_position = 110.0  # Get the actual gripper position.
    
    def set_new_origin(self):
        super().set_new_origin()
        if self.enable_wsg:
            try:
                self.wsg.ack_fault()
                self.wsg.script_position_pd(position=self.last_gripper_position, velocity=58)
            except Exception as e:
                logger.warning(f"Failed to home wsg: {e}")

    def close(self):
        super().close()
        # TODO(xarm-wsg api): How to properly stop the gripper on keyboard interrupt?
        if self.enable_wsg:
            print("[xarm_wsg_robot] Closing wsg.")
            self.wsg.ack_fault()  # Clear Error
            self.wsg.stop()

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

    def step(self, action: np.ndarray):
        """Step the robot and gripper
            - This action can be converted teleop action or unnormalized action from policy model.

        Args:
            action (np.ndarray): (6,): (x, y, z, roll, pitch, yaw, gripper_position)
        """
        # TODO: Test this.
        super().step(action[:6])
        if self.enable_wsg:
            try:
                self.wsg.ack_fault()
            except Exception as e:
                logger.warning(f"Failed to ack fault: {e}")
            try:
                gripper_position = int(
                    110 - 108 * action[6]
                )  # The gripper api take in int position in [0, 110].
            # print("Gripper raw action: {}, {}".format(action[6], gripper_position))
                info = self.wsg.script_position_pd(position=gripper_position, velocity=58)
                self.last_gripper_position = info[
                        "position"
                    ]  # Get the actual gripper position.
            except Exception as e:
                logger.warning(f"Failed to set gripper position: {e}")

    def get_state(self) -> Dict[str, np.ndarray]:
        """Get the current state (ee pose and joint angles of xarm,
            and WSG gripper position) of the robot.

        Returns:
            Dict[str, np.ndarray]: {"ee_pose": (6,), "joint_angle": (7,), "gripper_position": (1,)}
        """
        state = super().get_state()  # Get xarm state.
        state["gripper_position"] = np.array([self.last_gripper_position])
        return state

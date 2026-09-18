'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-03-02 15:06:00
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-10 11:42:15
FilePath: /code/policy_learning_pipline/robot_learning/robot/xarm/control/xarm_dual_new_origin.py
Description: Xarm-wsg robot interface.
'''
# import time
# from xarm.wrapper import XArmAPI
# from robot_learning.common.transform import Transform, Rotation
#from robot_common.robot_setups.xarm_wsg.control.wsg_binary_driver import WSGBinaryDriver
from robot_common.robot_setups.xarm.control.xarm_robot_new_origin_align import XarmRobot
import numpy as np
from typing import Dict


class XarmDualRobot(XarmRobot):
    """
    Robot set new home position.
    """
    def __init__(
        self,
        xarm_ip: str,
        is_radian: bool = True,
        is_gripper_enabled: bool = True
    ):
        super().__init__(xarm_ip, is_radian)
        self.last_gripper_position = 850.  # Assume the gripper is open.
        self.max_gripper_position = 850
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
            self.arm.set_gripper_position(self.max_gripper_position)

    def close(self):
        super().close()
        # TODO(xarm-wsg api): How to properly stop the gripper on keyboard interrupt?

    # def teleop_convert(self, tf):
    #     """Takes in raw Quest3 teleop action, processes it and returns actual action.
    #     This will be the actions that will be saved for training.

    #     Args:
    #         tf (np.ndarray): (8,): (x, y, z, qx, qy, qz, qw, gripper_position)

    #     Returns:
    #         next_ee_pose (np.ndarray): (7,): (x, y, z, roll, pitch, yaw, gripper_position)
    #     """
    #     gripper = tf[7:]
    #     next_ee_pose = super().teleop_convert(tf[:7])  # (6,)
    #     return np.concatenate([next_ee_pose, gripper])  # (7,)

    # def step(self, action: np.ndarray):
    #     """ Step the robot and gripper
    #         - This action can be converted teleop action or unnormalized action from policy model.

    #     Args:
    #         action (np.ndarray): (6,): (x, y, z, roll, pitch, yaw, gripper_position)
    #     """
    #     # TODO: Test this.
    #     super().step(action[:6])
    #     if self.is_gripper_enabled:
    #         gripper_position = int(self.max_gripper_position - self.max_gripper_position * action[6])  # The gripper api take in int position in [0, 110].
    #         # print("Gripper raw action: {}, {}".format(action[6], gripper_position))
    #         self.arm.set_gripper_position(gripper_position)
    #     info = self.arm.get_gripper_position()[1]
    #     self.last_gripper_position = info # Get the actual gripper position.

    def get_state(self) -> Dict[str, np.ndarray]:
        """Get the current state (ee pose and joint angles of xarm,
            and WSG gripper position) of the robot.
        
        Returns:
            Dict[str, np.ndarray]: {"ee_pose": (6,), "joint_angle": (7,), "gripper_position": (1,)}
        """
        state = super().get_state()  # Get xarm state.
        if self.is_gripper_enabled:
            info = self.arm.get_gripper_position()[1]
            self.last_gripper_position = info  # Get the actual gripper position.
            state["gripper_position"] = np.array([self.last_gripper_position])
        return state
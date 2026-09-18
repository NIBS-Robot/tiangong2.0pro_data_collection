"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-14 12:51:17
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-08-05 10:25:08
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/control/xarm_self_develop_gripper_robot.py
Description:
"""

# import time
# from xarm.wrapper import XArmAPI
# from robot_learning.common.transform import Transform, Rotation
from robot_common.robot_setups.xarm.control.xarm_robot_control import XarmRobotControl
from robot_common.robot_setups.xarm.control.gripper_ros2_bridge import (
    BridgeNode,
)
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)


# qg_lerobot related content
class ThreadSafeBridgeNode(BridgeNode):
    def __init__(self, node_name):
        super().__init__(node_name)


class XarmSelfDevelopGripperRobot(XarmRobotControl):
    """
    Robot set new home position.
    """

    def __init__(
        self,
        xarm_ip: str,
        enable_gripper=False,
        gripper: str = "left",
        is_radian: bool = True,
    ):
        super().__init__(xarm_ip, is_radian)
        if enable_gripper:
            self.gripper = ThreadSafeBridgeNode("gripper_bridge_node")
        self.last_gripper_position = 0.0  # Assume the gripper is open.
        self.enable_gripper = enable_gripper
        self.gripper_name = gripper

    def activation(self):
        super().activation()  # Activate xarm.
        if self.enable_gripper:
            print("[xarm_self_develop_gripper_robot] Activating gripper.")
            self.gripper.activation()  # Activate gripper.

    def reset(self):
        super().reset()
        self.last_gripper_position = 0.0  # Get the actual gripper position.

    def set_new_origin(self):
        super().set_new_origin()

    def close(self):
        super().close()
        # TODO(xarm-wsg api): How to properly stop the gripper on keyboard interrupt?
        if self.enable_gripper:
            print("[xarm_self_develop_gripper_robot] Closing gripper.")
            self.gripper.close()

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
        if self.enable_gripper:
            try:
                gripper_position = action[6]
                if self.gripper_name == "left":
                    self.gripper.step_l(gripper_position)
                elif self.gripper_name == "right":
                    self.gripper.step_r(gripper_position)
                else:
                    raise ValueError(f"Invalid gripper: {self.gripper_name}")
                self.last_gripper_position = gripper_position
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

"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Description: Xarm-wsg robot interface using pre_position for gripper control.
"""

import time  # noqa: F401
import numpy as np
from typing import Dict
import logging
from robot_common.robot_setups.xarm_wsg.control.xarm_robot import XarmRobot
from robot_common.robot_setups.xarm_wsg.control.wsg_binary_driver import WSGBinaryDriver

logger = logging.getLogger(__name__)

class XarmWsgPreRobot(XarmRobot):
    """Robot with direct pre_position gripper control."""

    def __init__(
        self,
        xarm_ip: str,
        enable_wsg=False,
        wsg_ip: str = "192.168.1.20",
        wsg_port: int = 1000,
        is_radian: bool = True,
        wsg_move_max_speed: float = 200.0,
    ):
        super().__init__(xarm_ip, is_radian)
        self.enable_wsg = enable_wsg
        if enable_wsg:
            self.wsg = WSGBinaryDriver(
                hostname=wsg_ip,
                port=wsg_port,
            )
        self.last_gripper_position = 110.0
        self.wsg_move_max_speed = wsg_move_max_speed

    def activation(self):
        """Activate both xarm and wsg gripper."""
        super().activation()
        if self.enable_wsg:
            logger.info("[XarmWsgPreRobot] Activating wsg gripper")
            self.wsg.start()
            self.wsg.ack_fault()
            self.wsg.homing(positive_direction=True, wait=True)

    def reset(self):
        """Reset both xarm and wsg gripper."""
        super().reset()
        if self.enable_wsg:
            try:
                self.wsg.pre_position(
                    width=110.0,
                    speed=self.wsg_move_max_speed,
                    clamp_on_block=True,
                    wait=True
                )
                self.last_gripper_position = 110.0
            except Exception as e:
                logger.warning(f"Failed to reset wsg: {e}")

    def set_new_origin(self):
        """Set new origin for both xarm and wsg gripper."""
        super().set_new_origin()
        if self.enable_wsg:
            try:
                self.wsg.pre_position(
                    width=self.last_gripper_position,
                    speed=self.wsg_move_max_speed,
                    clamp_on_block=True,
                    wait=True
                )
            except Exception as e:
                logger.warning(f"Failed to set new origin for wsg: {e}")

    def close(self):
        """Close both xarm and wsg gripper."""
        super().close()
        if self.enable_wsg:
            logger.info("[XarmWsgPreRobot] Closing wsg gripper")
            self.wsg.stop()

    def teleop_convert(self, tf):
        """Takes in raw Quest3 teleop action, processes it and returns actual action.

        Args:
            tf (np.ndarray): (8,): (x, y, z, qx, qy, qz, qw, gripper_position)

        Returns:
            next_ee_pose (np.ndarray): (7,): (x, y, z, roll, pitch, yaw, gripper_position)
        """
        gripper = tf[7:]
        next_ee_pose = super().teleop_convert(tf[:7])
        return np.concatenate([next_ee_pose, gripper])

    def step(self, action: np.ndarray):
        """Step the robot and gripper with pre_position control
        
        Args:
            action (np.ndarray): (7,): (x, y, z, roll, pitch, yaw, gripper_position)
        """
        super().step(action[:6])
        
        if self.enable_wsg:
            try:
                gripper_pos = float(action[6])
                # Ensure gripper position is within valid range
                gripper_pos = np.clip(gripper_pos, 0.0, 110.0)
                
                # Use pre_position for gripper control
                self.wsg.pre_position(
                    width=gripper_pos,
                    speed=self.wsg_move_max_speed,
                    clamp_on_block=True,
                    wait=False  # Non-blocking call
                )
                self.last_gripper_position = gripper_pos
            except Exception as e:
                logger.warning(f"Failed to control gripper: {e}")

    def get_state(self) -> Dict[str, np.ndarray]:
        """Get the current state of the robot.

        Returns:
            Dict[str, np.ndarray]: Current state including gripper position
        """
        state = super().get_state()
        if self.enable_wsg:
            try:
                info = self.wsg.script_query()
                state['gripper_position'] = np.array([info['position']], dtype=np.float32)
            except Exception as e:
                logger.warning(f"Failed to get gripper state: {e}")
                state['gripper_position'] = np.array([self.last_gripper_position], dtype=np.float32)
        return state

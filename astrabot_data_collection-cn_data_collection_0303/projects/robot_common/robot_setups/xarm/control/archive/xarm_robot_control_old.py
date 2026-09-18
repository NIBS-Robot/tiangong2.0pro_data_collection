"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-04 10:49:26
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-02-04 14:54:30
FilePath: /code/policy_learning_pipline/robot_learning/robot/xarm_wsg/xarm_robot.py
Description: Xarm robot interface.
"""

import time
from xarm.wrapper import XArmAPI
from robot_common.utils.transform_util import Transform, Rotation
from robot_common.robot_setups.base_robot_control import BaseRobotControl
import numpy as np
from typing import Dict


class XarmRobotControl(BaseRobotControl):
    """
    Robot set new home position.
    """

    def __init__(self, ip: str, is_radian: bool = True):
        super().__init__()
        self.ip = ip
        print(ip)
        self.arm = XArmAPI(
            self.ip, is_radian=is_radian, do_not_open=True, check_robot_sn=False
        )
        print("[XarmRobot] XarmRobot initialized.")
        if self.arm.warn_code != 0:
            self.arm.clean_warn()
        if self.arm.error_code != 0:
            self.arm.clean_error()
        self.origin = Transform.identity()
        self.following = False
        self.is_radian = is_radian
        self.fixed_teleop_to_ee = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
            ),
            translation=np.zeros(3),
        )
        time.sleep(1)
        self.resetting = False
        print("[XarmRobot] XarmRobot initialized.")

    def activation(self):
        self.arm.connect()
        self.arm.set_state(state=0)
        self.arm.set_mode(1)
        self.arm.motion_enable(enable=True)
        # # Commnen
        # arm.set_mode(0)
        # arm.set_state(state=0)
        # arm.move_gohome(wait=True)
        # self.reset()
        print("[XarmRobot] Activated.")
        return True

    def set_new_origin(self):
        """
        This is for safety during teleoperation.
        If the Quest trigger is released, the published action will become identity
        - which may lead to unsafe operation if not handled.
        A new origin needed to be set on receiving identity action.

        Called when receiving identity action in action stepping loop.
        """
        self.resetting = True
        print("[XarmRobot] Setting new origin.")
        pose = self.arm.get_position(is_radian=self.is_radian)[1]  # (6,)
        new_origin = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=pose[-1:-4:-1], degrees=not self.is_radian
            ),
            translation=pose[0:3],
        )
        self.origin = new_origin
        self.resetting = False
        print("[XarmRobot] New origin set.")
        # self.arm.set_state(state=3)
        # self.following = False

    def reset(self):
        self.resetting = True
        if self.arm.warn_code != 0:
            self.arm.clean_warn()
        if self.arm.error_code != 0:
            self.arm.clean_error()
        self.arm.set_mode(6)
        self.arm.set_state(state=0)
        self.arm.set_servo_angle(
            angle=[0, 0, 0, 0, 0, -np.pi / 2, 0], wait=False, is_radian=self.is_radian
        )
        self.following = True
        # time.sleep(3.0)
        self.arm.set_mode(1)
        self.arm.set_state(state=0)
        self.set_new_origin()
        self.resetting = False
        print("[XarmRobot] Reset.")

    def teleop_convert(self, tf):
        """Takes in raw Quest3 teleop action, processes it and returns actual action.

        Args:
            tf (np.ndarray): (7,): (x, y, z, qx, qy, qz, qw)

        Returns:
            next_ee_pose (np.ndarray): (6,): (x, y, z, roll, pitch, yaw)
        """
        # TODO: Check if this is correct.
        tf_translation = tf[:3] * 1000.0  # xarm needs mm.
        tf_rotation = Rotation.from_quat(tf[3:7])

        tf_teleop = Transform(rotation=tf_rotation, translation=tf_translation)

        tf_target_ee = self.origin *\
            self.fixed_teleop_to_ee.inverse() *\
            tf_teleop * self.fixed_teleop_to_ee
        target_ee = tf_target_ee.to_rep(
            to_rep="euler", seq="ZYX", degrees=not self.is_radian, euler_in_rpy=True
        )
        # next_ee_euler = (tf_rotation * self.origin.rotation).as_euler(
        #     "ZYX", degrees=not self.is_radian
        # )[::-1] # to roll, pitch, yaw
        # next_ee_translation = tf_translation + self.origin.translation
        # target_ee = np.concatenate(
        #     [next_ee_translation, next_ee_euler]
        # )

        return target_ee

    def close(self):
        self.following = False
        self.arm.set_mode(0)
        self.arm.set_state(state=4)
        self.arm.motion_enable(enable=False)
        self.arm.disconnect()
        print("[XarmRobot] Closed.")

    def step(self, next_pose: np.ndarray):
        if self.resetting:
            return
        self.arm.set_servo_cartesian(
            mvpose=next_pose.tolist(), is_radian=self.is_radian
        )

    def get_state(self) -> Dict[str, np.ndarray]:
        """Get the current state (ee pose and joint angles of xarm) of the robot.

        Returns:
            {"ee_pose": (6,), "joint_angle": (7,)}
        """
        pose = np.array(self.arm.get_position(is_radian=self.is_radian)[1])
        joint_angles = np.array(self.arm.get_servo_angle(is_radian=self.is_radian)[1])
        return {"ee_pose": pose, "joint_angle": joint_angles}

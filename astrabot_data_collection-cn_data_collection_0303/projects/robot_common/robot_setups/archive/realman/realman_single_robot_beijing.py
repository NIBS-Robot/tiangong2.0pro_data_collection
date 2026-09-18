"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-01-13 14:31:13
LastEditors: Jihai Zhao jihai518@gmail.com
LastEditTime: 2025-02-10 11:13:44
FilePath: /code/policy_learning_pipline/robot_learning/robot/realman/realman_single_robot_beijing.py
Description:
"""

from robot_common.robot_setups.base_robot_control import BaseRobotControl
from robot_learning.common.transform import Transform, Rotation
from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
# from robot_common.robot_setups.common.ik.ik_from_urdf import RobotKinematics
from robot_common.robot_setups.common.ik.pybullet_ik import PybulletIK
import numpy as np
from typing import Dict
# import time
import os
# import pkg_resources
# from importlib import resources
import pybullet as p
# import pybullet_data
import logging


class RealmanSingleRobot(BaseRobotControl):
    def __init__(
        self,
        arm_ip: str,
        is_radian: bool = True,
        inital_rotation: np.ndarray = np.eye(4),
        updated_version: bool = True,
    ):
        super().__init__()
        self.arm_ip = arm_ip
        self.is_radian = is_radian
        self.updated_version = updated_version

        # Add logger initialization
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                )
            )
            self.logger.addHandler(handler)

        if arm_ip == "192.168.10.18":  # right arm
            self.robot_home = [-65.7, 21, -28.5, 2.8, 6.175, 73.771, -0.337]
        elif arm_ip == "192.168.10.19":  # left arm
            self.robot_home = [
                -62,
                -69.65,
                -2.278,
                99.429,
                92.938,
                122.155,
                -43.8,
            ]  # [-0.1, -9.268, 27.06, 5.674, 75.691, 81.87, 1.38]
        else:
            self.robot_home = [0, 0, 0, 0, 0, 0, 0]

        # Initialize transformations
        self.inital_rotation = Transform.from_matrix(inital_rotation)
        self.fixed_teleop_to_ee = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[0.0, 90.0, 0.0], degrees=True
            ),
            translation=np.zeros(3),
        )
        # Initialize arm_origin with identity transform
        self.arm_origin = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[0.0, 0.0, 0.0], degrees=True
            ),
            translation=np.zeros(3),
        )

        # Initialize PyBullet in DIRECT mode with additional options to disable GUI
        _ = p.connect(p.DIRECT)

        # Get URDF directory path and ensure mesh files are accessible
        current_dir = os.path.dirname(os.path.abspath(__file__))
        urdf_dir = os.path.join(current_dir, "urdf")
        mesh_dir = os.path.join(urdf_dir, "meshes")
        self.urdf_path = os.path.join(urdf_dir, "realman.urdf")

        print(f"Using URDF at: {self.urdf_path}")
        print(f"Mesh directory: {mesh_dir}")

        # Verify mesh files exist
        required_meshes = [
            "base_link.STL",
            "link1.STL",
            "link2.STL",
            "link3.STL",
            "link4.STL",
            "link5.STL",
            "link6.STL",
            "link7.STL",
        ]
        for mesh in required_meshes:
            mesh_path = os.path.join(mesh_dir, mesh)
            if not os.path.exists(mesh_path):
                raise FileNotFoundError(f"Required mesh file not found: {mesh_path}")
            print(f"Found mesh file: {mesh}")

        self.ik_solver = PybulletIK(self, self.urdf_path, mesh_dir, self.is_radian)

    def activation(self):
        # For the first robot (left), use TRIPLE_MODE
        if self.arm_ip == "192.168.10.18":  # Right robot
            self.robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
            self.handle = self.robot.rm_create_robot_arm(self.arm_ip, 8080)
        # For the second robot (right), use DUAL_MODE to avoid UDP monitoring conflicts
        elif self.arm_ip == "192.168.10.19":  # Right robot
            self.robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
            self.handle = self.robot.rm_create_robot_arm(self.arm_ip, 8080)
        else:
            raise ValueError(f"Invalid arm IP: {self.arm_ip}")
        print("机械臂ID：", self.handle.id)

        software_info = self.robot.rm_get_arm_software_info()
        if software_info[0] == 0:
            print("\n================== Arm Software Information ==================")
            print("Arm Model: ", software_info[1]["product_version"])
            print(
                "Algorithm Library Version: ",
                software_info[1]["algorithm_info"]["version"],
            )
            print(
                "Control Layer Software Version: ",
                software_info[1]["ctrl_info"]["version"],
            )
            print(
                "Dynamics Version: ", software_info[1]["dynamic_info"]["model_version"]
            )
            print(
                "Planning Layer Software Version: ",
                software_info[1]["plan_info"]["version"],
            )
            print("==============================================================\n")
        else:
            print(
                "\nFailed to get arm software information, Error code: ",
                software_info[0],
                "\n",
            )

        print(self.arm_ip + " is activated")
        self.reset()
        return True

    def set_new_origin(self):
        pose = self.robot.rm_get_current_arm_state()[1]["pose"]
        # print("pose:"+str(pose))
        new_origin = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=pose[-1:-4:-1], degrees=not self.is_radian
            ),
            # rotation=Rotation.from_euler(
            #     seq="ZYX", angles=pose[3:6], degrees=not self.is_radian
            # ),
            translation=pose[0:3],
        )
        self.arm_origin = new_origin
        return None

    def teleop_convert(self, tf):
        # print("tf:"+str(tf))
        tf_translation = tf[:3]
        tf_rotation = Rotation.from_quat(tf[3:7])
        arm_origin_euler = self.arm_origin.to_rep(
            to_rep="euler", seq="ZYX", degrees=not self.is_radian, euler_in_rpy=True
        )
        self.logger.info(f"arm_origin: {arm_origin_euler}")
        self.logger.info(f"tf_rotation: {tf[3:7]}")

        # Create transformation for rotating
        if self.arm_ip == "192.168.10.18":
            angles = [180, -70, 0]  # [Z, Y, X] in degrees
        elif self.arm_ip == "192.168.10.19":
            angles = [0, 70, 0]
        else:
            raise ValueError(f"Invalid arm IP: {self.arm_ip}")

        rotation_transform = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=angles, degrees=True  # [Z, Y, X] in degrees
            ),
            translation=np.zeros(3),
        )

        tf_teleop = Transform(rotation=tf_rotation, translation=tf_translation)

        tf_target_ee = rotation_transform\
            * self.arm_origin\
            * self.fixed_teleop_to_ee.inverse()\
            * tf_teleop\
            * self.fixed_teleop_to_ee
        target_ee = tf_target_ee.to_rep(
            to_rep="euler", seq="ZYX", degrees=not self.is_radian, euler_in_rpy=True
        )

        return np.concatenate([target_ee, tf[7:]])

    def close(self):
        print("Closing robot connections...")
        # time.sleep(5)
        self.robot.rm_set_arm_pause()
        self.robot.rm_delete_robot_arm()

    def step(self, next_pose: list, states: dict = None):
        if states is None:
            states = self.get_state()
        gripper_position = next_pose[6]

        joint_solution = self.ik_solver.ik(np.array(next_pose[:6]), states)
        self.logger.info(f"joint_solution: {joint_solution}")
        if self.updated_version:
            msg = self.robot.rm_movej_follow(joint_solution.tolist())
            self.logger.info(f"msg: {msg}")
            # msg = self.robot.rm_movej_canfd(joint_solution.tolist(),True, 0, 2, 400)
        else:
            msg = self.robot.rm_movej_canfd(joint_solution.tolist(), True)
            # msg = self.robot.rm_movej_canfd(joint_solution.tolist(), True)
        # Linear interpolation for gripper position: 0->1000, 1->50
        mapped_gripper_position = 1000 - (1000 - 50) * gripper_position
        # self.logger.info(f"mapped_gripper_position: {mapped_gripper_position}")
        msg = self.robot.rm_set_gripper_position(int(mapped_gripper_position), False, 1)
        # self.logger.info(f"msg: {msg}")
        return None

    def reset(self):
        print("homing")
        msg = self.robot.rm_movej(self.robot_home, 20, 0, 0, 0)
        assert msg == 0, f"Home error: {msg}"
        return None

    def get_state(self) -> Dict[str, np.ndarray]:
        pose = self.robot.rm_get_current_arm_state()[1]
        if self.is_radian:
            ee_pose = np.array(pose["pose"])
            joint_angle = np.array(pose["joint"]) * np.pi / 180
        else:
            ee_pose = np.array(pose["pose"])
            ee_pose_pos = ee_pose[0:3]
            ee_pose_rot = ee_pose[3:6]
            ee_pose = np.concatenate([ee_pose_pos, ee_pose_rot * 180 / np.pi])
            joint_angle = np.array(pose["joint"])

        return {"ee_pose": ee_pose, "joint_angle": joint_angle}

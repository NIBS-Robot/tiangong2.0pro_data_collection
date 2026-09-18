import numpy as np
import time
from diff_ik import DiffIK
# import pybullet as p
# import pybullet_data
import os
from robot_common.utils.transform_util import Rotation
# from robot_common.robot_setups.common.ik.pybullet_ik import PybulletIK
# from Robotic_Arm.rm_robot_interface import *


class DummyRobot:
    def __init__(self):
        pass


class test_diff_ik:
    def __init__(self):
        self.robot = DummyRobot()

        # Get URDF directory path and ensure mesh files are accessible
        self.urdf_dir = os.path.join(
            "/home/us-shared/code/policy_learning_pipline/robot_learning/robot/realman",
            "urdf",
        )
        self.mesh_dir = os.path.join(self.urdf_dir, "meshes")
        self.urdf_path = os.path.join(self.urdf_dir, "realman.urdf")

        print(f"Using URDF at: {self.urdf_path}")
        print(f"Mesh directory: {self.mesh_dir}")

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
            mesh_path = os.path.join(self.mesh_dir, mesh)
            if not os.path.exists(mesh_path):
                raise FileNotFoundError(f"Required mesh file not found: {mesh_path}")
            print(f"Found mesh file: {mesh}")


if __name__ == "__main__":
    test = test_diff_ik()
    diff_ik = DiffIK(test.robot, urdf_path=test.urdf_path, mesh_dir=test.mesh_dir)

    # Test positions (in meters)
    test_positions = [
        [74.516, -300.687, 640.94],
        [75.516, -300.687, 620.94],
        [75.516, -300.687, 600.94],
        [80.516, -340.687, 600.94],
        [70.516, -380.687, 600.94],
        [70.516, -380.687, 570.94],
        [70.516, -410.687, 560.94],
        [50.516, -410.687, 530.94],
        [50.516, -440.687, 530.94],
        [52.516, -448.687, 500.94],
        [52.516, -468.687, 480.94],
        [52.516, -488.687, 460.94],
    ]
    test_positions = (np.array(test_positions) / 1000.0).tolist()

    # Test orientations (in euler angles, radians)
    test_orientations = [
        [-2.225, 1.397, 2.54],
        [-2.225, 1.397, 2.54],
        [-2.025, 1.097, 2.14],
        [-1.725, 1.097, 1.54],
        [-1.725, 1.097, 2.54],
        [-1.925, 0.897, 2.54],
        [-2.125, 0.897, 2.34],
        [-2.125, 0.997, 2.34],
        [-2.125, 1.297, 2.34],
        [-2.125, 1.297, 2.54],
        [-2.125, 1.297, 2.84],
        [-2.525, 1.297, 2.84],
    ]
    # pybullet_ik = PybulletIK(test.robot, urdf_path=test.urdf_path, mesh_dir=test.mesh_dir)
    # current_state = {'joint_angle': np.array(diff_ik.get_current_joint_angles())}
    # print("current_state", current_state)

    # ik_params = rm_inverse_kinematics_params_t(
    #     q_in=diff_ik.get_current_joint_angles(),  # Current joint angles
    #     q_pose=np.array([-0.017085, -0.080803, 0.84129, 0.095, 0.314, -1.459]),   # Target pose [x,y,z,r,p,y]
    #     flag=1  # 1 for Euler angles
    # )
    # robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    # handle = robot.rm_create_robot_arm("192.168.10.18", 8080)
    # status, joint_solution = robot.rm_algo_inverse_kinematics(ik_params)
    # print("solution", joint_solution)

    # # joint_solution = pybullet_ik.ik(np.array([-0.017085, -0.080803, 0.84129, -1.459, 0.314, 0.095]), current_state)
    # # print("joint_solution", joint_solution)
    # joint_solution = np.array(joint_solution) * np.pi / 180
    # diff_ik.visualize_ik(joint_solution)
    # position, orientation, relative_position = diff_ik.get_current_pose()
    # print("position: ", position)
    # print("Orientations:", Rotation.from_quat([orientation[0], orientation[1], orientation[2], orientation[3]]).as_euler('xyz'))
    home = np.array([-65.7, 21, -28.5, 2.8, 6.175, 73.771, -0.337]) * np.pi / 180.0
    diff_ik.visualize_ik(home)

    for target_position, target_orientation in zip(test_positions, test_orientations):
        current_joint_angles = np.array(diff_ik.get_current_joint_angles())
        position, orientation, relative_position = diff_ik.get_current_pose()
        # Convert quaternion to Euler angles and combine with position
        ee_pose = np.array(
            [
                *position,
                *Rotation.from_quat(
                    [orientation[0], orientation[1], orientation[2], orientation[3]]
                ).as_euler("xyz"),
            ]
        )

        current_state = {"joint_angle": current_joint_angles, "ee_pose": ee_pose}
        print("before move current_state", current_state)

        # Combine position and orientation into target pose
        target_pose = np.array(target_position + target_orientation)
        print("target_pose", target_pose)

        start_time = time.time()  # Start the timer
        joint_solution = diff_ik.ik(target_pose, current_state)
        end_time = time.time()  # End the timer

        print(f"IK computation time: {(end_time - start_time)*1000:.6f} ms")
        joint_solution = diff_ik.ik(target_pose, current_state)

        # Update current state for next iteration
        current_state["joint_angle"] = joint_solution

        diff_ik.visualize_ik(joint_solution)

        current_joint_angles = np.array(diff_ik.get_current_joint_angles())
        position, orientation, relative_position = diff_ik.get_current_pose()
        # Convert quaternion to Euler angles and combine with position
        ee_pose = np.array(
            [
                *position,
                *Rotation.from_quat(
                    [orientation[0], orientation[1], orientation[2], orientation[3]]
                ).as_euler("xyz"),
            ]
        )

        current_state = {"joint_angle": current_joint_angles, "ee_pose": ee_pose}
        print("after move current_state", current_state)

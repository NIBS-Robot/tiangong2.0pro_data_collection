"""
Author: Jihai Zhao jihai518@gmail.com
Date: 2025-01-23 10:41:28
LastEditors: Jihai Zhao jihai518@gmail.com
LastEditTime: 2025-01-30 17:00:00
FilePath: /code/policy_learning_pipline/robot_learning/robot/common/ik/diff_ik.py
Description: from https://isaac-sim.github.io/IsaacLab/main/_modules/isaaclab/controllers/differential_ik.html#DifferentialIKController
"""

from robot_common.robot_setups.common.ik.base_ik import BaseIK
from robot_common.utils.transform_util import Rotation
from robot_common.robot_setups.base_robot_control import BaseRobotControl
import numpy as np
from typing import Dict, Any
import logging
import pybullet as p
import pybullet_data
import torch
import time


class DiffIK(BaseIK):
    def __init__(
        self, robot: BaseRobotControl, urdf_path: str, mesh_dir: str, is_radius: bool = True
    ):
        super().__init__()
        self.robot = robot
        self.is_radius = is_radius
        self._device = torch.device("cpu")
        self.logger = logging.getLogger(__name__)

        # Initialize PyBullet
        p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        # Load robot model
        self.robot_id = p.loadURDF(
            urdf_path,
            basePosition=[0, 0, 0],
            baseOrientation=[0, 0, 0, 1],
            useFixedBase=True,
        )
        self.eef_link_index = 6  # End effector link index

        # IK config four different methods user can choose
        # dls(damped least squares)
        # trans(Jacobian transpose) worst one
        # pinv (Jacobian pseudo-inverse)
        # svd (adaptive SVD)
        self.cfg = type(
            "Config",
            (),
            {
                "ik_method": "svd",  # damped least squares
                "ik_params": {
                    "lambda_val": 0.02,  # damping factor
                    "k_val": 0.45,
                    "min_singular_value": 1e-3,
                },  # SVD reqiures
            },
        )()

        # Initialize previous state
        self.previous_joint = None
        self.ee_pos_cur = None
        self.ee_quat_cur = None

    def ik(self, target_pose: np.ndarray, current_state: Dict[str, Any]) -> np.ndarray:
        # Get current joint positions (already in radians)
        current_joints = current_state["joint_angle"]
        current_pose = current_state["ee_pose"]
        current_position = current_pose[:3]
        # current_orientation = Rotation.from_euler('XYZ', current_pose[3:][::-1]).as_quat()
        current_orientation = current_pose[3:]

        # Extract target position and orientation
        position = target_pose[:3]
        # Assuming target_pose[3:] is in radians and ZYX order
        # orientation = Rotation.from_euler('ZYX', target_pose[3:][::-1]).as_quat()
        orientation = target_pose[3:]

        # Get current end-effector state for error computation
        self.ee_pos_cur = torch.tensor(
            current_position, dtype=torch.float32, device=self._device
        )
        if self.ee_pos_cur.dim() == 1:
            self.ee_pos_cur = self.ee_pos_cur.unsqueeze(0)
        self.ee_quat_cur = torch.tensor(
            current_orientation, dtype=torch.float32, device=self._device
        )
        if self.ee_quat_cur.dim() == 1:
            self.ee_quat_cur = self.ee_quat_cur.unsqueeze(0)

        # Calculate Jacobian using PyBullet
        linear_jacobian, angular_jacobian = p.calculateJacobian(
            self.robot_id,
            self.eef_link_index,
            # [0.000714238382876259, -0.000396711987952758, -0.0126723660946126],  # Local position on the link
            [0, 0, 0],
            current_joints.tolist(),
            [0.0] * len(current_joints),  # Joint velocities
            [0.0] * len(current_joints),  # Joint accelerations
        )
        self.logger.info(f"linear_jacobian: {linear_jacobian}")

        # Calculate IK solution
        joint_solution = self.calculate_ik(
            position, orientation, current_joints, linear_jacobian, angular_jacobian
        )

        # Solution is already in radians
        return np.degrees(joint_solution)
        # return joint_solution

    def calculate_ik(
        self,
        translation,
        orientation,
        current_joint=None,
        linear_jacobian=None,
        angular_jacobian=None,
    ):
        try:
            # Convert inputs to torch tensors
            ee_pos = torch.tensor(
                translation, dtype=torch.float32, device=self._device
            ).unsqueeze(0)
            ee_rot = torch.tensor(
                orientation, dtype=torch.float32, device=self._device
            ).unsqueeze(0)
            joint_pos = torch.tensor(
                current_joint, dtype=torch.float32, device=self._device
            ).unsqueeze(0)

            # Convert Jacobian to torch tensor and combine linear and angular parts
            jacobian = torch.tensor(
                np.vstack([linear_jacobian, angular_jacobian]),
                dtype=torch.float32,
                device=self._device,
            ).unsqueeze(0)

            # Compute new joint positions using differential IK
            joint_pos = self.compute(ee_pos, ee_rot, jacobian, joint_pos)

            # Get joint angles in radians
            joint_angles_rad = joint_pos[0].cpu().numpy()

            # Wrap joint angles to be within -180 to 180 degrees
            joint_angles_rad = (joint_angles_rad + np.pi) % (2 * np.pi) - np.pi

            # Update previous joint angles (in radians)
            self.previous_joint = joint_angles_rad

            return joint_angles_rad

        except Exception as e:
            print(f"Error in calculate_ik: {str(e)}")
            import traceback

            traceback.print_exc()
            raise

    def compute_pose_error(
        self,
        target_pos,
        target_rot,
        current_pos,
        current_rot,
        rot_error_type="axis_angle",
    ):
        try:
            # Ensure all inputs are 2D tensors [batch_size, dimension]
            if target_pos.dim() == 1:
                target_pos = target_pos.unsqueeze(0)
            if current_pos.dim() == 1:
                current_pos = current_pos.unsqueeze(0)
            if target_rot.dim() == 1:
                target_rot = target_rot.unsqueeze(0)
            if current_rot.dim() == 1:
                current_rot = current_rot.unsqueeze(0)

            # Position error [batch_size, 3]
            position_error = target_pos - current_pos

            # Convert Euler angles to Rotation objects
            current_rotation = Rotation.from_euler("xyz", current_rot.cpu())
            desired_rotation = Rotation.from_euler("xyz", target_rot.cpu())

            relative_rotation = desired_rotation * current_rotation.inv()

            if rot_error_type == "axis_angle":
                # Axis-angle representation (axis * angle)
                axis_angle = (
                    relative_rotation.as_rotvec()
                )  # Returns axis * angle (vector)
                rotation_error = axis_angle

            return position_error, rotation_error

        except Exception as e:
            print(f"Error in compute_pose_error: {str(e)}")
            import traceback

            traceback.print_exc()
            return position_error, torch.zeros_like(position_error)

    def compute(self, ee_pos, ee_rot, jacobian, joint_pos):
        try:
            position_error, axis_angle_error = self.compute_pose_error(
                ee_pos,
                ee_rot,
                self.ee_pos_cur,
                self.ee_quat_cur,
                rot_error_type="axis_angle",
            )

            # Ensure both errors are 2D tensors [batch_size, dimension]
            if position_error.ndim == 1:
                position_error = position_error.unsqueeze(0)

            # Convert axis_angle_error to a tensor if it's a numpy array
            if isinstance(axis_angle_error, np.ndarray):
                axis_angle_error = torch.tensor(
                    axis_angle_error, dtype=torch.float32, device=self._device
                )

            if axis_angle_error.ndim == 1:
                axis_angle_error = axis_angle_error.unsqueeze(0)

            pose_error = torch.cat((position_error, axis_angle_error), dim=1)
            delta_joint_pos = self._compute_delta_joint_pos(
                delta_pose=pose_error, jacobian=jacobian
            )

            result = joint_pos + delta_joint_pos
            return result

        except Exception as e:
            print(f"Error in compute: {str(e)}")
            import traceback

            traceback.print_exc()
            raise

    """
    Helper functions.
    """

    def _compute_delta_joint_pos(
        self, delta_pose: torch.Tensor, jacobian: torch.Tensor
    ) -> torch.Tensor:
        try:
            if self.cfg.ik_method == "dls":  # damped least squares
                lambda_val = self.cfg.ik_params["lambda_val"]
                jacobian_T = torch.transpose(jacobian, dim0=1, dim1=2)
                lambda_matrix = (lambda_val**2) * torch.eye(
                    n=jacobian.shape[1], device=self._device
                )
                delta_joint_pos = jacobian_T @ torch.inverse(jacobian @ jacobian_T + lambda_matrix)\
                    @ delta_pose.unsqueeze(-1)
                delta_joint_pos = delta_joint_pos.squeeze(-1)
            elif self.cfg.ik_method == "trans":  # Jacobian transpose
                # parameters
                k_val = self.cfg.ik_params["k_val"]
                # computation
                jacobian_T = torch.transpose(jacobian, dim0=1, dim1=2)
                delta_joint_pos = k_val * jacobian_T @ delta_pose.unsqueeze(-1)
                delta_joint_pos = delta_joint_pos.squeeze(-1)

            elif self.cfg.ik_method == "pinv":  # Jacobian pseudo-inverse
                # parameters
                k_val = self.cfg.ik_params["k_val"]
                # computation
                jacobian_pinv = torch.linalg.pinv(jacobian)
                delta_joint_pos = k_val * jacobian_pinv @ delta_pose.unsqueeze(-1)
                delta_joint_pos = delta_joint_pos.squeeze(-1)

            elif self.cfg.ik_method == "svd":  # adaptive SVD
                # parameters
                k_val = self.cfg.ik_params["k_val"]
                min_singular_value = self.cfg.ik_params["min_singular_value"]
                # computation
                # U: 6xd, S: dxd, V: d x num-joint
                U, S, Vh = torch.linalg.svd(jacobian)
                S_inv = 1.0 / S
                S_inv = torch.where(
                    S > min_singular_value, S_inv, torch.zeros_like(S_inv)
                )
                jacobian_pinv = (
                    torch.transpose(Vh, dim0=1, dim1=2)[:, :, :6]
                    @ torch.diag_embed(S_inv)
                    @ torch.transpose(U, dim0=1, dim1=2)
                )
                delta_joint_pos = k_val * jacobian_pinv @ delta_pose.unsqueeze(-1)
                delta_joint_pos = delta_joint_pos.squeeze(-1)

            return delta_joint_pos

        except Exception as e:
            print(f"Error in _compute_delta_joint_pos: {str(e)}")
            import traceback

            traceback.print_exc()
            raise

    """
    Helper functions for PyBullet simulation.
    """

    def get_current_joint_angles(self):
        """Get current joint angles from PyBullet simulation"""
        joint_states = []
        for i in range(7):
            state = p.getJointState(self.robot_id, i)
            joint_states.append(state[0])  # state[0] contains the angle
        return joint_states[:7]  # Return only the first 7 joints

    def get_current_pose(self):
        """Get current end-effector pose from PyBullet simulation"""
        link_state = p.getLinkState(
            self.robot_id,
            self.eef_link_index,
            computeLinkVelocity=1,
            computeForwardKinematics=1,
        )
        if link_state is None:
            print(f"Error: Could not get link state for link {self.eef_link_index}")
            # Return a default pose to prevent crashes
            return [0, 0, 0], [0, 0, 0, 1]

        position = link_state[4]  # world position of center of mass
        orientation = link_state[5]  # world orientation of center of mass (quaternion)
        relative_position = link_state[4]
        # print("link_state", link_state[2])
        return position, orientation, relative_position

    def visualize_ik(self, joint_solution):
        # start_time = time.time()

        for i, joint_angle in enumerate(joint_solution):
            p.resetJointState(self.robot_id, i, joint_angle)
        p.stepSimulation()
        time.sleep(3)

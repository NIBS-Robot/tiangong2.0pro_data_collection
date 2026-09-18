"""
Author: Jihai Zhao jihai518@gmail.com
Date: 2025-01-23 11:41:28
LastEditors: Jihai Zhao jihai518@gmail.com
LastEditTime: 2025-01-24 17:00:00
FilePath: /code/policy_learning_pipline/robot_learning/robot/common/ik/realman_ik.py
Description:
"""

from robot_common.robot_setups.common.ik.base_ik import BaseIK
# from robot_common.utils.transform_util import Rotation
from robot_common.robot_setups.base_robot_control import BaseRobotControl
from Robotic_Arm.rm_robot_interface import rm_inverse_kinematics_params_t
import numpy as np
from typing import Dict, Any
import logging


class RealmanIK(BaseIK):
    def __init__(
        self,
        robot: BaseRobotControl,
        urdf_path: str = None,
        mesh_dir: str = None,
        is_radius: bool = True,
    ):
        super().__init__()
        self.robot = robot
        self.is_radius = is_radius
        self.logger = logging.getLogger(__name__)

    def ik(self, target_pose: np.ndarray, current_state: Dict[str, Any]) -> np.ndarray:
        self.logger.info(f"target_pose: {target_pose}")
        # Disable redundant parameter traversal mode
        self.robot.robot.rm_algo_set_redundant_parameter_traversal_mode(True)

        # Prepare current joint angles
        current_angles = np.array(current_state["joint_angle"]) * 180 / np.pi

        # Create IK parameters
        ik_params = rm_inverse_kinematics_params_t(
            q_in=current_angles.tolist(),  # Current joint angles
            q_pose=target_pose.tolist(),  # Target pose [x,y,z,r,p,y]
            flag=1,  # 1 for Euler angles
        )

        # Call RealMan's IK solver
        status, joint_solution = self.robot.robot.rm_algo_inverse_kinematics(ik_params)
        self.logger.info(f"joint_solution: {joint_solution}")

        if status != 0:
            self.logger.warning(f"IK solver failed with status {status}")
            return current_angles  # Return current angles if IK fails

        return np.array(joint_solution)

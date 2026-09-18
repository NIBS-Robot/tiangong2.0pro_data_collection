'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-01-19 11:41:28
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-11 13:18:56
FilePath: /code/policy_learning_pipline/robot_learning/robot/common/ik/pybullet_ik.py
Description: 
'''
from robot_common.robot_setups.common.ik.base_ik import BaseIK
from robot_common.utils.transform_util import Rotation
from robot_common.robot_setups.base_robot_control import BaseRobotControl
import numpy as np
import pybullet as p
import pybullet_data
import os
from typing import Dict, Any
import logging


class PybulletIK(BaseIK):
    def __init__(self, robot: BaseRobotControl, urdf_path: str, mesh_dir: str, is_radius: bool = True):
        super().__init__()
        self.robot = robot
        physicsClient = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setAdditionalSearchPath(urdf_path)
        p.setAdditionalSearchPath(mesh_dir)
        p.setGravity(0, 0, -9.81)
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
            self.logger.addHandler(handler)
        try:
            self.robot_id = p.loadURDF(urdf_path, useFixedBase=True)
            print(f"Successfully loaded URDF with robot_id: {self.robot_id}")

            self.num_joints = p.getNumJoints(self.robot_id)
            print("Joint information:")
            for i in range(self.num_joints):
                joint_info = p.getJointInfo(self.robot_id, i)
                print(f"Joint {i}: {joint_info[1].decode('utf-8')}")
        except p.error as e:
            p.disconnect(physicsClient)
            raise Exception(f"Failed to load URDF: {str(e)}\n"
                          f"URDF path: {self.urdf_path}\n"
                          f"URDF exists: {os.path.exists(self.urdf_path)}\n"
                          f"Mesh dir exists: {os.path.exists(mesh_dir)}\n"
                          f"Mesh dir contents: {os.listdir(mesh_dir)}")
        self.eef_link_index = 6  # End effector link index
        self.previous_joint = None
        self.is_radius = is_radius
        
        print(f"Initialized robot with {self.num_joints} joints")

        return
    
    def ik(self, target_pose: np.ndarray, current_state: Dict[str, Any]) -> np.ndarray:
        if not self.is_radius:
            position = target_pose[:3].tolist()
            orientation = Rotation.from_euler('ZYX', np.radians(target_pose[3:][::-1])).as_quat()
            current_angles = np.radians(current_state['joint_angle'])
        else:
            position = target_pose[:3].tolist()
            orientation = Rotation.from_euler('ZYX', target_pose[3:][::-1]).as_quat()
            current_angles = current_state['joint_angle']

        for i in range(self.num_joints):
            p.resetJointState(self.robot_id, i, current_angles[i])

        print(f"target_pose: {target_pose}")
        print(f"position: {position}")
        joint_angles = p.calculateInverseKinematics(
            bodyUniqueId=self.robot_id,
            endEffectorLinkIndex=self.eef_link_index,
            targetPosition=position,
            targetOrientation=orientation,
            maxNumIterations=200,
            residualThreshold=1e-6,
        )

        # Convert to numpy array for easier manipulation
        joint_angles = np.array(joint_angles[:self.eef_link_index + 1])
        current_angles = np.array(current_angles[:self.eef_link_index + 1])
        
        # Check joint movement limits
        joint_diffs = np.abs(np.degrees(joint_angles) - np.degrees(current_angles))
        max_allowed_diff = 60.0  # Maximum allowed movement in degrees
        
        if np.any(joint_diffs > max_allowed_diff):
            problematic_joints = np.where(joint_diffs > max_allowed_diff)[0]
            error_msg = f"Joint movement too large! Joints {problematic_joints} moved by {joint_diffs[problematic_joints]} degrees"
            self.logger.error(error_msg)
            raise ValueError(error_msg)

        self.logger.info(f"joint_angles: {np.degrees(joint_angles)}")
        self.logger.info(f"current_angles: {np.degrees(current_angles)}")
        self.logger.info(f"joint_diffs: {joint_diffs}")
        
        return np.degrees(joint_angles)

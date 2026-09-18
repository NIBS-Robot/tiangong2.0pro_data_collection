#!/usr/bin/env python3
"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-20 17:23:31
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-20 17:28:51
FilePath: /code/projects/robot_learning/robot_learning/deployment/node/policy/run_transporter.py
Description: Standalone script to run transporter network without dora framework
"""

import os
import sys
import time
import json
import cv2
import numpy as np
import pyrealsense2 as rs
from typing import Optional, Tuple, List

from robot_common.robot_setups.xarm.control.xarm_dual_new_origin import XarmDualRobot
from policy_learning.transporter_net.non_equi_transporter import (
    TransporterAgent as non_equi_agent,
)
from policy_learning.transporter_net.equivariant_transporter import (
    TransporterAgent as equ_agent,
)
from robot_common.utils.fused_heightmap import get_fused_heightmap
import policy_learning.transporter_net.utils.utils as utils
import matplotlib.pyplot as plt
from policy_learning.transporter_net.utils.dataset_stats import load_stats
import argparse

# Add project paths
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../.."))


def show_image_fallback(img, title="Action Prediction"):
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()


parser = argparse.ArgumentParser(description="ravens")
parser.add_argument("--equ", action="store_true", default=False)
parser.add_argument("--non", action="store_true", default=True)

args = parser.parse_args()


class TransporterRobotController:
    """Standalone controller for transporter network with xarm robot"""

    def __init__(self):
        # Configuration from environment or defaults
        self.xarm_ip = os.getenv("XARM_IP", "192.168.10.241")
        self.ckpt_path = os.getenv(
            "CKPT_PATH",
            "/home/qtus/transporter_net_xyz_rpy/",
        )
        # self.ckpt_path = os.getenv("CKPT_PATH", "/home/qtus/code/projects/robot_learning/robot_learning/data_collection_dora/graph/data/test/block-insertion-10-0")

        self.n_iters = int(os.getenv("N_ITERS", "3000"))
        self.hand_eye_calib_path = os.getenv(
            "HAND_EYE_CALIBRATION_PATH",
            "../../../data_collection_dora/graph/calibration_data/EYE_IN_HAND_calibration.json",
        )
        self.camera_serial = os.getenv("CAMERA_SERIAL", "218622270938")

        # Camera settings
        self.image_width = 640
        self.image_height = 480
        self.fps = 30

        # Robot and model instances
        self.robot = None
        self.agent = None
        self.camera_pipeline = None

        # Camera calibration
        self.camera_config = None

        # Heightmap parameters
        # the size therefore should be 240 * 400
        self.bounds = np.array([[0.240, 0.500], [-0.205, 0.228], [0.0, 0.5]])
        self.pix_size = 0.001083
        self.crop_w = 0
        self.crop_h = 220

        # Data collection
        self.color_list = []
        self.depth_list = []
        self.configs_list = []

        # Control flags
        self.running = True
        self.current_action = None
        self.current_combined_map = None

    def initialize_robot(self):
        """Initialize the xarm robot"""
        print(f"[TransporterController] Initializing robot with IP: {self.xarm_ip}")
        try:
            self.robot = XarmDualRobot(
                xarm_ip=self.xarm_ip, is_radian=True, is_gripper_enabled=True
            )
            self.robot.activation()
            time.sleep(1.0)
            self.robot.reset()
            time.sleep(2.0)
            print("[TransporterController] Robot initialized successfully")
            return True
        except Exception as e:
            print(f"[TransporterController] Failed to initialize robot: {e}")
            return False

    def initialize_model(self):
        """Initialize the transporter network model"""
        print(f"[TransporterController] Loading model from: {self.ckpt_path}")
        try:
            dataset_stats = load_stats(
                "/home/qtus/code/projects/robot_learning/robot_learning/script/dataset_stats.npy"
            )
            if args.equ:
                self.agent = equ_agent(
                    name="pick_and_place_equ",
                    task="",
                    root_dir=self.ckpt_path,
                    dataset_stats=dataset_stats,
                )
            elif args.non:
                self.agent = non_equi_agent(
                    name="pick_and_place_non",
                    task="",
                    root_dir=self.ckpt_path,
                    dataset_stats=dataset_stats,
                )
            else:
                raise ValueError("Invalid model type")
            self.agent.load(self.n_iters)
            print("[TransporterController] Model loaded successfully")
            return True
        except Exception as e:
            print(f"[TransporterController] Failed to load model: {e}")
            return False

    def load_camera_calibration(self):
        """Load hand-eye calibration"""
        if not os.path.exists(self.hand_eye_calib_path):
            print(
                f"[TransporterController] Calibration file not found: {self.hand_eye_calib_path}"
            )
            return False

        try:
            with open(self.hand_eye_calib_path, "r") as f:
                hand_eye_data = json.load(f)

            camera_to_ee = np.array(hand_eye_data["transformation_matrix"])
            camera_to_ee[:3, 3] = camera_to_ee[:3, 3] * 1000  # convert to mm
            intrinsic_matrix = np.array(hand_eye_data["camera_matrix"])
            distortion_coefficients = np.array(hand_eye_data["distortion_coefficients"])

            self.camera_config = {
                "intrinsics": intrinsic_matrix,
                "distortion_coefficients": distortion_coefficients,
                "camera_to_ee": camera_to_ee,
            }
            print("[TransporterController] Camera calibration loaded successfully")
            return True
        except Exception as e:
            print(f"[TransporterController] Failed to load calibration: {e}")
            return False

    def initialize_camera(self):
        """Initialize RealSense camera"""
        # COLOR_EXPOSURE = os.getenv("COLOR_EXPOSURE", 400)
        # DEPTH_EXPOSURE = os.getenv("DEPTH_EXPOSURE", 100)
        print(f"[TransporterController] Initializing camera: {self.camera_serial}")
        try:
            self.camera_pipeline = rs.pipeline()
            config = rs.config()
            config.enable_device(self.camera_serial)
            config.enable_stream(
                rs.stream.color,
                self.image_width,
                self.image_height,
                rs.format.rgb8,
                self.fps,
            )
            config.enable_stream(
                rs.stream.depth,
                self.image_width,
                self.image_height,
                rs.format.z16,
                self.fps,
            )

            profile = self.camera_pipeline.start(config)
            color_sensor = profile.get_device().first_depth_sensor()
            # Get depth scale
            depth_sensor = profile.get_device().first_depth_sensor()

            color_sensor.set_option(rs.option.enable_auto_exposure, 1)
            depth_sensor.set_option(rs.option.enable_auto_exposure, 1)

            self.depth_scale = depth_sensor.get_depth_scale()

            # Create alignment object
            self.align = rs.align(rs.stream.color)

            print("[TransporterController] Camera initialized successfully")
            return True
        except Exception as e:
            print(f"[TransporterController] Failed to initialize camera: {e}")
            return False

    def get_camera_observation(
        self, color_frame: rs.frame, aligned_depth_frame: rs.frame
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get color and depth images from camera"""
        try:
            if not color_frame or not aligned_depth_frame:
                return None, None

            # Convert to numpy arrays
            color_image = np.asanyarray(color_frame.get_data())
            aligned_depth_frame = rs.disparity_transform(True).process(
                aligned_depth_frame
            )
            aligned_depth_frame = rs.spatial_filter().process(aligned_depth_frame)
            aligned_depth_frame = rs.temporal_filter().process(aligned_depth_frame)
            aligned_depth_frame = rs.disparity_transform(False).process(
                aligned_depth_frame
            )
            aligned_depth_frame = rs.hole_filling_filter().process(aligned_depth_frame)
            depth_image = (
                np.asanyarray(aligned_depth_frame.get_data()) * self.depth_scale
            )

            # # Crop images to remove edge artifacts
            # h, w = color_image.shape[:2]
            # crop_h = 220
            # crop_w = 0
            # color_image = color_image[0:h-crop_h, crop_w:w-crop_w]
            # depth_image = depth_image[0:h-crop_h, crop_w:w-crop_w]

            # Filter depth image
            depth_image[depth_image < 0.1] = 0.0
            depth_image[depth_image > 0.5] = 0.0

            # Apply morphological operations to depth
            valid_mask = (depth_image > 0).astype(np.uint8)
            kernel = np.ones((5, 5), np.uint8)
            valid_mask = cv2.morphologyEx(valid_mask, cv2.MORPH_OPEN, kernel)
            valid_mask = cv2.morphologyEx(valid_mask, cv2.MORPH_CLOSE, kernel)
            depth_image = depth_image * valid_mask

            return color_image, depth_image
        except Exception as e:
            print(f"[TransporterController] Error getting camera observation: {e}")
            return None, None

    def pose_to_matrix(self, pose: np.ndarray) -> np.ndarray:
        """Convert 6D pose to 4x4 transformation matrix"""
        x, y, z, roll, pitch, yaw = pose[:6]

        # Create rotation matrix from Euler angles
        Rx = np.array(
            [
                [1, 0, 0],
                [0, np.cos(roll), -np.sin(roll)],
                [0, np.sin(roll), np.cos(roll)],
            ]
        )

        Ry = np.array(
            [
                [np.cos(pitch), 0, np.sin(pitch)],
                [0, 1, 0],
                [-np.sin(pitch), 0, np.cos(pitch)],
            ]
        )

        Rz = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        )

        # Combine rotations
        R = np.dot(Rz, np.dot(Ry, Rx))

        # Create transformation matrix
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, z]

        return T

    def capture_heightmap_data(self, pose_list: List[List[float]]):
        """Capture data for heightmap generation"""
        print("[TransporterController] Capturing heightmap data...")

        # # Create directory for saving images
        # import datetime

        # timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        # save_dir = f"captured_images_{timestamp}"
        # os.makedirs(save_dir, exist_ok=True)
        # print(f"[TransporterController] Created directory: {save_dir}")

        for i, pose in enumerate(pose_list):
            pose = np.array(pose).reshape(1, -1)
            print(
                f"[TransporterController] Executing pose {i + 1}/{len(pose_list)}: {pose}"
            )
            print(f"[TransporterController] Executing pose shape: {pose.shape}")
            # Get current robot state
            robot_state = self.robot.get_state()
            ee_pose = robot_state["ee_pose"]
            initial_pose = np.append(ee_pose, 0.0).reshape(1, -1)
            self.execute_action(
                np.concatenate([initial_pose, pose]), interpolation_num=40
            )

            time.sleep(1)

            # Get current robot state
            robot_state = self.robot.get_state()
            ee_pose = robot_state["ee_pose"]

            # Get fresh camera frames for current position
            frames = self.camera_pipeline.wait_for_frames()
            aligned_frames = self.align.process(frames)
            color_frame = aligned_frames.get_color_frame()
            aligned_depth_frame = aligned_frames.get_depth_frame()

            # Get camera observation from fresh frames
            color_image, depth_image = self.get_camera_observation(
                color_frame, aligned_depth_frame
            )
            print(f"[TransporterController] color_image shape: {color_image.shape}")
            print(f"[TransporterController] depth_image shape: {depth_image.shape}")
            if color_image is None or depth_image is None:
                print("[TransporterController] Failed to get camera observation")
                return False

            # Calculate camera pose in base frame
            ee_pose_matrix = self.pose_to_matrix(ee_pose)
            camera_to_base = ee_pose_matrix @ self.camera_config["camera_to_ee"]
            camera_to_base[:3, 3] = camera_to_base[:3, 3] / 1000.0  # convert to meter

            # Adjust intrinsics for cropped image
            adjusted_intrinsics = self.camera_config["intrinsics"].copy()
            # crop_h = 220
            # crop_w = 0
            # adjusted_intrinsics[0, 2] = adjusted_intrinsics[0, 2] - crop_w / 2
            # adjusted_intrinsics[1, 2] = adjusted_intrinsics[1, 2] - crop_h / 2

            # Create config for this view
            config = {
                "intrinsics": adjusted_intrinsics,
                "extrinsics": camera_to_base,
                "distortion_coefficients": self.camera_config[
                    "distortion_coefficients"
                ],
            }

            # Store data
            self.color_list.append(color_image)
            self.depth_list.append(depth_image)
            self.configs_list.append(config)

            print(f"[TransporterController] Captured view {len(self.color_list)}")
            time.sleep(1)

        print(f"[TransporterController] All images captured successfully")
        return True

    def generate_heightmap(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Generate fused heightmap from captured data"""
        if not self.color_list or not self.depth_list:
            print("[TransporterController] No data captured for heightmap generation")
            return None, None

        try:
            obs = {"color": self.color_list, "depth": self.depth_list}
            cmap, hmap = get_fused_heightmap(
                obs,
                self.configs_list,
                self.bounds,
                self.pix_size,
                self.crop_w,
                self.crop_h,
            )
            print(f"[TransporterController] cmap shape: {cmap.shape}")
            print(f"[TransporterController] cmap min: {cmap.min()}, max: {cmap.max()}")
            print(f"[TransporterController] hmap shape: {hmap.shape}")
            print(f"[TransporterController] hmap min: {hmap.min()}, max: {hmap.max()}")
            cmap_to_save = cv2.cvtColor(cmap, cv2.COLOR_RGB2BGR)
            return cmap_to_save, hmap
        except Exception as e:
            print(f"[TransporterController] Error generating heightmap: {e}")
            return None, None

    def go_prepick(self, action):
        """Go to prepare pick pose"""
        # Get current robot state
        robot_state = self.robot.get_state()
        ee_pose = robot_state["ee_pose"]

        # Process action based on command

        pose0_pos, pose0_rot = action["pose0"]
        pose0_pos = pose0_pos * 1000  # Convert to millimeters

        initial_pose = np.append(ee_pose, 0.0)
        action_prepare_pick = np.append(
            np.concatenate([pose0_pos[0:2], [400], pose0_rot]), 0.0
        )
        action = np.array([initial_pose, action_prepare_pick])

        return action

    def go_pick(self, action):
        """Go to place pose"""
        robot_state = self.robot.get_state()
        ee_pose = robot_state["ee_pose"]

        # Process action based on command
        pose0_pos, pose0_rot = action["pose0"]
        pose0_pos = pose0_pos * 1000  # Convert to millimeters
        pose0_pos[2] += 135  # Add gripper offset

        initial_pose = np.append(ee_pose, 0.0)
        action_pick = np.append(np.concatenate([pose0_pos, pose0_rot]), 1.0)

        return np.array([initial_pose, action_pick])

    def go_pickup(self):
        """Go to pickup pose"""
        robot_state = self.robot.get_state()
        ee_pose = robot_state["ee_pose"]

        initial_pose = np.append(ee_pose, 1.0)
        pickup_pose = initial_pose.copy()
        pickup_pose[2] += 155

        return np.array([initial_pose, pickup_pose])

    def go_preplace(self, action):
        """Go to prepare place pose"""
        robot_state = self.robot.get_state()
        ee_pose = robot_state["ee_pose"]

        # Process action based on command
        pose1_pos, pose1_rot = action["pose1"]

        pose1_pos = pose1_pos * 1000  # Convert to millimeters
        pose1_pos[2] += 280  # Add gripper offset and height

        initial_pose = np.append(ee_pose, 1.0)
        action_prepare_place = np.append(
            np.concatenate([pose1_pos[0:2], [400], pose1_rot]), 1.0
        )

        action = np.array([initial_pose, action_prepare_place])

        return action

    def go_place(self, action):
        """Go to place pose"""
        robot_state = self.robot.get_state()
        ee_pose = robot_state["ee_pose"]

        # Process action based on command
        pose1_pos, pose1_rot = action["pose1"]

        pose1_pos = pose1_pos * 1000  # Convert to millimeters
        pose1_pos[2] += 240  # Add gripper offset and height

        initial_pose = np.append(ee_pose, 1.0)
        action_place = np.append(np.concatenate([pose1_pos, pose1_rot]), 0.0)

        action = np.array([initial_pose, action_place])

        return action

    def get_model_action(
        self, cmap: np.ndarray, hmap: np.ndarray
    ) -> Optional[np.ndarray]:
        """Get action from transporter network"""
        # Get action from model
        action_pred = self.agent.act(cmap, hmap)

        return action_pred

    def convert_angle_variants(self, action: dict, command: str) -> dict:
        """Convert angle to equivalent representation based on discrete angle classification"""

        if command == "pick":
            pose_pos, pose_rot = action["pose0"]
            base_angle = pose_rot[2]
        else:
            pose_pos, pose_rot = action["pose1"]
            base_angle = pose_rot[2]

        # Normalize base angle to [-π, π] range
        def normalize_angle(angle):
            """Normalize angle to [-π, π] range"""
            while angle > np.pi:
                angle -= 2 * np.pi
            while angle <= -np.pi:
                angle += 2 * np.pi
            return angle

        # Discrete angle parameters (18 angle classes)
        num_angle_classes = 18
        angle_resolution = 2 * np.pi / num_angle_classes  # π/9 ≈ 20°

        # Normalize the base angle first
        normalized_base = normalize_angle(base_angle)

        # Find current discrete class
        current_class = round(normalized_base / angle_resolution) % num_angle_classes

        # Generate alternative angle representation for the same class
        class_angle_pos = current_class * angle_resolution
        class_angle_neg = class_angle_pos - 2 * np.pi

        # Choose the alternative that's most different from current angle
        alt_angle_pos = normalize_angle(class_angle_pos)
        alt_angle_neg = normalize_angle(class_angle_neg)

        # Pick the one that's further from the original
        if abs(normalized_base - alt_angle_pos) > abs(normalized_base - alt_angle_neg):
            converted_angle = alt_angle_pos
        else:
            converted_angle = alt_angle_neg

        # Create converted action
        converted_action = action.copy()
        if command == "pick":
            new_rot = pose_rot.copy()
            new_rot[2] = converted_angle
            converted_action["pose0"] = (pose_pos, new_rot)
        else:
            new_rot = pose_rot.copy()
            new_rot[2] = converted_angle
            converted_action["pose1"] = (pose_pos, new_rot)

        print(
            f"[AngleConverter] {np.degrees(normalized_base):.1f}° → {np.degrees(converted_angle):.1f}°"
        )

        return converted_action

    def visualize_action(
        self, action: np.ndarray, cmap: np.ndarray, hmap: np.ndarray, command: str
    ):
        """Visualize the predicted action on the heightmap"""
        try:
            print(f"[DEBUG] Starting visualization for {command}")
            print(f"[DEBUG] cmap shape: {cmap.shape}, hmap shape: {hmap.shape}")

            # Create visualization using color map
            vis_img = cmap.copy()
            print(f"[DEBUG] vis_img shape: {vis_img.shape}, dtype: {vis_img.dtype}")

            # # Convert RGB to BGR for OpenCV
            # if len(vis_img.shape) == 3 and vis_img.shape[2] == 3:
            #     vis_img = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)

            # Ensure image is in correct format (0-255 uint8)
            if vis_img.dtype != np.uint8:
                if vis_img.max() <= 1.0:
                    vis_img = (vis_img * 255).astype(np.uint8)
                else:
                    vis_img = vis_img.astype(np.uint8)

            print(
                f"[DEBUG] After conversion - vis_img shape: {vis_img.shape}, dtype: {vis_img.dtype}"
            )

            # Create depth visualization
            depth_vis = None
            if hmap is not None and hmap.size > 0:
                depth_vis = hmap.copy()
                print(
                    f"[DEBUG] depth_vis shape: {depth_vis.shape}, dtype: {depth_vis.dtype}"
                )

                # Normalize depth to 0-255 range
                if np.max(depth_vis) > 0:  # Avoid division by zero
                    depth_vis = (
                        (depth_vis - np.min(depth_vis))
                        / (np.max(depth_vis) - np.min(depth_vis))
                        * 255
                    ).astype(np.uint8)
                else:
                    depth_vis = np.zeros_like(depth_vis, dtype=np.uint8)

                # Convert to 3-channel for visualization
                if len(depth_vis.shape) == 2:
                    depth_vis = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)

                print(
                    f"[DEBUG] Normalized depth_vis shape: {depth_vis.shape}, dtype: {depth_vis.dtype}"
                )

            if command == "pick":
                pose_pos, pose_rot = action["pose0"]
                print(f"pick location {pose_pos}")
            else:
                pose_pos, pose_rot = action["pose1"]
                print(f"place location and theta {pose_pos} {pose_rot[2]}")

            print(f"bounds {self.bounds}")
            print(f"pix_size {self.pix_size}")

            pose_pix = utils.xyz_to_pix(pose_pos, self.bounds, self.pix_size)

            print(
                f"[DEBUG] World pos: {pose_pos}, Pixel pos: ({pose_pix[0]}, {pose_pix[1]})"
            )
            print(
                f"[DEBUG] Image bounds: width={vis_img.shape[1]}, height={vis_img.shape[0]}"
            )

            # Check if coordinates are within image bounds
            if (
                0 <= pose_pix[1] < vis_img.shape[1]
                and 0 <= pose_pix[0] < vis_img.shape[0]
            ):
                # Draw predicted action point on color image
                color = (0, 255, 0) if command == "pick" else (0, 0, 255)
                cv2.circle(vis_img, (int(pose_pix[1]), int(pose_pix[0])), 10, color, -1)

                # Draw rotation arrow
                yaw_angle = pose_rot[2]  # Get yaw rotation (around z-axis)
                arrow_length = 25
                end_x = int(pose_pix[1] + arrow_length * np.cos(yaw_angle))
                end_y = int(pose_pix[0] + arrow_length * np.sin(yaw_angle))

                # Draw arrow line
                cv2.arrowedLine(
                    vis_img,
                    (int(pose_pix[1]), int(pose_pix[0])),
                    (end_x, end_y),
                    color,
                    2,
                    tipLength=0.3,
                )

                # Create text with angle information
                angle_deg = np.degrees(yaw_angle)

                cv2.putText(
                    vis_img,
                    f"{command.upper()}",
                    (int(pose_pix[1]) - 10, int(pose_pix[0]) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1,
                )
                cv2.putText(
                    vis_img,
                    f"{angle_deg:.1f}°",
                    (int(pose_pix[1]) - 10, int(pose_pix[0]) + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.3,
                    color,
                    1,
                )
                print(
                    f"[DEBUG] Drew {command} circle at ({pose_pix[1]}, {pose_pix[0]}) with rotation {angle_deg:.1f}°"
                )

                # Draw predicted action point on depth image if available
                if depth_vis is not None:
                    cv2.circle(
                        depth_vis, (int(pose_pix[1]), int(pose_pix[0])), 10, color, -1
                    )

                    # Draw rotation arrow on depth image
                    cv2.arrowedLine(
                        depth_vis,
                        (int(pose_pix[1]), int(pose_pix[0])),
                        (end_x, end_y),
                        color,
                        2,
                        tipLength=0.3,
                    )

                    cv2.putText(
                        depth_vis,
                        f"{command.upper()}",
                        (int(pose_pix[1]) - 10, int(pose_pix[0]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        color,
                        1,
                    )
                    cv2.putText(
                        depth_vis,
                        f"{angle_deg:.1f}°",
                        (int(pose_pix[1]) - 10, int(pose_pix[0]) + 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.3,
                        color,
                        1,
                    )
            else:
                print(
                    f"[DEBUG] Coordinates ({pose_pix[1]}, {pose_pix[0]}) are outside image bounds!"
                )
                # Draw at center as fallback
                center_x, center_y = vis_img.shape[1] // 2, vis_img.shape[0] // 2
                color = (0, 255, 255)  # Yellow for out-of-bounds
                cv2.circle(vis_img, (center_x, center_y), 10, color, -1)

                # Draw rotation arrow for out-of-bounds case
                yaw_angle = pose_rot[2]  # Get yaw rotation (around z-axis)
                arrow_length = 25
                end_x = int(center_x + arrow_length * np.cos(yaw_angle))
                end_y = int(center_y + arrow_length * np.sin(yaw_angle))

                # Draw arrow line
                cv2.arrowedLine(
                    vis_img,
                    (center_x, center_y),
                    (end_x, end_y),
                    color,
                    2,
                    tipLength=0.3,
                )

                angle_deg = np.degrees(yaw_angle)

                cv2.putText(
                    vis_img,
                    f"{command.upper()}_OOB",
                    (center_x - 15, center_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1,
                )
                cv2.putText(
                    vis_img,
                    f"{angle_deg:.1f}°",
                    (center_x - 15, center_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.3,
                    color,
                    1,
                )

                if depth_vis is not None:
                    cv2.circle(depth_vis, (center_x, center_y), 10, color, -1)

                    # Draw rotation arrow on depth image for out-of-bounds case
                    cv2.arrowedLine(
                        depth_vis,
                        (center_x, center_y),
                        (end_x, end_y),
                        color,
                        2,
                        tipLength=0.3,
                    )

                    cv2.putText(
                        depth_vis,
                        f"{command.upper()}_OOB",
                        (center_x - 15, center_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        color,
                        1,
                    )
                    cv2.putText(
                        depth_vis,
                        f"{angle_deg:.1f}°",
                        (center_x - 15, center_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.3,
                        color,
                        1,
                    )

            # Show visualizations using matplotlib
            if depth_vis is not None:
                # Create subplot with both color and depth
                plt.figure(figsize=(12, 5))
                plt.subplot(1, 2, 1)
                plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
                plt.title(f"{command.upper()} Action - Color Map")
                plt.axis("off")

                plt.subplot(1, 2, 2)
                plt.imshow(cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB))
                plt.title(f"{command.upper()} Action - Depth Map")
                plt.axis("off")

                plt.tight_layout()
                plt.show()
            else:
                # Show only color image
                show_image_fallback(vis_img, f"{command.upper()} Action - Color Map")

        except Exception as e:
            print(f"[TransporterController] Error visualizing action: {e}")
            import traceback

            traceback.print_exc()

    def execute_action(self, action: np.ndarray, interpolation_num: int = 50) -> bool:
        """Execute action on robot with proper interpolation"""
        try:
            print(
                f"[TransporterController] Executing action with {action.shape[0]} steps"
            )

            # Interpolate between waypoints for smooth motion
            from robot_learning.common.action_util import (
                interpolate_action_with_gripper,
            )

            action_interpolated = interpolate_action_with_gripper(
                action, interpolation_num
            )
            print(
                f"[TransporterController] Interpolated to {len(action_interpolated)} smooth steps"
            )

            # Execute interpolated steps at proper frequency
            control_frequency = 50  # Hz (20ms between steps)
            dt = 1.0 / control_frequency

            for i, step in enumerate(action_interpolated):
                # Extract pose and gripper command
                pose = step[:6]
                gripper = step[6]

                # Create full action
                full_action = np.concatenate([pose, [gripper]])

                # Execute step
                self.robot.step(full_action)

                # Wait for proper timing
                time.sleep(dt)

            print("[TransporterController] Action execution completed")
            return True

        except Exception as e:
            print(f"[TransporterController] Error executing action: {e}")
            return False

    def get_user_input(self, prompt: str) -> str:
        """Get user input with prompt"""
        try:
            return input(f"[TransporterController] {prompt}: ").strip().lower()
        except KeyboardInterrupt:
            return "quit"

    def cleanup(self):
        """Cleanup resources"""
        print("[TransporterController] Cleaning up...")

        if self.camera_pipeline:
            self.camera_pipeline.stop()

        if self.robot:
            self.robot.reset()
            time.sleep(1.0)
            self.robot.close()

        cv2.destroyAllWindows()

    def run(self):
        """Main control loop"""
        print("[TransporterController] Starting Transporter Robot Controller")

        # Initialize components
        if not self.initialize_robot():
            return False

        if not self.initialize_model():
            self.cleanup()
            return False

        if not self.load_camera_calibration():
            self.cleanup()
            return False

        if not self.initialize_camera():
            self.cleanup()
            return False

        print("[TransporterController] All components initialized successfully")
        print("[TransporterController] Starting main control loop...")

        try:
            while self.running:
                print("\n" + "=" * 60)
                print("[TransporterController] Main Menu:")
                print("1. Start")
                print("2. Reset robot")
                print("3. Quit")

                choice = self.get_user_input("Enter choice (1-3)")

                if choice == "1":
                    pose_list = [
                        [450, -70, 400, 3.1415926, 0, 0, 0],
                        [450, 0, 400, 3.1415926, 0, 0, 0],
                        [450, 90, 400, 3.1415926, 0, 0, 0],
                        [370, 90, 400, 3.1415926, 0, 0, 0],
                        [370, 0, 400, 3.1415926, 0, 0, 0],
                        [370, -70, 400, 3.1415926, 0, 0, 0],
                        [295, 90, 400, 3.1415926, 0, 0, 0],
                        [295, 0, 400, 3.1415926, 0, 0, 0],
                        [295, -70, 400, 3.1415926, 0, 0, 0],
                    ]

                    self.capture_heightmap_data(pose_list)

                    cmap, hmap = self.generate_heightmap()
                    print("cmap min max", np.min(cmap), np.max(cmap))
                    print("hmap min max", np.min(hmap), np.max(hmap))

                    # Save fused color and height maps
                    if cmap is not None and hmap is not None:
                        import datetime

                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

                        # Save fused color map
                        cmap_filename = f"fused_colormap_{timestamp}.png"
                        cv2.imwrite(cmap_filename, cmap)
                        print(
                            f"[TransporterController] Saved fused color map: {cmap_filename}"
                        )

                        # Save fused height map (normalized to 0-255 for visualization)
                        hmap_vis = hmap.copy()
                        if np.max(hmap_vis) > np.min(hmap_vis):
                            hmap_vis = (
                                (hmap_vis - self.bounds[2, 0])
                                / (self.bounds[2, 1] - self.bounds[2, 0])
                                * 255
                            ).astype(np.uint8)
                        else:
                            hmap_vis = np.zeros_like(hmap_vis, dtype=np.uint8)

                        hmap_filename = f"fused_heightmap_{timestamp}.png"
                        cv2.imwrite(hmap_filename, hmap_vis)
                        print(
                            f"[TransporterController] Saved fused height map: {hmap_filename}"
                        )

                        # Also save raw height map data as numpy array for later use
                        hmap_raw_filename = f"fused_heightmap_raw_{timestamp}.npy"
                        np.save(hmap_raw_filename, hmap)
                        print(
                            f"[TransporterController] Saved raw height map data: {hmap_raw_filename}"
                        )
                    else:
                        print(
                            "[TransporterController] Failed to save maps - cmap or hmap is None"
                        )

                    # z_min, z_max = self.bounds[2, 0], self.bounds[2, 1]

                    # # 限制heightmap中的值在物理范围内
                    # hmap_clipped = np.clip(hmap, 0, z_max - z_min)

                    # if len(hmap_clipped.shape) == 2:
                    #     hmap_clipped = hmap_clipped[..., np.newaxis]

                    action = self.get_model_action(cmap, hmap)
                    print("action", action)

                    # Handle pick action
                    print("Visualizing pick action")
                    self.visualize_action(action, cmap, hmap, "pick")

                    while True:
                        confirm = self.get_user_input(
                            "Execute pick action? (y/n/q to quit)"
                        )
                        if confirm == "y":
                            action_prepick = self.go_prepick(action)
                            self.execute_action(action_prepick, interpolation_num=50)
                            action_pick = self.go_pick(action)
                            self.execute_action(action_pick, interpolation_num=50)
                            break
                        elif confirm == "n":
                            # Convert to equivalent angle and re-visualize
                            action = self.convert_angle_variants(action, "pick")
                            print("Re-visualizing pick action with converted angle")
                            self.visualize_action(action, cmap, hmap, "pick")
                            continue  # Re-ask for confirmation
                        elif confirm == "q":
                            return True
                        else:
                            print("Please enter 'y', 'n', or 'q'")

                    # Handle place action
                    print("Visualizing place action")
                    self.visualize_action(action, cmap, hmap, "place")

                    while True:
                        confirm = self.get_user_input(
                            "Execute place action? (y/n/q to quit)"
                        )
                        if confirm == "y":
                            action_pickup = self.go_pickup()
                            self.execute_action(action_pickup, interpolation_num=50)
                            action_preplace = self.go_preplace(action)
                            self.execute_action(action_preplace, interpolation_num=50)
                            action_place = self.go_place(action)
                            self.execute_action(action_place, interpolation_num=50)
                            break
                        elif confirm == "n":
                            # Convert to equivalent angle and re-visualize
                            action = self.convert_angle_variants(action, "place")
                            print("Re-visualizing place action with converted angle")
                            self.visualize_action(action, cmap, hmap, "place")
                            continue  # Re-ask for confirmation
                        elif confirm == "q":
                            return True
                        else:
                            print("Please enter 'y', 'n', or 'q'")

                elif choice == "2":  # Reset robot
                    self.robot.reset()
                    time.sleep(2.0)
                    self.color_list.clear()
                    self.depth_list.clear()
                    self.configs_list.clear()
                    print("[TransporterController] Robot reset completed")

                elif choice == "3":
                    self.running = False
                    break

                else:
                    print("[TransporterController] Invalid choice. Please try again.")

        except KeyboardInterrupt:
            print("\n[TransporterController] Interrupted by user")
        except Exception as e:
            print(f"[TransporterController] Unexpected error: {e}")
        finally:
            self.cleanup()

        print("[TransporterController] Exiting...")
        return True


def main():
    """Main entry point"""
    controller = TransporterRobotController()
    controller.run()


if __name__ == "__main__":
    main()

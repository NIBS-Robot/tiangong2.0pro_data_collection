"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-02 11:02:53
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-05 20:01:31
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/pix_to_location_node.py
Description:
"""

import os
import numpy as np
import cv2
import pyarrow as pa
import scipy.stats as ss
from scipy.ndimage import median_filter
import pyrealsense2
from dora import Node
from robot_common.utils.pix_to_location_calibration import WorkspaceCalibration
import logging

logger = logging.getLogger(__name__)


class CalibrationNode:
    """
    Dora node for calibration.
    Receives images from the camera node and robot state from the control node.
    Provides pixel-to-world coordinate transformation and visualization.
    """

    def __init__(self):
        # Initialize calibration parameters
        self.workspace_size_cm = float(os.getenv("WORKSPACE_SIZE", "32.0"))
        self.image_size = int(os.getenv("IMAGE_SIZE", "320"))
        self.hand_eye_calibration_file = str(os.getenv("HAND_EYE_CALIBRATION_PATH"))
        print(
            f"[CalibrationNode] Hand-eye calibration file: {self.hand_eye_calibration_file}"
        )

        # Load hand-eye calibration if file exists
        self.camera_to_ee = None
        self.ee_to_base = None
        self.intrinsic_matrix = None
        self.distortion_coefficients = None
        if os.path.exists(self.hand_eye_calibration_file):
            self._load_hand_eye_calibration(self.hand_eye_calibration_file)

        # Initialize workspace calibration
        self.calibration = WorkspaceCalibration(
            workspace_size=self.workspace_size_cm,
            image_size=self.image_size,
            camera_to_ee=self.camera_to_ee,
            ee_to_base=self.ee_to_base,
        )

        # State variables
        self.is_calibrated = False
        self.robot_pose = None
        self.processing_calibration = False
        self.calibration_corners = None

        # Target pixel for movement
        self.target_pixel = None

    def _process_camera_image(self, image_array, depth_array=None):
        """
        Process incoming camera image and depth data

        Args:
            image_array: RGB image data
            depth_array: Optional depth image data
        """
        # Process the camera image
        self.vis_image = self.calibration.process_camera_image(image_array, depth_array)

        if self.vis_image is not None:
            # If we have a target pixel to approach, mark it on the visualization
            if self.target_pixel is not None:
                u, v = self.target_pixel
                cv2.circle(self.vis_image, (u, v), 10, (0, 0, 255), 2)
                cv2.putText(
                    self.vis_image,
                    f"Target: ({u}, {v})",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Visualization", self.vis_image)
            cv2.waitKey(1)

    def _perform_calibration(self, u, v, depth):
        """Perform the workspace calibration"""
        logger.info("[CalibrationNode] Starting calibration...")

        # Check if we have the robot pose (the robot pose is based on the base frame)
        if self.robot_pose is None:
            logger.error(
                "[CalibrationNode] Error: No robot pose available for calibration"
            )
            return False

        # Convert 6D robot pose to 4x4 transformation matrix
        # robot_pose contains [x, y, z, roll, pitch, yaw]
        ee_to_base_matrix = self._pose_to_matrix(self.robot_pose)
        self.ee_to_base = ee_to_base_matrix

        # Create workspace corners based on current robot position
        workspace_corners = self.create_workspace_from_camera(u, v, depth)
        logger.info(f"[CalibrationNode] Workspace corners: {workspace_corners}")
        # Perform calibration
        self.calibration.calibrate_workspace(workspace_corners, u, v)

        # Store the calibration corners
        self.calibration_corners = workspace_corners

        # Mark as calibrated
        self.is_calibrated = True

        logger.info("[CalibrationNode] Calibration completed successfully")

        return True

    def _get_depth_at_pixel(self, u, v, depth):
        """
        Get the depth value at a specific pixel location

        Args:
            u: X pixel coordinate (0-319)
            v: Y pixel coordinate (0-319)
            depth_image: Optional depth image. If None, will try to use stored depth frame.

        Returns:
            Depth value in mm
        """
        # get the 3d point of the center and 4 conner
        point = pyrealsense2.rs2_deproject_pixel_to_point(
            self.intrinsic_matrix, [u, v], depth
        )
        logger.info(f"Point: {point}")

        # Fallback to workspace height from calibration
        if self.calibration.workspace_corners_world is not None:
            workspace_height = self.calibration.workspace_corners_world[0][2]
            print(
                f"[CalibrationNode] Using calibration workspace height: {workspace_height}mm"
            )
            return workspace_height
        else:
            # Last resort default
            print(
                "[CalibrationNode] No depth information available, using default 500mm"
            )
            return 500.0  # Default 50cm if no calibration available

    def _approach_pixel_location(self, u, v):
        """Approach a pixel location"""
        if not self.is_calibrated:
            print(
                "[CalibrationNode] Error: Not calibrated, cannot approach pixel location"
            )
            return False

        # Store the target pixel
        self.target_pixel = (u, v)

        # Convert pixel to world coordinates
        try:
            x, y, z = self.calibration.to_world_location(u, v)
            print(
                f"[CalibrationNode] Pixel ({u}, {v}) to world coordinates ({x}, {y}, {z})"
            )

            # Create the action to send to the robot
            # We need to maintain the current orientation of the robot
            if self.robot_pose is not None:
                # Extract current orientation
                roll, pitch, yaw = self.robot_pose[3:6]

                # Create action with the target position and current orientation
                action = np.array(
                    [x, y, z, roll, 0.0, 0.0, 0.0]
                )  # Last value is gripper position

                print(
                    f"[CalibrationNode] Sending action to approach pixel ({u}, {v}) at world coordinates ({x}, {y}, {z})"
                )

                return action

        except Exception as e:
            print(f"[CalibrationNode] Error converting pixel to world coordinates: {e}")
            return False

    def _load_hand_eye_calibration(self, file_path):
        """Load hand-eye calibration from a file"""
        try:
            # Check if file exists
            if not os.path.exists(file_path):
                print(
                    f"[CalibrationNode] Hand-eye calibration file not found: {file_path}"
                )
                return False

            # Load calibration data
            import json

            with open(file_path, "r") as f:
                hand_eye_data = json.load(f)

            # Set calibration parameters for JSON format
            try:
                # here the unit is meter
                self.camera_to_ee = np.array(hand_eye_data["transformation_matrix"])
                self.camera_to_ee[:3, 3] = (
                    self.camera_to_ee[:3, 3] * 1000
                )  # convert to mm
                self.intrinsic_matrix = np.array(hand_eye_data["camera_matrix"])
                self.distortion_coefficients = np.array(
                    hand_eye_data["distortion_coefficients"]
                )
                print(f"[CalibrationNode] Camera to end-effector: {self.camera_to_ee}")
                print(f"[CalibrationNode] Intrinsic matrix: {self.intrinsic_matrix}")
                print(
                    f"[CalibrationNode] Distortion coefficients: {self.distortion_coefficients}"
                )
            except Exception as e:
                print(f"[CalibrationNode] Error loading hand-eye calibration: {e}")
                return False

            return True

        except Exception as e:
            print(f"[CalibrationNode] Error loading hand-eye calibration: {e}")
            return False

    def create_workspace_from_camera(self, U, V, depth):
        """
        Create workspace corners based on the camera frame

        Args:
            camera_to_ee: Camera to end-effector transformation matrix (4x4)
            ee_to_base: End-effector to base transformation matrix (4x4)
            workspace_size_mm: Size of the workspace in mm (default: 320.0)
            height_above_surface: Height above the surface for picking in mm (default: 10.0)

        Returns:
            Array of workspace corners in world coordinates
        """
        if self.camera_to_ee is None or self.ee_to_base is None:
            raise RuntimeError(
                "Camera to end-effector and end-effector to base transformations are required"
            )

        # Camera to base transformation
        camera_to_base = self.ee_to_base @ self.camera_to_ee

        # Check if we have intrinsic matrix
        if self.intrinsic_matrix is None:
            raise RuntimeError(
                "Camera intrinsic matrix is required for creating workspace"
            )

        # Convert intrinsic matrix to pyrealsense2 intrinsics object
        intrinsics = pyrealsense2.intrinsics()
        intrinsics.width = 640  # Original image width
        intrinsics.height = 480  # Original image height
        intrinsics.ppx = self.intrinsic_matrix[0, 2]  # Principal point X
        intrinsics.ppy = self.intrinsic_matrix[1, 2]  # Principal point Y
        intrinsics.fx = self.intrinsic_matrix[0, 0]  # Focal length X
        intrinsics.fy = self.intrinsic_matrix[1, 1]  # Focal length Y

        # Use distortion coefficients if available
        if self.distortion_coefficients is not None:
            # Use Brown-Conrady model (aka Plumb Bob) which is common for most cameras
            intrinsics.model = pyrealsense2.distortion.brown_conrady
            # Set coefficients (use first 5 coefficients if available, otherwise pad with zeros)
            dist_coeffs = np.zeros(5)
            for i in range(min(5, len(self.distortion_coefficients))):
                dist_coeffs[i] = self.distortion_coefficients[i]
            intrinsics.coeffs = dist_coeffs.tolist()
        else:
            # Fallback to no distortion if not available
            intrinsics.model = pyrealsense2.distortion.none
            intrinsics.coeffs = [0, 0, 0, 0, 0]

        points = []
        for u, v in zip(U, V):
            # get the distace of the objhect from the cemra
            pixel_distance_in_meters = depth[u, v]
            print(f"u: {u}, v: {v}")
            print(f"Pixel distance in meters: {pixel_distance_in_meters}")
            # Get the 3D point using proper parameters
            # The result is in the camera frame and in meters
            point_camera = pyrealsense2.rs2_deproject_pixel_to_point(
                intrinsics, [float(u), float(v)], float(pixel_distance_in_meters)
            )
            point_camera = np.array(point_camera) * 1000  # convert to mm
            print(f"Point camera: {point_camera}")

            # Convert point to homogeneous coordinates for transformation
            point_camera_homogeneous = np.array(
                [point_camera[0], point_camera[1], point_camera[2], 1.0]
            )

            # Transform to base frame
            point_base_homogeneous = camera_to_base @ point_camera_homogeneous
            print(f"camera_to_base: {camera_to_base}")
            # Extract the 3D coordinates
            point_base = point_base_homogeneous[:3]
            print(f"Point: {point_base}")
            points.append(point_base)

        # assume the workspace is on the ground, so the z coordinate is 0
        z = 0.0
        # Corners in base frame coordinates
        workspace_corners_world = np.array(
            [
                [points[0][0], points[0][1], z],  # top-left
                [points[1][0], points[1][1], z],  # top-right
                [points[2][0], points[2][1], z],  # bottom-right
                [points[3][0], points[3][1], z],  # bottom-left
            ]
        )

        print(f"Workspace corners in base frame: {workspace_corners_world}")

        return np.array(workspace_corners_world)

    def _pose_to_matrix(self, pose):
        """Convert a 6D pose [x, y, z, roll, pitch, yaw] to a 4x4 transformation matrix"""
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


# Main entrypoint
if __name__ == "__main__":
    # Create and run the calibration node
    calibration_node = CalibrationNode()
    node = Node()

    for event in node:
        if event["id"] == "stop":
            # 停止点云可视化器
            calibration_node.point_cloud_vis.stop()
            break

        elif event["id"] == "initial_pose":
            action = [300, 0, 500, 3.1415926, -0.4, 0, 0]
            # Always add a gripper position to match action shape
            initial_pose = np.append(calibration_node.robot_pose, 0.0)

            # Create action sequence with both poses - exactly 2 action steps
            actions = np.array([initial_pose, action])
            logger.info(f"Actions: {actions}")

            # Send in the format expected by action_buffer_node.py's action_pred handler
            event["metadata"]["is_valid"] = True
            event["metadata"]["action_step"] = 2  # Exactly 2 steps

            # Send as a proper 2D array that can be reshaped as (action_step, -1)
            node.send_output(
                "action",
                pa.array(actions.ravel().tolist(), type=pa.float64()),
                metadata=event["metadata"],
            )

        # Process camera image
        elif event["id"] == "image":
            image_array = event["value"].to_numpy(zero_copy_only=False)
            image_frame = image_array.reshape(480, 640, 3)
            calibration_node._process_camera_image(image_frame)

        # Process depth image if available
        elif event["id"] == "depth":
            depth_array = event["value"].to_numpy(zero_copy_only=False)
            depth_frame = depth_array.reshape(480, 640)
            depth = depth_frame
            # use all non-zero values as the depth, zero values are invalid
            depth_mask_filtered = depth_frame[depth_frame != 0]
            depth_mask_filtered = median_filter(depth_mask_filtered, 1)
            depth = ss.tmean(depth_mask_filtered)

        elif event["id"] == "pcd":
            pcd_array = event["value"].to_numpy(zero_copy_only=False)
            # 从metadata中获取shape
            pcd_shape = event["metadata"]["shape"]

            # 直接将一维数组重塑为(N,3)格式的点云
            num_points = len(pcd_array) // 3
            verts = pcd_array.reshape(num_points, 3)

            # 过滤有效点
            valid = np.isfinite(verts).all(axis=1) & (verts[:, 2] > 0)
            verts = verts[valid]

        # Process robot state
        elif event["id"] == "ee_pose":
            calibration_node.robot_pose = event["value"].to_numpy(zero_copy_only=False)
            # Convert the robot pose to a 4x4 transformation matrix
            ee_to_base_matrix = calibration_node._pose_to_matrix(
                calibration_node.robot_pose
            )
            calibration_node.ee_to_base = ee_to_base_matrix

        # Receive calibration request
        elif event["id"] == "calibrate":
            # Use the matrix version of ee_to_base
            calibration_node.calibration.update_ee_to_base(calibration_node.ee_to_base)
            u = [160, 200, 426, 460]
            v = [35, 290, 15, 275]
            # calibration_node.calibration.set_crop_region(188, 75, 220, 290)
            # calibration_node._process_camera_image(image_frame)

            if not calibration_node.processing_calibration:
                calibration_node.processing_calibration = True
                calibration_node._perform_calibration(u, v, depth)

        # Receive pixel to approach
        elif event["id"] == "to_pixel_location":
            pixel_location = event["value"].to_numpy(zero_copy_only=False)[0]
            if isinstance(pixel_location, str) and " " in pixel_location:
                try:
                    u, v = map(int, pixel_location.strip().split())
                    print(f"Parsed pixel location: u={u}, v={v}")
                    action = calibration_node._approach_pixel_location(u, v)
                    if action is not False:
                        # Print shapes to debug
                        print(
                            f"Robot pose shape: {calibration_node.robot_pose.shape}, Action shape: {action.shape}"
                        )

                        # Always add a gripper position to match action shape
                        initial_pose = np.append(calibration_node.robot_pose, 0.0)
                        print(
                            f"Initial pose before move to pixel location: {initial_pose}"
                        )

                        # Create action sequence with both poses - exactly 2 action steps
                        actions = np.array([initial_pose, action])
                        print(f"Actions: {actions}")

                        # Send in the format expected by action_buffer_node.py's action_pred handler
                        event["metadata"]["is_valid"] = True
                        event["metadata"]["action_step"] = 2  # Exactly 2 steps

                        # Send as a proper 2D array that can be reshaped as (action_step, -1)
                        node.send_output(
                            "action",
                            pa.array(actions.ravel().tolist(), type=pa.float64()),
                            metadata=event["metadata"],
                        )
                    else:
                        print("Could not generate valid action for pixel location")
                except Exception as e:
                    print(f"Error parsing pixel location: {e}")
            else:
                print(
                    f"Received pixel location: {pixel_location}, but expected format is 'u v'"
                )

else:
    # If imported, expose the calibration node
    calibration_node = CalibrationNode()

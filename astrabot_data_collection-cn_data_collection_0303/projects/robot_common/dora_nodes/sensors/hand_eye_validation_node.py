"""
Real-time hand-eye calibration validation node.

This Dora node validates hand-eye calibration in real-time by:
1. Receiving camera images from both top and bottom wrist cameras
2. Receiving robot end-effector pose
3. Projecting the fingertip position onto both camera views
4. Visualizing the projected fingertip with a marker overlay

This allows you to visually verify calibration quality by moving the robot
and checking if the projected fingertip matches the actual fingertip location.
"""

from dora import Node
import numpy as np
import cv2
import json
import os
from scipy.spatial.transform import Rotation
import pyarrow as pa
from robot_common.utils.transform_util import Transform


# Environment variables
VISUALIZE = int(os.getenv("VISUALIZE", "1"))
FINGERTIP_OFFSET = float(os.getenv("FINGERTIP_OFFSET", "0.245"))  # meters
GRIPPER_DEPTH = float(os.getenv("GRIPPER_DEPTH", "0.245"))  # meters - Z distance from EE to gripper tips
GRIPPER_WIDTH = float(os.getenv("GRIPPER_WIDTH", "0.085"))  # meters - total width between gripper tips
TOP_CALIB_PATH = os.getenv("TOP_CALIB_PATH", "")
BOT_CALIB_PATH = os.getenv("BOT_CALIB_PATH", "")


class HandEyeValidator:
    def __init__(self, calibration_file: str, camera_name: str,
                 fingertip_offset: float = 0.245,
                 gripper_depth: float = 0.245,
                 gripper_width: float = 0.085):
        """
        Initialize validator for a single camera.

        Args:
            calibration_file: Path to eye_in_hand_calibration.json
            camera_name: Name of the camera (for display)
            fingertip_offset: Distance from end-effector to fingertip along Z axis (meters)
            gripper_depth: Distance from end-effector to gripper tips along Z axis (meters)
            gripper_width: Total width between gripper tips along Y axis (meters)
        """
        self.camera_name = camera_name
        self.gripper_depth = gripper_depth
        self.gripper_width = gripper_width

        # Load calibration data
        if not os.path.exists(calibration_file):
            raise FileNotFoundError(f"Calibration file not found: {calibration_file}")

        with open(calibration_file, 'r') as f:
            calib_data = json.load(f)

        # Extract transformation matrix (end-effector -> camera)
        self.T_ee_to_camera = np.array(calib_data['transformation_matrix'])

        # Extract camera intrinsics
        self.camera_matrix = np.array(calib_data['camera_matrix'])
        self.dist_coeffs = np.array(calib_data['distortion_coefficients'])

        # Define validation point transformations (end-effector -> point)
        # 1. Fingertip center
        self.T_ee_to_fingertip = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, fingertip_offset],
            [0, 0, 0, 1]
        ])

        # 2. Left gripper tip (negative Y direction)
        self.T_ee_to_gripper_left = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, -gripper_width/2],
            [0, 0, 1, gripper_depth],
            [0, 0, 0, 1]
        ])

        # 3. Right gripper tip (positive Y direction)
        self.T_ee_to_gripper_right = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, gripper_width/2],
            [0, 0, 1, gripper_depth],
            [0, 0, 0, 1]
        ])

        print(f"[{camera_name}] Loaded calibration from: {calibration_file}")
        print(f"[{camera_name}] Fingertip offset: {fingertip_offset*1000:.1f}mm")
        print(f"[{camera_name}] Gripper depth: {gripper_depth*1000:.1f}mm")
        print(f"[{camera_name}] Gripper width: {gripper_width*1000:.1f}mm")

        # Store latest data
        self.current_image = None
        self.current_ee_pose = None

    def project_point(self, T_ee_to_point: np.ndarray, ee_pose_6d: np.ndarray) -> tuple:
        """
        Project a point to image coordinates with distortion correction.

        Args:
            T_ee_to_point: 4x4 transformation matrix from end-effector to the point
            ee_pose_6d: Current end-effector pose [x, y, z, rx, ry, rz] (xyz in meters, rpy in radians)

        Returns:
            (u, v, depth, is_behind): Pixel coordinates, depth in meters, and behind-camera flag
        """
        # Convert ee_pose to transformation matrix (base/world -> end-effector)
        # Note: For eye-in-hand calibration, we work in end-effector frame directly
        # The calibration gives us T_ee_to_camera, so we just need the point in EE frame
        
        # Point at origin in its own frame
        point_local = np.array([0, 0, 0, 1])
        
        # Transform to end-effector frame
        point_ee = T_ee_to_point @ point_local

        # Transform to camera frame using eye-in-hand calibration
        # T_ee_to_camera transforms from EE frame to camera frame
        # We need camera_to_ee, which is the inverse
        T_camera_to_ee = Transform.from_matrix(self.T_ee_to_camera).inverse().as_matrix()
        point_cam = T_camera_to_ee @ point_ee

        # Extract 3D coordinates
        x_cam, y_cam, z_cam = point_cam[:3]
        
        print(f"[{self.camera_name}] Camera coords: x={x_cam:.4f}m, y={y_cam:.4f}m, z={z_cam:.4f}m")

        # Check if point has non-standard depth (negative Z)
        is_behind = z_cam <= 0

        # Project to image using cv2.projectPoints which handles distortion
        # Point is already in camera frame, so use identity rotation and zero translation
        points_3d = np.array([[x_cam, y_cam, z_cam]], dtype=np.float64)
        rvec = np.zeros(3, dtype=np.float64)
        tvec = np.zeros(3, dtype=np.float64)

        projected_points, _ = cv2.projectPoints(
            points_3d,
            rvec,
            tvec,
            self.camera_matrix,
            self.dist_coeffs
        )

        u, v = projected_points[0, 0]

        return u, v, z_cam, is_behind

    def project_fingertip(self, ee_pose_6d: np.ndarray) -> tuple:
        """
        Project fingertip to image coordinates given end-effector pose.

        Args:
            ee_pose_6d: End-effector pose [x, y, z, rx, ry, rz] (xyz in mm, rpy in radians)

        Returns:
            (u, v, depth, is_behind): Pixel coordinates, depth in meters, and behind-camera flag
        """
        # Convert from mm to meters
        ee_pose_m = ee_pose_6d.copy()
        ee_pose_m[:3] /= 1000.0
        print("projecting fingertip")
        return self.project_point(self.T_ee_to_fingertip, ee_pose_m)

    def project_gripper_tips(self, ee_pose_6d: np.ndarray) -> tuple:
        """
        Project both gripper tips to image coordinates.

        Args:
            ee_pose_6d: End-effector pose [x, y, z, rx, ry, rz] (xyz in mm, rpy in radians)

        Returns:
            ((u_left, v_left, depth_left, is_behind_left), (u_right, v_right, depth_right, is_behind_right))
        """
        # Convert from mm to meters
        ee_pose_m = ee_pose_6d.copy()
        ee_pose_m[:3] /= 1000.0

        print("projecting left gripper tips")
        left_proj = self.project_point(self.T_ee_to_gripper_left, ee_pose_m)
        print("projecting right gripper tips")
        right_proj = self.project_point(self.T_ee_to_gripper_right, ee_pose_m)

        return left_proj, right_proj
    
    def print_debug_info(self):
        """Print calibration details for debugging."""
        print(f"\n[{self.camera_name}] Calibration Debug Info:")
        print(f"  T_ee_to_camera:\n{self.T_ee_to_camera}")
        print(f"  Camera matrix:\n{self.camera_matrix}")
        print(f"  Distortion coeffs: {self.dist_coeffs}")
        print(f"  Fingertip offset (Z): {self.T_ee_to_fingertip[2,3]*1000:.1f}mm")
        print(f"  Gripper depth (Z): {self.gripper_depth*1000:.1f}mm")
        print(f"  Gripper width (Y): {self.gripper_width*1000:.1f}mm")
        print(f"  Left gripper Y offset: {self.T_ee_to_gripper_left[1,3]*1000:.1f}mm")
        print(f"  Right gripper Y offset: {self.T_ee_to_gripper_right[1,3]*1000:.1f}mm\n")

    def draw_point(self, img_vis: np.ndarray, u: float, v: float, depth: float,
                   label: str, color: tuple, marker_shape: str = 'circle') -> None:
        """
        Draw a single validation point on the image.

        Args:
            img_vis: Image to draw on
            u, v: Pixel coordinates
            depth: Depth in meters
            label: Text label for the point
            color: BGR color tuple
            marker_shape: 'circle', 'square', or 'diamond'
        """
        img_height, img_width = img_vis.shape[:2]
        u_int, v_int = int(u), int(v)

        # Check if projection is within image bounds (with margin)
        margin = 50
        in_bounds = (-margin < u < img_width + margin) and (-margin < v < img_height + margin)

        if in_bounds:
            thickness = 2
            size = 15

            # Draw marker based on shape
            if marker_shape == 'circle':
                cv2.circle(img_vis, (u_int, v_int), size, color, thickness)
                cv2.circle(img_vis, (u_int, v_int), 3, color, -1)  # Center dot
            elif marker_shape == 'square':
                cv2.rectangle(img_vis, (u_int - size, v_int - size),
                            (u_int + size, v_int + size), color, thickness)
                cv2.circle(img_vis, (u_int, v_int), 3, color, -1)  # Center dot
            elif marker_shape == 'diamond':
                pts = np.array([
                    [u_int, v_int - size],
                    [u_int + size, v_int],
                    [u_int, v_int + size],
                    [u_int - size, v_int]
                ], np.int32)
                cv2.polylines(img_vis, [pts], True, color, thickness)
                cv2.circle(img_vis, (u_int, v_int), 3, color, -1)  # Center dot

            # Draw crosshair
            cv2.line(img_vis, (u_int - size, v_int), (u_int + size, v_int), color, 1)
            cv2.line(img_vis, (u_int, v_int - size), (u_int, v_int + size), color, 1)

            # Add compact label with coordinates
            cv2.putText(
                img_vis,
                f"{label}",
                (u_int + size + 3, v_int - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )
            # Add pixel coordinates at bottom right of marker (larger and thicker)
            cv2.putText(
                img_vis,
                f"({u:.1f}, {v:.1f})",
                (u_int + size + 5, v_int + size + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    def visualize(self, image: np.ndarray, ee_pose_6d: np.ndarray) -> np.ndarray:
        """
        Draw all validation points on the image.

        Args:
            image: Camera image (BGR)
            ee_pose_6d: End-effector pose [x, y, z, rx, ry, rz]

        Returns:
            Annotated image
        """
        img_vis = image.copy()
        img_height, img_width = image.shape[:2]

        # Project all points
        u_finger, v_finger, depth_finger, is_behind_finger = self.project_fingertip(ee_pose_6d)
        (u_left, v_left, depth_left, is_behind_left), (u_right, v_right, depth_right, is_behind_right) = self.project_gripper_tips(ee_pose_6d)

        # Track status for summary
        points_status = []

        # Draw fingertip (green, circle)
        if u_finger is not None:
            self.draw_point(img_vis, u_finger, v_finger, depth_finger,
                          "Fingertip", (0, 255, 0), 'circle')
            points_status.append(("Fingertip", depth_finger, True, is_behind_finger))
        else:
            points_status.append(("Fingertip", depth_finger if depth_finger is not None else 0, False, is_behind_finger))

        # Draw left gripper tip (blue, square)
        if u_left is not None:
            self.draw_point(img_vis, u_left, v_left, depth_left,
                          "L-Grip", (255, 0, 0), 'square')
            points_status.append(("Left Gripper", depth_left, True, is_behind_left))
        else:
            points_status.append(("Left Gripper", depth_left if depth_left is not None else 0, False, is_behind_left))

        # Draw right gripper tip (red, diamond)
        if u_right is not None:
            self.draw_point(img_vis, u_right, v_right, depth_right,
                          "R-Grip", (0, 0, 255), 'diamond')
            points_status.append(("Right Gripper", depth_right, True, is_behind_right))
        else:
            points_status.append(("Right Gripper", depth_right if depth_right is not None else 0, False, is_behind_right))

        # Add summary info overlay
        y_offset = 30
        for point_name, depth, is_visible, is_behind in points_status:
            if not is_visible:
                status_text = f"{point_name}: OUT OF BOUNDS (depth={depth*1000:.1f}mm)"
                cv2.putText(
                    img_vis,
                    status_text,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1
                )
                y_offset += 25
            elif is_behind:
                # Point is visible but has negative depth - show warning
                status_text = f"{point_name}: NEG-Z (depth={depth*1000:.1f}mm)"
                cv2.putText(
                    img_vis,
                    status_text,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 165, 255),  # Orange color for warning
                    1
                )
                y_offset += 25

        # Add camera name and legend
        cv2.putText(
            img_vis,
            f"Camera: {self.camera_name}",
            (10, img_vis.shape[0] - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # Add legend
        legend_y = img_vis.shape[0] - 10
        cv2.putText(img_vis, "O:Fingertip", (10, legend_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.putText(img_vis, "[]L-Grip", (120, legend_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        cv2.putText(img_vis, "<>R-Grip", (220, legend_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        return img_vis


def main():
    # Check required environment variables
    if not TOP_CALIB_PATH or not BOT_CALIB_PATH:
        print("ERROR: Must set TOP_CALIB_PATH and BOT_CALIB_PATH environment variables")
        print("Example:")
        print("  TOP_CALIB_PATH=calibration_data_top_wrist/eye_in_hand_calibration.json")
        print("  BOT_CALIB_PATH=calibration_data_bot_wrist/eye_in_hand_calibration.json")
        return

    # Initialize validators for both cameras
    print("\n" + "="*60)
    print("Hand-Eye Calibration Validation Node")
    print("="*60)

    validator_top = HandEyeValidator(
        calibration_file=TOP_CALIB_PATH,
        camera_name="Top Wrist",
        fingertip_offset=FINGERTIP_OFFSET,
        gripper_depth=GRIPPER_DEPTH,
        gripper_width=GRIPPER_WIDTH
    )

    validator_bot = HandEyeValidator(
        calibration_file=BOT_CALIB_PATH,
        camera_name="Bottom Wrist",
        fingertip_offset=FINGERTIP_OFFSET,
        gripper_depth=GRIPPER_DEPTH,
        gripper_width=GRIPPER_WIDTH
    )

    # Print debug info for both cameras
    validator_top.print_debug_info()
    validator_bot.print_debug_info()

    print("\nValidation node ready!")
    print("Validation points:")
    print("  - Green circle: Fingertip center")
    print("  - Blue square: Left gripper tip")
    print("  - Red diamond: Right gripper tip")
    print("Move the robot and verify all projected points match actual positions.")
    print("="*60 + "\n")

    # Create windows if visualization enabled
    if VISUALIZE:
        cv2.namedWindow("Top Wrist - Validation", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Bottom Wrist - Validation", cv2.WINDOW_NORMAL)

    # Dora node
    node = Node()

    # State tracking
    latest_images = {'top': None, 'bot': None}
    latest_ee_pose = None
    frame_count = 0

    for event in node:
        if event["type"] == "INPUT":
            event_id = event["id"]

            if event_id == "top_image":
                try:
                    # Get image shape from metadata
                    shape = event["metadata"]["shape"]
                    # Convert PyArrow array to numpy array and reshape
                    image_data = event["value"].to_numpy()
                    image = image_data.reshape(shape)
                    latest_images['top'] = image
                except Exception as e:
                    print(f"Error processing top image: {str(e)}")
                    continue

            elif event_id == "bot_image":
                try:
                    # Get image shape from metadata
                    shape = event["metadata"]["shape"]
                    # Convert PyArrow array to numpy array and reshape
                    image_data = event["value"].to_numpy()
                    image = image_data.reshape(shape)
                    latest_images['bot'] = image
                except Exception as e:
                    print(f"Error processing bot image: {str(e)}")
                    continue

            elif event_id == "ee_pose":
                try:
                    # Convert PyArrow array to numpy array
                    ee_pose = event["value"].to_numpy()
                    latest_ee_pose = ee_pose
                except Exception as e:
                    print(f"Error processing ee pose: {str(e)}")
                    continue

            # Visualize when we have both images and pose
            if VISUALIZE and latest_ee_pose is not None:
                frame_count += 1
                
                # Print debug info every 30 frames
                #if frame_count % 30 == 1:
                    #print(f"\n[Frame {frame_count}] EE Pose: {latest_ee_pose}")
                    #print(f"  Top image: {latest_images['top'].shape if latest_images['top'] is not None else 'None'}")
                    #print(f"  Bot image: {latest_images['bot'].shape if latest_images['bot'] is not None else 'None'}")
                
                if latest_images['top'] is not None:
                    img_top_vis = validator_top.visualize(
                        latest_images['top'],
                        latest_ee_pose
                    )
                    cv2.imshow("Top Wrist - Validation", img_top_vis)

                if latest_images['bot'] is not None:
                    img_bot_vis = validator_bot.visualize(
                        latest_images['bot'],
                        latest_ee_pose
                    )
                    cv2.imshow("Bottom Wrist - Validation", img_bot_vis)

                cv2.waitKey(1)

        elif event["type"] == "STOP":
            break

    # Cleanup
    if VISUALIZE:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-09 13:44:15
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-09 13:59:24
FilePath: /code/projects/robot_learning/robot_learning/dora_node/perception/TSDF.py
Description:
"""

from dora import Node
from robot_common.utils.TSDF import create_tsdf
import numpy as np
import os
import open3d as o3d


def load_hand_eye_calibration(file_path):
    """Load hand-eye calibration from a file"""

    # Check if file exists
    if not os.path.exists(file_path):
        print(f"[CalibrationNode] Hand-eye calibration file not found: {file_path}")
        return False

    # Load calibration data
    import json

    with open(file_path, "r") as f:
        hand_eye_data = json.load(f)

    # Set calibration parameters for JSON format
    try:
        # here the unit is meter
        camera_to_ee = np.array(hand_eye_data["transformation_matrix"])
        camera_to_ee[:3, 3] = camera_to_ee[:3, 3] * 1000  # convert to mm
        intrinsic_matrix = np.array(hand_eye_data["camera_matrix"])
        distortion_coefficients = np.array(hand_eye_data["distortion_coefficients"])
        print(f"[CalibrationNode] Camera to end-effector: {camera_to_ee}")
        print(f"[CalibrationNode] Intrinsic matrix: {intrinsic_matrix}")
        print(f"[CalibrationNode] Distortion coefficients: {distortion_coefficients}")
    except Exception as e:
        print(f"[CalibrationNode] Error loading hand-eye calibration: {e}")
        return False

    return camera_to_ee, intrinsic_matrix, distortion_coefficients


def pose_to_matrix(pose):
    """Convert a 6D pose [x, y, z, roll, pitch, yaw] to a 4x4 transformation matrix"""
    x, y, z, roll, pitch, yaw = pose[:6]

    # Create rotation matrix from Euler angles
    Rx = np.array(
        [[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]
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


hand_eye_calibration_file = str(os.getenv("HAND_EYE_CALIBRATION_PATH"))
print(f"[FusedHeightmap] Hand-eye calibration file: {hand_eye_calibration_file}")

if os.path.exists(hand_eye_calibration_file):
    camera_to_ee, intrinsic_matrix, distortion_coefficients = load_hand_eye_calibration(
        hand_eye_calibration_file
    )


class CameraIntrinsic:
    def __init__(self, width, height, fx, fy, cx, cy):
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy


intrinsics = CameraIntrinsic(
    width=2 * int(intrinsic_matrix[0, 2]),
    height=2 * int(intrinsic_matrix[1, 2]),
    fx=float(intrinsic_matrix[0, 0]),
    fy=float(intrinsic_matrix[1, 1]),
    cx=float(intrinsic_matrix[0, 2]),
    cy=float(intrinsic_matrix[1, 2]),
)

node = Node()
color_list = []
depth_list = []
extrinsics_list = []

for event in node:
    if event["id"] == "stop":
        break

    elif event["id"] == "image":
        image = event["value"].to_numpy(zero_copy_only=False)
        image = image.reshape(event["metadata"]["shape"])
        # Crop the image to remove edge artifacts
        h, w = image.shape[:2]
        crop_h = 80
        crop_w = 80
        image = image[crop_h : h - crop_h, crop_w : w - crop_w]

    elif event["id"] == "depth":
        depth_image = event["value"].to_numpy(zero_copy_only=False)
        depth_image = depth_image.reshape(event["metadata"]["shape"])
        # Crop the image to remove edge artifacts
        h, w = depth_image.shape[:2]
        crop_h = 80
        crop_w = 80
        depth_image = depth_image[crop_h : h - crop_h, crop_w : w - crop_w]

        # 记录裁剪后的图像尺寸
        cropped_h, cropped_w = depth_image.shape[:2]

    elif event["id"] == "ee_pose":
        # Get the end effector pose
        ee_pose_array = event["value"].to_numpy(zero_copy_only=False)
        ee_pose_matrix = pose_to_matrix(ee_pose_array)
        camera_to_base = ee_pose_matrix @ camera_to_ee
        camera_to_base[:3, 3] = camera_to_base[:3, 3] / 1000.0  # convert to meter

    elif event["id"] == "capture":
        # append the image, depth image, and config to the lists
        color_list.append(image)
        depth_list.append(depth_image)
        extrinsics_list.append(camera_to_base)
        print(f"[FusedHeightmap] color_list: {len(color_list)}")
        print(f"[FusedHeightmap] depth_list: {len(depth_list)}")

    elif event["id"] == "TSDF":
        # Convert depth_list to numpy array
        depth_array = np.array(depth_list).astype(np.float32)
        print(f"[TSDF] Depth array shape: {depth_array.shape}")
        print(f"[TSDF] Depth range: {np.min(depth_array)} to {np.max(depth_array)}")

        # 获取裁剪后的图像尺寸
        sample_depth = depth_array[0]
        h, w = sample_depth.shape[:2]

        # 调整相机内参以匹配裁剪后的图像
        # 当裁剪图像时，主点(cx, cy)需要相应调整
        adjusted_intrinsics = CameraIntrinsic(
            width=w,
            height=h,
            fx=intrinsics.fx,
            fy=intrinsics.fy,
            # 由于裁剪了左边和上边的crop_w和crop_h像素，主点需要相应移动
            cx=intrinsics.cx - crop_w,
            cy=intrinsics.cy - crop_h,
        )

        # 使用更合适的size和resolution参数
        # size: 重建空间的物理尺寸（米）
        # resolution: 重建空间的分辨率（体素数量）
        size = 0.5  # 0.5米的立方体空间
        resolution = 180  # 256×256×256体素

        print(f"[TSDF] Using size={size}, resolution={resolution}")
        print(f"[TSDF] Voxel size: {size / resolution} meters")

        tsdf = create_tsdf(
            size, resolution, depth_array, adjusted_intrinsics, extrinsics_list
        )
        print(f"[TSDF] tsdf: {tsdf}")

        # Extract point cloud and visualize with Open3D
        pcd = tsdf.get_cloud()
        print(f"[TSDF] Point cloud contains {len(pcd.points)} points")

        # Optionally save the point cloud to a file
        o3d.io.write_point_cloud("tsdf_pointcloud.ply", pcd)

        # Visualize the point cloud
        o3d.visualization.draw_geometries([pcd])

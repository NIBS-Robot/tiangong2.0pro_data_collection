"""
Author: Byhang yinxing.bao@quantgroup.com
Date: 2025-05-12 16:14:14
LastEditors: Byhang yinxing.bao@quantgroup.com
LastEditTime: 2025-05-12 16:14:14
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/bj_pose_estimation_node.py
Description:
"""

# from estimater import (  # Explicitly import needed items
#     FoundationPose,
#     ScorePredictor,
#     PoseRefinePredictor,
#     draw_posed_3d_box,
#     draw_xyz_axis,
#     set_logging_format,
#     set_seed
# )
# from datareader import dr  # Import specific modules needed
# from Utils import trimesh
import rclpy
from rclpy.node import Node as ROS2Node
from std_msgs.msg import String
from sensor_msgs.msg import CameraInfo
import json
import sys
import threading

sys.path.append("/home/nvidia/workspace/FoundationPose-plus-plus/FoundationPose/")

import os
import cv2

# Create and show window
VISUALIZE = int(os.getenv("VISUALIZE", "0"))
if VISUALIZE:
    cv2.namedWindow("pose_estimation", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("pose_estimation", 1280, 960) 

from estimater import *
from datareader import *
import argparse
import numpy as np
from dora import Node
import pyarrow as pa
import json
import time
import logging
from scipy.spatial.transform import Rotation
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from geometry_msgs.msg import TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from robot_common.transform_util import Transform
from utils.bj_kam import KalmanFilter6D


def adjust_pose_to_image_point(
    ob_in_cam: np.ndarray,
    K: np.ndarray,
    x: float = -1.0,
    y: float = -1.0,
    z: float = -1.0,
) -> np.ndarray:
    """
    Adjusts the 6D pose so that its projection matches the given 2D coordinate (x, y).

    Parameters:
    - K: Camera intrinsic matrix (3x3).
    - ob_in_cam: Original 6D pose as a 4x4 transformation matrix.
    - x, y: Desired 2D coordinates on the image plane.

    Returns:
    - ob_in_cam_new: Adjusted 6D pose as a 4x4 transformation matrix.
    """
    # Extract rotation (R) and translation (t) from the original pose
    R = ob_in_cam[:3, :3]
    t = ob_in_cam[:3, 3]

    tx, ty, z = get_pose_xyz_from_image_point(ob_in_cam, K, x, y, z)

    # Update the translation vector
    t_new = np.array([tx, ty, z])

    # Construct the new transformation matrix with the updated translation
    ob_in_cam_new = np.eye(4)
    ob_in_cam_new[:3, :3] = R
    ob_in_cam_new[:3, 3] = t_new

    return ob_in_cam_new


def get_pose_xyz_from_image_point(
    ob_in_cam: np.ndarray,
    K: np.ndarray,
    x: float = -1.0,
    y: float = -1.0,
    z: float = -1.0,
) -> np.ndarray:
    """
    Adjusts the 6D pose so that its projection matches the given 2D coordinate (x, y).

    Parameters:
    - K: Camera intrinsic matrix (3x3).
    - ob_in_cam: Original 6D pose as a 4x4 transformation matrix.
    - x, y: Desired 2D coordinates on the image plane.

    Returns:
    - ob_in_cam_new: Adjusted 6D pose as a 4x4 transformation matrix.
    """
    # # Convert inputs to float if they're numpy arrays
    # x = float(x) if isinstance(x, np.ndarray) else x
    # y = float(y) if isinstance(y, np.ndarray) else y

    if x == -1.0 or y == -1.0 or z == -1.0:
        return x, y, z

    # Extract rotation (R) and translation (t) from the original pose
    t = ob_in_cam[:3, 3]

    # Camera intrinsic parameters
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    # Use depth to match the desired 2D point
    tx = (x - cx) * z / fx
    ty = (y - cy) * z / fy

    return tx, ty, z


def _parse_output(
    mask_np: np.ndarray,
) -> List[int]:
    # Perform erosion on the mask
    kernel = np.ones((5, 5), np.uint8)
    mask_np = cv2.erode(mask_np.astype(np.uint8), kernel, iterations=1)

    rows = np.any(mask_np, axis=1)
    cols = np.any(mask_np, axis=0)
    if np.any(rows) and np.any(cols):
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
    else:
        bbox = [-1, -1, 0, 0]

    return bbox


def get_mat_from_6d_pose_arr(pose_arr):
    # 提取位移 (xyz)
    xyz = pose_arr[:3]

    # 提取欧拉角
    euler_angles = pose_arr[3:]

    # 从欧拉角生成旋转矩阵
    rotation = Rotation.from_euler("xyz", euler_angles, degrees=False)
    rotation_matrix = rotation.as_matrix()

    # 创建 4x4 变换矩阵
    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = rotation_matrix
    transformation_matrix[:3, 3] = xyz

    return transformation_matrix


def get_6d_pose_arr_from_mat(pose):
    xyz = pose[:3, 3]
    rotation_matrix = pose[:3, :3]
    euler_angles = Rotation.from_matrix(rotation_matrix).as_euler("xyz", degrees=False)
    return np.r_[xyz, euler_angles]

class CameraInfoSubscriber(ROS2Node):
    def __init__(self):
        super().__init__('camera_info_subscriber')
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            os.getenv("SUBSCRIBER_RS_INTRINSICS", "/head_camera/color/camera_info"),
            self.camera_info_callback,
            10
        )
        self.K = None  # Store camera matrix
        self._lock = threading.Lock()  # Add lock for thread safety

    def camera_info_callback(self, msg):
        """Callback for camera info topic"""
        # Extract camera matrix from CameraInfo message
        with self._lock:
            self.K = np.array(msg.k).reshape(3, 3)

    def get_K(self):
        with self._lock:
            return self.K

class PosePublisher(ROS2Node):
    def __init__(self, topic_name="/reference/pose", qos=10):
        super().__init__('pose_publisher')
        self.msg = String()
        self.publisher_ = self.create_publisher(String, topic_name, qos)
        # Add axes marker publisher
        self.axes_pub = self.create_publisher(MarkerArray, '/object_axes', qos)
        self.arm_work_area_dividing_line_y = 0.1 # meter
        self.left_arm_zero_pose = [0.35, 0.3, 0.9]
        self.left_arm_zero_orientation = [-0.5, 0.5, -0.5, 0.5]
        self.right_arm_zero_pose = [0.35, -0.3, 0.9]
        self.right_arm_zero_orientation = [-0.5, 0.5, -0.5, 0.5]
        self.const_left_arm_orientation = [-0.34, 0.61, -0.61, 0.34] # for demo
        self.const_right_arm_orientation = [-0.61, 0.34, -0.34, 0.61] # for demo

    def pubPose(self, pose):
        xyz, xyzw = rt_to_xyz_xyzw(pose)
        msg_data = {}
        if self.arm_work_area_dividing_line_y >= 0:
            if xyz[1] > self.arm_work_area_dividing_line_y:
                self.arm_work_area_dividing_line_y *= -1
                msg_data["left_arm"] = {
                    "position": xyz.tolist(),
                    # "orientation": xyzw.tolist()
                    "orientation": self.const_left_arm_orientation
                }
                msg_data["right_arm"] = {
                    "position": self.right_arm_zero_pose,
                    "orientation": self.right_arm_zero_orientation
                }
            else:
                msg_data["right_arm"] = {
                    "position": xyz.tolist(),
                    # "orientation": xyzw.tolist()
                    "orientation": self.const_right_arm_orientation
                }
        elif self.arm_work_area_dividing_line_y < 0:
            if xyz[1] < self.arm_work_area_dividing_line_y:
                self.arm_work_area_dividing_line_y *= -1
                msg_data["left_arm"] = {
                    "position": self.left_arm_zero_pose,
                    "orientation": self.left_arm_zero_orientation
                }
                msg_data["right_arm"] = {
                    "position": xyz.tolist(),
                    # "orientation": xyzw.tolist()
                    "orientation": self.const_right_arm_orientation
                }
            else:
                msg_data["left_arm"] = {
                    "position": xyz.tolist(),
                    # "orientation": xyzw.tolist()
                    "orientation": self.const_left_arm_orientation
                }
        self.pubMsg(msg_data)
        # Add axes marker publishing
        self.publish_axes(xyz, xyzw)

    def pubMsg(self, msg_data):
        self.msg.data = json.dumps(msg_data)
        self.publisher_.publish(self.msg)

    def publish_axes(self, position, orientation, scale=0.1):
        """
        Publish coordinate axes as markers
        Args:
            position: [x, y, z]
            orientation: [x, y, z, w] quaternion
            scale: size of the axes
        """
        marker_array = MarkerArray()
        colors = [(1,0,0), (0,1,0), (0,0,1)]  # RGB for XYZ axes
        for i, color in enumerate(colors):
            marker = Marker()
            marker.header.frame_id = "base_link"
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "object_axes"
            marker.id = i
            marker.type = Marker.ARROW
            marker.action = Marker.ADD
            # Start point of arrow
            start = Point()
            start.x = float(position[0])
            start.y = float(position[1])
            start.z = float(position[2])
            # End point of arrow (in axis direction)
            end = Point()
            end.x = float(position[0])
            end.y = float(position[1])
            end.z = float(position[2])
            # Apply rotation to end point based on axis
            rot = Rotation.from_quat(orientation)
            axis_dir = rot.apply([scale if j == i else 0 for j in range(3)])
            end.x += float(axis_dir[0])
            end.y += float(axis_dir[1])
            end.z += float(axis_dir[2])
            marker.points = [start, end]
            # Set color
            marker.color.r = float(color[0])
            marker.color.g = float(color[1])
            marker.color.b = float(color[2])
            marker.color.a = 1.0
            # Set scale
            marker.scale.x = 0.01  # shaft diameter
            marker.scale.y = 0.02  # head diameter
            marker.scale.z = 0.0   # not used
            marker_array.markers.append(marker)
        self.axes_pub.publish(marker_array)

def rt_to_xyz_xyzw(rt_matrix):
    """
    Convert a 4x4 rotation-translation matrix to xyz and xyzw.
    
    Parameters:
    - rt_matrix (numpy.ndarray): A 4x4 matrix [R|t] with rotation and translation.
    
    Returns:
    - tuple: (xyz (translation), xyzw (quaternion))
    """
    # Extract rotation matrix (3x3) and translation vector (3x1)
    rotation_matrix = rt_matrix[:3, :3]
    translation_vector = rt_matrix[:3, 3]
    
    # Convert rotation matrix to quaternion
    rotation = Rotation.from_matrix(rotation_matrix)
    quaternion = rotation.as_quat()  # [x, y, z, w] order
    
    # Return translation (xyz) and quaternion (xyzw)
    return translation_vector, quaternion

def depth_to_colormap(depth, min_depth=0.4, max_depth=2.0):
    # Create mask for valid depth values
    valid_mask = (depth >= min_depth) & (depth <= max_depth)
    # Normalize depth values to 0-1 range
    depth_normalized = np.zeros_like(depth)
    depth_normalized[valid_mask] = (depth[valid_mask] - min_depth) / (max_depth - min_depth)
    # Create HSV color space image (hue from 0 to 240, red to blue)
    hsv = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = 240 * depth_normalized  # H: Hue (0=red, 120=green, 240=blue)
    hsv[..., 1] = 255  # S: Saturation
    hsv[..., 2] = 255 * valid_mask  # V: Value (invalid regions set to black)
    # Convert to RGB color space
    colormap = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return colormap

class TransformPoseNode(ROS2Node):
    def __init__(self):
        super().__init__('transform_pose_node')
        self.tf_buffer = Buffer(cache_time=rclpy.duration.Duration(seconds=30.0))
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        # Define frame names
        self.base_frame = "base_link"
        self.camera_frame = "head_camera_link"
        self.max_retries = 3
        self.retry_delay = 0.1  # seconds
    def get_base_to_camera_transform(self):
        for retry in range(self.max_retries):
            try:
                # timeout = rclpy.duration.Duration(seconds=0.5)
                transform = self.tf_buffer.lookup_transform_full(
                    target_frame=self.base_frame,
                    target_time=rclpy.time.Time(),
                    source_frame=self.camera_frame,
                    source_time=rclpy.time.Time(),
                    fixed_frame="base_link"
                    # timeout=timeout
                )
                translation = np.array([
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z
                ])
                rotation = Rotation.from_quat([
                    transform.transform.rotation.x,
                    transform.transform.rotation.y,
                    transform.transform.rotation.z,
                    transform.transform.rotation.w
                ])
                transform_matrix = np.eye(4)
                transform_matrix[:3, :3] = rotation.as_matrix()
                transform_matrix[:3, 3] = translation
                return transform_matrix
            except TransformException as ex:
                if retry < self.max_retries - 1:
                    self.get_logger().warn(f'Transform attempt {retry + 1} failed: {ex}. Retrying...')
                    time.sleep(self.retry_delay)
                    continue
                else:
                    self.get_logger().error(f'Could not transform {self.base_frame} to {self.camera_frame} after {self.max_retries} attempts: {ex}')
                    return None

    def transform_pose_to_base(self, camera_pose):
        """
        Transform pose from camera frame to base frame
        Args:
            camera_pose: 4x4 pose matrix in camera frame
        Returns:
            base_pose: 4x4 pose matrix in base frame
        """
        # Get transform from base to camera
        base_to_camera = self.get_base_to_camera_transform()
        if base_to_camera is None:
            return None
        # Calculate pose in base frame
        base_pose = base_to_camera @ camera_pose
        base_pose[:3, 3] += np.array([-0.15, 0.06, 0.0])  # camera offset for test
        return base_pose

def weighted_average_RT(RT1, RT2, w1=0.5):
    """
    Calculate weighted average of two RT matrices
    Args:
        RT1: First 4x4 transformation matrix
        RT2: Second 4x4 transformation matrix
        w1: Weight for the first matrix (0-1), default 0.5
    Returns:
        RT_avg: Weighted average 4x4 transformation matrix
    """
    w2 = 1.0 - w1
    # Extract rotation matrices and translation vectors
    R1, t1 = RT1[:3, :3], RT1[:3, 3]
    R2, t2 = RT2[:3, :3], RT2[:3, 3]
    # Convert rotation matrices to quaternions
    rot1 = Rotation.from_matrix(R1)
    rot2 = Rotation.from_matrix(R2)
    q1 = rot1.as_quat()
    q2 = rot2.as_quat()
    # Weighted average of quaternions
    q_avg = w1 * q1 + w2 * q2
    q_avg = q_avg / np.linalg.norm(q_avg)  # Normalize
    # Convert back to rotation matrix
    R_avg = Rotation.from_quat(q_avg).as_matrix()
    # Weighted average of translations
    t_avg = w1 * t1 + w2 * t2
    # Construct final RT matrix
    RT_avg = np.eye(4)
    RT_avg[:3, 3] = t_avg
    RT_avg[:3, :3] = R_avg
    return RT_avg

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    code_dir = "/home/nvidia/workspace/FoundationPose-plus-plus/FoundationPose"
    est_refine_iter = 10
    track_refine_iter = 5
    kf_init_weight = 0.5
    average_RT_kf_weight = 0.01
    last_pose = None
    threshold_pose_err = 2.0 / 17  # meter  eg.(1.0m/s / 30hz)
    parser.add_argument(
        "--mesh_file", type=str, default=f"{code_dir}/demo_data/cup/cup.obj"
    )
    parser.add_argument("--est_refine_iter", type=int, default=est_refine_iter)
    parser.add_argument("--track_refine_iter", type=int, default=track_refine_iter)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--debug_dir", type=str, default=f"{code_dir}/debug")
    args = parser.parse_args()
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.WARNING)

    set_logging_format(logging.WARNING)
    set_seed(0)

    rclpy.init(args=None)
    # Transform pose to base frame
    transform_pose_node = TransformPoseNode()
    pose_pub = PosePublisher()
    mesh = trimesh.load(args.mesh_file)

    # Create executor for ROS2 nodes
    camera_info_sub = CameraInfoSubscriber()  # Create camera info subscriber
    executor_camera_info = rclpy.executors.SingleThreadedExecutor()
    executor_camera_info.add_node(camera_info_sub)
    executor_camera_info_thread = threading.Thread(target=executor_camera_info.spin, daemon=True)
    executor_camera_info_thread.start()

    debug = args.debug
    debug_dir = args.debug_dir
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

    # bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
    bbox = mesh.bounding_box.bounds

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    est = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=debug_dir,
        debug=debug,
        glctx=glctx,
    )
    HEIGHT = 480  # Set your image height
    WIDTH = 640  # Set your image width
    CHANNELS = 3  # Usually 3 for RGB

    node = Node()
    frame_count = 0
    mask = None  # Initialize mask variable
    K = None  # Initialize K variable
    obj_avg_depth = None
    is_kf_inited = False
    kf = KalmanFilter6D(kf_init_weight) # 0.05
    kf_mean, kf_covariance = None, None
    pose = None
    depth = None  # Initialize depth variable
    focus_distance_min = 0.4
    focus_distance_max = 2.0
    update = False
    USE_HEAD_CAMERA = True
    cam_transform_left = np.array([
        [-0.06737324,  0.91679925, -0.39362416,  0.73530886],
        [ 0.99772708,  0.06141963, -0.0277184,  -0.35636267],
        [-0.00123596, -0.39459696, -0.91885348,  0.74413938],
        [ 0,          0,          0,          1.        ]]
    )

    cam_transform_right = np.array([
        [-0.06737324,  0.91679925, -0.39362416,  0.73530886],
        [ 0.99772708,  0.06141963, -0.0277184,   0.21636267],
        [-0.00123596, -0.39459696, -0.91885348,  0.74413938],
        [ 0,          0,          0,          1.        ]]
    )

    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "reset":
                frame_count = 0
                mask = None
                K = None
                depth = None

            if event["id"] == "depth":
                depth_array = event["value"].to_numpy()
                depth = depth_array.reshape(HEIGHT, WIDTH)

            if event["id"] == "mask":
                mask_array = event["value"].to_numpy()
                mask = mask_array.reshape(HEIGHT, WIDTH, CHANNELS)
                mask = mask[..., 0] == 255  # True for white pixels (255)
                # Check if we have any valid mask points
                if not np.any(mask):
                    mask = None  # Reset mask to trigger the warning in image processing
                    obj_avg_depth = None
            if event["id"] == "update":
                update = event["value"][0].as_py()
                print(f"update: {update}")

            if event["id"] == "tags":
                try:
                    print("Processing tags event")  # Debug print
                    tags_str = event["value"][0].as_py()
                    print(f"Raw tags_str: {tags_str}")  # Debug print
                    parsed_tags = json.loads(tags_str)

                    if not parsed_tags:  # Check if the list is empty
                        print("No tags detected in the parsed data")
                        continue

                    cam_tag_pose = parsed_tags[0]["pose"]
                    cam_tag_pose = Transform.convert(
                        np.array(cam_tag_pose),  # Convert list to numpy array
                        from_rep="rotation_6d",
                        to_rep="matrix",
                        seq="ZYX",
                        degrees=False,
                        euler_in_rpy=True,
                    )
                    print(f"cam_tag_pose: {cam_tag_pose}")
                except Exception as e:
                    print(
                        f"Error processing tags: {str(e)}"
                    )  # Debug print for any errors

            if event["id"] == "image":
                # Use K from camera_info_sub if available
                K = camera_info_sub.get_K()
                if K is None:
                    logger.warning(f"{' ' * 42}K is None")
                    continue

                image_array = event[
                    "value"
                ].to_numpy()  # this is from segmentation node, image_display
                color_img = image_array.reshape(HEIGHT, WIDTH, CHANNELS) # RGB

                # Only proceed with pose estimation if we have valid mask points
                if mask is not None and depth is not None:
                    # this pose is in the camera frame
                    if update:
                        pose = est.register(
                            K=K,
                            rgb=color_img, # RGB
                            depth=depth,
                            ob_mask=mask,
                            iteration=args.est_refine_iter,
                        )
                        update = False
                        kf_mean, kf_covariance = kf.initiate(get_6d_pose_arr_from_mat(pose))
                        is_kf_inited = True
                    else:
                        start_time = time.time()
                        bbox_xywh = _parse_output(mask)
                        center_x = bbox_xywh[0] + bbox_xywh[2] / 2
                        center_y = bbox_xywh[1] + bbox_xywh[3] / 2
                        # Use histogram statistics to find the peak depth value within focus range
                        valid_depth_mask = (depth > focus_distance_min) & (depth < focus_distance_max)
                        masked_depth = depth[mask & valid_depth_mask]
                        if len(masked_depth) > 0:
                            hist, bins = np.histogram(masked_depth, bins=50)  # Divide valid depth values into 50 bins
                            peak_bin = np.argmax(hist)  # Find the bin with the highest frequency
                            obj_avg_depth = bins[peak_bin]  # Use the middle value of this bin as the depth value
                        else:
                            obj_avg_depth = pose[:3, 3][2]
                        adjusted_last_pose = adjust_pose_to_image_point(
                            ob_in_cam=pose,
                            K=K,
                            x=center_x,
                            y=center_y,
                            z=obj_avg_depth
                        )
                        kf_mean, kf_covariance = kf.update_from_xyz(
                            kf_mean, kf_covariance, 
                            adjusted_last_pose[:3, 3]
                        )
                        kf_mean, kf_covariance = kf.predict(kf_mean, kf_covariance)
                        kf_mean, kf_covariance = kf.update(
                            kf_mean, kf_covariance,
                            get_6d_pose_arr_from_mat(pose)
                        )
                        adjusted_last_pose = weighted_average_RT(
                            get_mat_from_6d_pose_arr(kf_mean[:6]),
                            adjusted_last_pose,
                            average_RT_kf_weight
                        )
                        pose = est.track_one_w_spec_last_pose(
                            rgb=color_img,
                            depth=depth,
                            K=K,
                            iteration=args.track_refine_iter,
                            spec_last_pose=adjusted_last_pose,
                        )
                        if last_pose is not None:
                            pose_err = np.linalg.norm(pose[:3, 3] - last_pose[:3, 3])
                            logger.info(f"{' ' * 42}pose_err: {pose_err}")
                            if pose_err > threshold_pose_err:
                                logger.warning(f"{' ' * 42}pose_err is too large: {pose_err:4.2f}m, pose:{pose[:3, 3]}m")
                            else:
                                if cam_transform_left is not None and not USE_HEAD_CAMERA:
                                    pose_to_tag_left = cam_transform_left @ pose
                                    pose_to_tag_right = cam_transform_right @ pose
                                    logger.info(f"pose_to_tag_left: {pose_to_tag_left}")
                                    pose_converted_left = Transform.convert(
                                        pose_to_tag_left,
                                        from_rep="matrix",
                                        to_rep="rotation_6d",
                                        seq="ZYX",
                                        degrees=False,
                                        euler_in_rpy=True,
                                    )
                                    pose_converted_left = pose_converted_left.astype(np.float32)
                                    pose_converted_right = Transform.convert(
                                        pose_to_tag_right,
                                        from_rep="matrix",
                                        to_rep="rotation_6d",
                                        seq="ZYX",
                                        degrees=False,
                                        euler_in_rpy=True,
                                    )
                                    pose_converted_right = pose_converted_right.astype(np.float32)
                                    # node.send_output("pose", pa.array([pose_converted.ravel()]))
                                    node.send_output("pose_left", pa.array(pose_converted_left.ravel()))
                                    node.send_output("pose_right", pa.array(pose_converted_right.ravel()))
                                else:
                                    base_pose = transform_pose_node.transform_pose_to_base(pose)
                                    if base_pose is None:
                                        logger.warning(f"{' ' * 42}TF error")
                                    else:
                                        pose_pub.pubPose(base_pose)
                        end_time = time.time()
                        logger.info(f"{' ' * 42}Track time: {end_time - start_time} seconds")
                        # frame_count += 1
                # Just display the original image if no valid mask or depth
                else:
                    if is_kf_inited:
                        kf_mean, kf_covariance = kf.predict(kf_mean, kf_covariance)
                        pose = get_mat_from_6d_pose_arr(kf_mean[:6])
                        if last_pose is not None:
                            pose_err = np.linalg.norm(pose[:3, 3] - last_pose[:3, 3])
                            logger.info(f"{' ' * 42}kf pose_err: {pose_err}")
                            if pose_err > threshold_pose_err:
                                logger.warning(f"{' ' * 42}kf pose_err is too large: {pose_err:4.2f}m, pose:{pose[:3, 3]}m")
                            else:
                                base_pose = transform_pose_node.transform_pose_to_base(pose)
                                if base_pose is None:
                                    logger.warning(f"{' ' * 42}TF error")
                                pose_pub.pubPose(base_pose)
                last_pose = pose
                if pose is not None:
                    # center_pose = pose @ np.linalg.inv(to_origin)
                    # Make a copy of the image for visualization
                    vis_img = color_img.copy()
                    vis = draw_posed_3d_box(
                        K, img=vis_img, ob_in_cam=pose, bbox=bbox
                    )
                    vis = draw_xyz_axis(
                        vis,
                        ob_in_cam=pose,
                        scale=0.1,
                        K=K,
                        thickness=3,
                        transparency=0,
                        is_input_rgb=True,
                    )
                    node.send_output("image_display", pa.array(vis.ravel()))
                    if VISUALIZE:
                        if (1):
                            # Create colored visualization of depth map
                            depth_color = depth_to_colormap(depth, focus_distance_min, focus_distance_max)
                            # Create alpha mask based on depth validity
                            alpha_mask = np.where(
                                (depth >= focus_distance_min) & (depth <= focus_distance_max),
                                0.5,  # Alpha value for valid depth regions
                                0.0   # Completely transparent for invalid regions
                            )
                            # Apply transparency overlay
                            vis_img = vis.astype(np.float32)
                            for c in range(3):  # Blend each color channel
                                vis_img[..., c] = vis_img[..., c] * (1 - alpha_mask) + depth_color[..., c] * alpha_mask
                            # Convert back to uint8
                            vis_img = np.clip(vis_img, 0, 255).astype(np.uint8)
                            vis_img = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)
                            cv2.imshow("pose_estimation", vis_img) # show bgr
                        else:
                            vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                            cv2.imshow("pose_estimation", vis) # show bgr
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                else:
                    if VISUALIZE:
                        cv2.imshow("pose_estimation", color_img)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    node.send_output("image_display", pa.array(color_img.ravel()))

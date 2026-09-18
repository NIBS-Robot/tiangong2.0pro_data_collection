"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-02-24 10:27:30
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-03-12 16:14:14
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/pose_estimation_node.py
Description: 6D Pose estimation node for robot learning pipeline using FoundationPose
"""

from estimater import (  # Explicitly import needed items
    FoundationPose,
    ScorePredictor,
    PoseRefinePredictor,
    draw_posed_3d_box,
    draw_xyz_axis,
    set_logging_format,
    set_seed,
)
from datareader import dr  # Import specific modules needed
from Utils import (
    trimesh,
    erode_depth,
    bilateral_filter_depth,
    depth2xyzmap_batch,
)
import sys
import os
import cv2
import numpy as np
from dora import Node
import pyarrow as pa
import json
from robot_common.utils.transform_util import Transform
import time
import logging
from scipy.spatial.transform import Rotation
from robot_common.utils.kam import KalmanFilter6D
from typing import List
import torch
import argparse

# Add FoundationPose to path and setup visualization if enabled
sys.path.append("/home/hsy/third_party/FoundationPose")
VISUALIZE = int(os.getenv("VISUALIZE", "0"))
if VISUALIZE:
    cv2.namedWindow("pose_estimation", cv2.WINDOW_NORMAL)


def adjust_pose_to_image_point(
    ob_in_cam: np.ndarray,
    K: np.ndarray,
    x: float = -1.0,
    y: float = -1.0,
) -> np.ndarray:
    """
    Adjusts the 6D pose so that its projection matches the given 2D coordinate (x, y).
    This ensures the object's position in the image aligns with the expected location.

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

    # Calculate adjusted x, y translation components
    tx, ty = get_pose_xy_from_image_point(ob_in_cam, K, x, y)

    # Update the translation vector while preserving the z component
    t_new = np.array([tx, ty, t[2]])

    # Construct the new transformation matrix with the updated translation
    ob_in_cam_new = np.eye(4)
    ob_in_cam_new[:3, :3] = R
    ob_in_cam_new[:3, 3] = t_new

    return ob_in_cam_new


def get_pose_xy_from_image_point(
    ob_in_cam: np.ndarray,
    K: np.ndarray,
    x: float = -1.0,
    y: float = -1.0,
) -> np.ndarray:
    """
    Calculates the 3D position (x,y) that would project to the given 2D image coordinate.
    Uses the pinhole camera model and maintains the original depth.

    Parameters:
    - K: Camera intrinsic matrix (3x3).
    - ob_in_cam: Original 6D pose as a 4x4 transformation matrix.
    - x, y: Desired 2D coordinates on the image plane.

    Returns:
    - (tx, ty): New x,y translation components in 3D space
    """
    # # Convert inputs to float if they're numpy arrays
    # x = float(x) if isinstance(x, np.ndarray) else x
    # y = float(y) if isinstance(y, np.ndarray) else y

    if x == -1.0 or y == -1.0:
        return x, y

    # Extract rotation (R) and translation (t) from the original pose
    t = ob_in_cam[:3, 3]

    # Camera intrinsic parameters
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    # Keep the depth (tz) the same
    tz = t[2]

    # Use depth to match the desired 2D point
    tx = (x - cx) * tz / fx
    ty = (y - cy) * tz / fy

    return tx, ty


def _parse_output(
    mask_np: np.ndarray,
) -> List[int]:
    """
    Extract bounding box coordinates from a binary mask.
    First applies erosion to clean up the mask, then computes the bounding box.

    Parameters:
    - mask_np: Binary mask as numpy array

    Returns:
    - bbox: Bounding box as [x_min, y_min, width, height]
    """
    # Perform erosion on the mask to clean up noise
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
    """
    Convert a 6D pose array (xyz + euler angles) to a 4x4 transformation matrix.

    Parameters:
    - pose_arr: 6D array with first 3 elements as position and last 3 as Euler angles

    Returns:
    - transformation_matrix: 4x4 homogeneous transformation matrix
    """
    # Extract position (xyz)
    xyz = pose_arr[:3]

    # Extract Euler angles
    euler_angles = pose_arr[3:]

    # Generate rotation matrix from Euler angles
    rotation = Rotation.from_euler("xyz", euler_angles, degrees=False)
    rotation_matrix = rotation.as_matrix()

    # Create 4x4 transformation matrix
    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = rotation_matrix
    transformation_matrix[:3, 3] = xyz

    return transformation_matrix


def get_6d_pose_arr_from_mat(pose):
    """
    Convert a 4x4 transformation matrix to a 6D pose array (xyz + euler angles).

    Parameters:
    - pose: 4x4 homogeneous transformation matrix

    Returns:
    - 6D array: Concatenated position (xyz) and Euler angles
    """
    # Extract position components
    xyz = pose[:3, 3]
    rotation_matrix = pose[:3, :3]
    euler_angles = Rotation.from_matrix(rotation_matrix).as_euler("xyz", degrees=False)
    return np.r_[xyz, euler_angles]


def track_one_w_spec_last_pose(
    foundation_pose, rgb, depth, K, iteration, spec_last_pose, extra={}
):
    """
    Track an object using a specified last pose as the starting point.
    Applies depth preprocessing and uses the pose refinement predictor.

    Parameters:
    - foundation_pose: The FoundationPose instance
    - rgb: RGB image
    - depth: Depth image
    - K: Camera intrinsic matrix
    - iteration: Number of refinement iterations
    - spec_last_pose: Previous pose to start refinement from
    - extra: Dictionary for additional outputs

    Returns:
    - Refined object pose as a 4x4 transformation matrix
    """
    # Convert depth to tensor and preprocess
    depth = torch.as_tensor(depth, device="cuda", dtype=torch.float)
    depth = erode_depth(depth, radius=2, device="cuda")
    depth = bilateral_filter_depth(depth, radius=2, device="cuda")
    logging.info("depth processing done")

    xyz_map = depth2xyzmap_batch(
        depth[None],
        torch.as_tensor(K, dtype=torch.float, device="cuda")[None],
        zfar=np.inf,
    )[0]

    # Predict refined pose using the specified last pose
    pose, vis = refiner.predict(
        mesh=foundation_pose.mesh,
        mesh_tensors=foundation_pose.mesh_tensors,
        rgb=rgb,
        depth=depth,
        K=K,
        ob_in_cams=spec_last_pose.reshape(1, 4, 4),
        normal_map=None,
        xyz_map=xyz_map,
        mesh_diameter=foundation_pose.diameter,
        glctx=foundation_pose.glctx,
        iteration=iteration,
        get_vis=foundation_pose.debug >= 2,
    )
    logging.info("pose done")
    if foundation_pose.debug >= 2:
        extra["vis"] = vis
    return (
        (pose @ foundation_pose.get_tf_to_centered_mesh())
        .data.cpu()
        .numpy()
        .reshape(4, 4)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # code_dir = '/home/qtus/FoundationPose'
    code_dir = "/home/hsy/third_party/FoundationPose"
    parser.add_argument(
        "--mesh_file", type=str, default=f"{code_dir}/demo_data/cup/mesh/cup.obj"
    )
    parser.add_argument("--est_refine_iter", type=int, default=10)
    parser.add_argument("--track_refine_iter", type=int, default=3)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--debug_dir", type=str, default=f"{code_dir}/debug")
    args = parser.parse_args()
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    set_logging_format()
    set_seed(0)

    mesh = trimesh.load(args.mesh_file)

    debug = args.debug
    debug_dir = args.debug_dir
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

    bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)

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
    depth = None  # Initialize depth variable
    update = False
    cam_tag_pose = None
    kf = KalmanFilter6D(0.01)
    kf_mean, kf_covariance = None, None

    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "reset":
                frame_count = 0
                mask = None
                K = None
                depth = None

            if event["id"] == "intrinsics":
                try:
                    # Convert PyArrow to string first
                    intrinsics_str = event["value"][0].as_py()
                    # Parse the string as JSON
                    intrinsics = json.loads(intrinsics_str)
                    # Now we know intrinsics exists
                    fx = float(intrinsics["fx"])
                    fy = float(intrinsics["fy"])
                    ppx = float(intrinsics["ppx"])
                    ppy = float(intrinsics["ppy"])
                    height = int(intrinsics["height"])
                    width = int(intrinsics["width"])

                    K = np.array([[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]])

                except Exception as e:
                    print(f"Error parsing intrinsics: {e}")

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
                if K is None:
                    continue

                image_array = event[
                    "value"
                ].to_numpy()  # this is from segmentation node, image_display
                color_img = image_array.reshape(HEIGHT, WIDTH, CHANNELS)

                # Only proceed with pose estimation if we have valid mask points
                if mask is not None and np.any(mask) and depth is not None:
                    # this pose is in the camera frame register at the first frame
                    if update:
                        pose = est.register(
                            K=K,
                            rgb=color_img,
                            depth=depth,
                            ob_mask=mask,
                            iteration=args.est_refine_iter,
                        )
                        update = False
                    else:
                        # tracking with the last pose
                        start_time = time.time()
                        bbox_xywh = _parse_output(mask)
                        adjusted_last_pose = adjust_pose_to_image_point(
                            ob_in_cam=pose,
                            K=K,
                            x=bbox_xywh[0] + bbox_xywh[2] / 2,
                            y=bbox_xywh[1] + bbox_xywh[3] / 2,
                        )
                        pose = track_one_w_spec_last_pose(
                            foundation_pose=est,
                            rgb=color_img,
                            depth=depth,
                            K=K,
                            iteration=args.track_refine_iter,
                            spec_last_pose=adjusted_last_pose,
                        )

                        # pose = est.track_one(
                        #     rgb=color_img,
                        #     depth=depth,
                        #     K=K,
                        #     iteration=args.track_refine_iter,
                        # )

                        end_time = time.time()
                        logger.info(f"Track time: {end_time - start_time} seconds")
                    center_pose = pose @ np.linalg.inv(to_origin)
                    # Make a copy of the image for visualization
                    vis_img = color_img.copy()
                    vis = draw_posed_3d_box(
                        K, img=vis_img, ob_in_cam=center_pose, bbox=bbox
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
                        cv2.imshow("pose_estimation", vis)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                    if cam_tag_pose is not None:
                        # print(f"pose: {pose}")
                        pose_to_tag = np.linalg.inv(cam_tag_pose) @ pose
                        # print(f"pose_to_tag: {pose_to_tag}")
                        # Print only x-axis component (first column of rotation matrix and x translation)
                        x_axis_pose = {
                            "rotation_x": pose_to_tag[
                                :3, 0
                            ],  # First column of rotation matrix
                        }
                        pose_converted = Transform.convert(
                            pose_to_tag,
                            from_rep="matrix",
                            to_rep="rotation_6d",
                            seq="ZYX",
                            degrees=False,
                            euler_in_rpy=True,
                        )
                        pose_converted = pose_converted.astype(np.float32)
                        # print(f"pose_converted: {pose_converted}")
                        # node.send_output("pose", pa.array([pose_converted.ravel()]))
                        node.send_output("pose", pa.array(pose_converted.ravel()))
                    else:
                        # node.send_output("pose", pa.array([pose.ravel()]))
                        node.send_output("pose", pa.array(pose.ravel()))

                    # frame_count += 1
                # Just display the original image if no valid mask or depth
                else:
                    node.send_output("image_display", pa.array(color_img.ravel()))

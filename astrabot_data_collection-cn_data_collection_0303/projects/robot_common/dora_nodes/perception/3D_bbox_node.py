"""
3D Bounding Box Detection Dora Node

A Dora node that provides 3D object detection services using the 3D_bbox helper functions.
This node can process RGB-D data streams and detect 3D bounding boxes for specified objects.

Author: JihaiZhao jihai518@gmail.com
Date: 2025-08-11 17:45:55
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-08-18 20:35:00
FilePath: /rndcode/projects/robot_common/dora_nodes/perception/3D_bbox_node.py
Description: a node to draw 3D bounding box on image: GroundSAM (by cloud_intelligence) for object detection with ZED depth
"""

from dora import Node
import numpy as np
import pyarrow as pa
import cv2

# cv2.namedWindow("annotated_image", cv2.WINDOW_NORMAL)
import os
import json
from robot_common.utils.ThreeD_bbox import Object3DDetector, draw_3d_bbox_on_image
from robot_common.utils.dora import DoraImageCodec, RGB8


def load_camera_config(config_path: str):
    """Load camera intrinsic and extrinsic parameters from JSON file.

    Expected JSON format:
    {
        "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
        "distortion_coefficients": [k1, k2, p1, p2, k3],
        "transformation_matrix": [[r11, r12, r13, tx], [r21, r22, r23, ty], [r31, r32, r33, tz], [0, 0, 0, 1]]
    }
    """
    with open(config_path, "r") as f:
        config = json.load(f)

    camera_matrix = np.array(config["camera_matrix"], dtype=np.float32)
    # TODO: This is a hack to get the camera matrix to work with the image size.
    camera_matrix[0, 0] = camera_matrix[0, 0] / 2
    camera_matrix[1, 1] = camera_matrix[1, 1] / 1.5
    camera_matrix[0, 2] = camera_matrix[0, 2] / 2
    camera_matrix[1, 2] = camera_matrix[1, 2] / 1.5
    dist_coeffs = np.array(config["distortion_coefficients"], dtype=np.float32)

    # Transformation matrix from the calibration (typically camera-to-robot or robot-to-camera)
    # This needs to be verified based on your calibration setup
    transformation_matrix = np.array(config["transformation_matrix"], dtype=np.float32)

    print(f"Loaded camera config from {config_path}")
    print(f"Camera matrix: {camera_matrix}")
    print(f"Distortion coeffs: {dist_coeffs}")
    print(f"Transformation matrix: {transformation_matrix}")
    print("Note: Verify if transformation matrix is robot-to-camera or camera-to-robot")
    return camera_matrix, dist_coeffs, transformation_matrix


def transform_camera_to_robot(camera_point, transformation_matrix):
    """Transform a point from camera frame to robot frame.

    Args:
        camera_point: 3D point in camera frame [x, y, z]
        transformation_matrix: 4x4 transformation matrix from camera to robot frame

    Returns:
        3D point in robot frame [x, y, z]
    """
    # Convert to homogeneous coordinates
    camera_point_homo = np.array(
        [camera_point[0], camera_point[1], camera_point[2], 1.0]
    )

    # Apply transformation
    robot_point_homo = transformation_matrix @ camera_point_homo

    # Return 3D coordinates (drop homogeneous coordinate)
    return robot_point_homo[:3]


def main():
    detector = Object3DDetector()
    node = Node()

    current_image = None
    current_depth = None
    visualize = bool(int(os.getenv("VISUALIZE", "0")))
    camera_matrix, _, transformation_matrix = load_camera_config(
        os.getenv("CAMERA_CONFIG_PATH")
    )

    for event in node:
        if event["id"] == "tick":
            # Process when we have all required data
            if (
                current_image is not None
                and current_depth is not None
                and camera_matrix is not None
            ):
                # Convert image format for detection
                from PIL import Image

                if current_image.dtype != np.uint8:
                    current_image = (current_image * 255).astype(np.uint8)
                pil_image = Image.fromarray(current_image)

                # Use prompt-based detection
                prompt = "flower pot. pink bowl."  # Can be made configurable

                # Convert camera matrix to the expected camera_intrinsics format
                camera_intrinsics = {
                    "fx": float(camera_matrix[0, 0]),
                    "fy": float(camera_matrix[1, 1]),
                    "ppx": float(camera_matrix[0, 2]),
                    "ppy": float(camera_matrix[1, 2]),
                }

                detections_3d = detector.detect_3d_objects(
                    pil_image, current_depth, camera_intrinsics, prompt
                )

                if detections_3d:
                    # Send 3D detection results with both camera and robot frame coordinates
                    detection_data = []
                    for detection_id, detection in enumerate(detections_3d):
                        # Camera frame coordinates (original)
                        camera_center = detection["bbox_3d"]["center"]
                        camera_dimensions = detection["bbox_3d"]["dimensions"]

                        # Transform center point to robot frame
                        robot_center = transform_camera_to_robot(
                            camera_center, transformation_matrix
                        )

                        # Dimensions remain the same (no rotation assumed for dimensions)
                        robot_dimensions = camera_dimensions  # Dimensions are lengths, not affected by translation

                        # Get orientation from rotation matrix
                        if "rotation_matrix" in detection["bbox_3d"]:
                            # Convert rotation matrix to quaternion
                            rotation_matrix = detection["bbox_3d"]["rotation_matrix"]
                            import scipy.spatial.transform as spt

                            r = spt.Rotation.from_matrix(rotation_matrix)
                            quaternion = (
                                r.as_quat()
                            )  # [x, y, z, w] format (scalar last)
                            orientation = quaternion  # [x, y, z, w]
                        else:
                            # Default orientation if no rotation matrix available (identity quaternion)
                            orientation = [0.0, 0.0, 0.0, 1.0]  # [x, y, z, w]

                        # Pack data: detection_id, robot_center(3), robot_dims(3), orientation(4)
                        detection_data.extend(
                            [
                                detection_id,
                                *robot_center,  # robot frame center (x, y, z)
                                *robot_dimensions,  # robot frame dimensions (l, w, h)
                                *orientation,  # robot frame orientation (x, y, z, w) quaternion
                            ]
                        )
                        print(
                            f"    Robot frame  - pos=({robot_center[0]:.2f},{robot_center[1]:.2f},{robot_center[2]:.2f}) "
                            f"size=({robot_dimensions[0]:.2f},{robot_dimensions[1]:.2f},{robot_dimensions[2]:.2f}) "
                            f"quat=({orientation[0]:.3f},{orientation[1]:.3f},{orientation[2]:.3f},{orientation[3]:.3f})"
                        )

                    node.send_output("detections_3d", pa.array(detection_data))

                    # Send annotated image
                    annotated_image = draw_3d_bbox_on_image(
                        current_image, detections_3d, camera_intrinsics
                    )
                    if visualize:
                        # Convert RGB to BGR for OpenCV display (cv2.imshow expects BGR)
                        annotated_image_bgr = cv2.cvtColor(
                            annotated_image, cv2.COLOR_RGB2BGR
                        )
                        cv2.imshow("annotated_image", annotated_image_bgr)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    # Send annotated image
                    annotated_image_data, annotated_image_meta = (
                        DoraImageCodec.encode_array(
                            annotated_image, encoding=RGB8(), src_color_format="rgb"
                        )
                    )
                    node.send_output(
                        "annotated_image",
                        annotated_image_data,
                        metadata=annotated_image_meta,
                    )

        elif event["id"] == "left_image" or event["id"] == "right_image":
            current_image = event["value"].to_numpy(zero_copy_only=False)
            current_image = current_image.reshape(event["metadata"]["shape"])

        elif event["id"] == "depth":
            current_depth = event["value"].to_numpy(zero_copy_only=False)
            current_depth = current_depth.reshape(event["metadata"]["shape"])

        elif event["id"] == "stop":
            break


if __name__ == "__main__":
    main()

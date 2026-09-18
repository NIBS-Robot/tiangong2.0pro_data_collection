"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-03-10 10:27:30
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-03-12 16:14:14
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/apriltag_node.py
Description:
"""

import numpy as np
import cv2
from dora import Node
import pyarrow as pa
import json
import pupil_apriltags as apriltag
from robot_common.utils.transform_util import Transform
import os


class AprilTagDetector:
    def __init__(self):
        self.HEIGHT = 480
        self.WIDTH = 640
        self.CHANNELS = 3
        self.VISUALIZE = int(os.getenv("VISUALIZE", "0"))

        # Initialize AprilTag detector
        # Using tag36h11 family as it's the most robust
        self.detector = apriltag.Detector(
            families="tag36h11",
            nthreads=4,
            quad_decimate=2.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
            debug=0,
        )

    def detect_and_estimate(self, image, K):
        # Convert to grayscale for AprilTag detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Detect AprilTags
        results = self.detector.detect(
            gray,
            estimate_tag_pose=True,
            camera_params=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
            tag_size=0.05,
        )  # tag size in meters

        if not results:
            return None, image

        # Process detection results
        vis_img = image.copy()
        poses = []

        for r in results:
            # Get pose information
            pose_m = np.eye(4)
            pose_m[:3, :3] = r.pose_R
            pose_m[:3, 3] = r.pose_t.flatten()
            print(f"pose_m: {pose_m}")

            # Convert pose to our standard format
            pose_converted = Transform.convert(
                pose_m,
                from_rep="matrix",
                to_rep="rotation_6d",
                seq="ZYX",
                degrees=False,
                euler_in_rpy=True,
            )
            poses.append(
                {
                    "tag_id": r.tag_id,
                    "pose": pose_converted,
                    "center": r.center,
                    "corners": r.corners,
                }
            )

            # Draw detection results
            for idx in range(4):
                cv2.line(
                    vis_img,
                    tuple(r.corners[idx - 1].astype(int)),
                    tuple(r.corners[idx].astype(int)),
                    (0, 255, 0),
                    2,
                )

            # Draw tag ID
            cv2.putText(
                vis_img,
                str(r.tag_id),
                tuple(r.center.astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

            # Draw pose axes if visualization is enabled
            if self.VISUALIZE:
                # Project 3D axes onto image plane
                axis_length = 0.05  # 5cm
                axis_points = np.array(
                    [
                        [0, 0, 0],
                        [axis_length, 0, 0],  # X-axis (Red)
                        [0, axis_length, 0],  # Y-axis (Green)
                        [0, 0, axis_length],  # Z-axis (Blue)
                    ]
                )

                # Project points
                rvec, _ = cv2.Rodrigues(r.pose_R)
                tvec = r.pose_t
                img_points, _ = cv2.projectPoints(axis_points, rvec, tvec, K, None)
                img_points = img_points.reshape(-1, 2).astype(int)

                # Draw axes
                origin = tuple(img_points[0])
                cv2.line(
                    vis_img, origin, tuple(img_points[1]), (0, 0, 255), 2
                )  # X-axis in Red
                cv2.line(
                    vis_img, origin, tuple(img_points[2]), (0, 255, 0), 2
                )  # Y-axis in Green
                cv2.line(
                    vis_img, origin, tuple(img_points[3]), (255, 0, 0), 2
                )  # Z-axis in Blue

        return poses, vis_img


def main():
    node = Node()
    detector = AprilTagDetector()
    K = None
    send_tags = False

    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "intrinsics":
                try:
                    # Convert PyArrow to string first
                    intrinsics_str = event["value"][0].as_py()
                    # Parse the string as JSON
                    intrinsics = json.loads(intrinsics_str)

                    # Extract camera parameters
                    fx = float(intrinsics["fx"])
                    fy = float(intrinsics["fy"])
                    ppx = float(intrinsics["ppx"])
                    ppy = float(intrinsics["ppy"])

                    K = np.array([[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]])

                except Exception as e:
                    print(f"Error parsing intrinsics: {e}")

            if event["id"] == "image" and not send_tags:
                if K is None:
                    continue

                # Process image
                image_array = event["value"].to_numpy()
                color_img = image_array.reshape(
                    detector.HEIGHT, detector.WIDTH, detector.CHANNELS
                )

                # Detect tags and estimate poses
                poses, vis_img = detector.detect_and_estimate(color_img, K)

                # Show visualization if enabled
                if detector.VISUALIZE:
                    cv2.imshow("AprilTag Detections", vis_img)
                    cv2.waitKey(1)

                # Send pose data if tags were detected
                if poses:
                    # Convert poses to JSON string
                    poses_json = json.dumps(
                        [{"pose": p["pose"].tolist()} for p in poses]
                    )
                    print(f"poses_json: {poses_json}")
                    node.send_output("tags", pa.array([poses_json]))
                    send_tags = True


if __name__ == "__main__":
    main()

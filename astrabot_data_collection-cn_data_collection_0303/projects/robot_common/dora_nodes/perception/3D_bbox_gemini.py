"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-08-13 12:36:48
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-08-13 14:08:58
FilePath: /rndcode/projects/robot_common/dora_nodes/perception/3D_bbox_gemini.py
Description:
"""

from google import genai
from google.genai import types
from PIL import Image
import json
import cv2
import numpy as np
import math

# import pyarrow as pa
from dora import Node


class Gemini3DBoundingBox:
    def __init__(self, api_key: str = "AIzaSyAR5Q21VowIywopVtFOgEYbvkWWKLfYuvE"):
        self.client = genai.Client(api_key=api_key)
        self.prompt = """
                      Detect the 3D bounding boxes of the robot in the image.a
                      Output a json list where each entry contains the object name in "label" and its 3D bounding box in "box_3d"
                      The 3D bounding box format should has 9 values: [x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw].
                      """
        self.config = types.GenerateContentConfig(
            temperature=0.5,
        )

    @staticmethod
    def _parse_json(json_output: str) -> str:
        """Parse JSON output by removing markdown fencing"""
        lines = json_output.splitlines()
        for i, line in enumerate(lines):
            if line == "```json":
                json_output = "\n".join(
                    lines[i + 1 :]
                )  # Remove everything before "```json"
                json_output = json_output.split("```")[
                    0
                ]  # Remove everything after the closing "```"
                break  # Exit the loop once "```json" is found
        return json_output

    def _project_3d_to_2d(self, point_3d, intrinsics):
        """Project 3D point to 2D using camera intrinsics"""
        x, y, z = point_3d
        if z <= 0:
            z = 0.01
        x_2d = (x * intrinsics[0][0] / z) + intrinsics[0][2]
        y_2d = (y * intrinsics[1][1] / z) + intrinsics[1][2]
        return int(x_2d), int(y_2d)

    def _quaternion_from_rpy(self, roll, pitch, yaw):
        """Convert roll, pitch, yaw to quaternion"""
        sr, sp, sy = np.sin(np.array([roll, pitch, yaw]) / 2)
        cr, cp, cy = np.cos(np.array([roll, pitch, yaw]) / 2)

        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        qw = cr * cp * cy + sr * sp * sy

        return np.array([qx, qy, qz, qw])

    def _quaternion_to_rotation_matrix(self, q):
        """Convert quaternion to rotation matrix"""
        qx, qy, qz, qw = q
        return np.array(
            [
                [
                    1 - 2 * qy**2 - 2 * qz**2,
                    2 * qx * qy - 2 * qw * qz,
                    2 * qx * qz + 2 * qw * qy,
                ],
                [
                    2 * qx * qy + 2 * qw * qz,
                    1 - 2 * qx**2 - 2 * qz**2,
                    2 * qy * qz - 2 * qw * qx,
                ],
                [
                    2 * qx * qz - 2 * qw * qy,
                    2 * qy * qz + 2 * qw * qx,
                    1 - 2 * qx**2 - 2 * qy**2,
                ],
            ]
        )

    def _get_box_corners(self, box_3d):
        """Get 8 corners of a 3D bounding box using proper rotation"""
        if len(box_3d) < 9:
            print(f"Warning: box_3d incomplete: {box_3d}")
            return None

        center = np.array(box_3d[:3])
        size = np.array(box_3d[3:6])
        rpy = np.array(box_3d[6:9]) * math.pi / 180

        # Ensure positive size
        size = np.abs(size)
        if np.any(size == 0):
            size = np.where(size == 0, 0.1, size)

        # Create 8 corners
        half_size = size / 2
        corners = []
        for x in [-half_size[0], half_size[0]]:
            for y in [-half_size[1], half_size[1]]:
                for z in [-half_size[2], half_size[2]]:
                    corners.append([x, y, z])

        corners = np.array(corners)
        # Reorder to match HTML implementation
        corners = corners[[1, 3, 7, 5, 0, 2, 6, 4]]

        # Apply rotation using quaternion
        quaternion = self._quaternion_from_rpy(*rpy)
        rotation_matrix = self._quaternion_to_rotation_matrix(quaternion)

        rotated_corners = corners @ rotation_matrix.T
        world_corners = rotated_corners + center

        return world_corners

    def detect_3d_bbox(self, image: Image.Image) -> list:
        response = self.client.models.generate_content(
            model="gemini-2.5-flash", contents=[image, self.prompt], config=self.config
        )
        return response.text


node = Node()
gemini_3d_bbox = Gemini3DBoundingBox()
K = None
for event in node:
    if event["id"] == "stop":
        break

    if event["id"] == "intrinsics":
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

    if event["id"] == "image":
        image = event["value"].to_numpy(zero_copy_only=False)
        image = image.reshape(event["metadata"]["shape"])
        # Convert numpy array to PIL Image
        if len(image.shape) == 3 and image.shape[2] == 3:
            # BGR to RGB conversion if needed
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
        else:
            pil_image = Image.fromarray(image)

        bounding_boxes_3d = gemini_3d_bbox.detect_3d_bbox(pil_image)
        bounding_boxes_3d = json.loads(gemini_3d_bbox._parse_json(bounding_boxes_3d))

        # Draw 3D bounding boxes
        for i, box_data in enumerate(bounding_boxes_3d):
            if "box_3d" not in box_data:
                continue
            corners = gemini_3d_bbox._get_box_corners(box_data["box_3d"])
            print(corners)
            if corners is None:
                continue
            # Project all corners to 2D
            projected_corners = []
            for corner in corners:
                x_2d, y_2d = gemini_3d_bbox._project_3d_to_2d(corner, K)
                projected_corners.append((x_2d, y_2d))
            print(projected_corners)
            # Draw box edges
            edges = [
                (0, 1),
                (1, 3),
                (3, 2),
                (2, 0),  # Bottom face
                (4, 5),
                (5, 7),
                (7, 6),
                (6, 4),  # Top face
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),  # Vertical edges
            ]
            for edge in edges:
                pt1 = projected_corners[edge[0]]
                pt2 = projected_corners[edge[1]]
                # Check bounds
                if (
                    0 <= pt1[0] < width
                    and 0 <= pt1[1] < height
                    and 0 <= pt2[0] < width
                    and 0 <= pt2[1] < height
                ):
                    cv2.line(image, pt1, pt2, (0, 0, 255), 2)
        cv2.imshow("3D Bounding Boxes", image)
        cv2.waitKey(1)

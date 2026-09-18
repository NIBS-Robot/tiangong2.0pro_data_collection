"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-09-19 13:42:13
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-09-19 14:33:22
FilePath: /rndcode/projects/robot_common/dora_nodes/visualize/data_collection_helper_node.py
Description:
"""

import os
import ast
import cv2
import numpy as np
import pandas as pd
from dora import Node
from robot_common.utils.pose_projector import PoseProjector

VISUALIZE_POSE = bool(int(os.getenv("VISUALIZE_POSE", "1")))


class DataCollectionHelperNode(Node):
    def __init__(self, name: str):
        super().__init__(name)
        self.center = ast.literaleval(os.getenv("CENTER", "[0, 0]"))  # Center in mm
        self.radius = float(os.getenv("RADIUS", "1"))  # Radius in mm
        self.pose_projector = PoseProjector("camera_config.json", "RIGHT")
        self.arm_side = "right"  # Must match the pose projector arm side

    def random_pose(self):
        """Generate a random point inside the specified circle and create pose data."""
        # Generate random angle between 0 and 2*pi
        theta = np.random.uniform(0, 2 * np.pi)

        # Generate random radius using sqrt for uniform distribution in circle
        r = self.radius * np.sqrt(np.random.uniform(0, 1))

        # Convert polar to cartesian coordinates (already in mm)
        x = self.center[0] + r * np.cos(theta)
        y = self.center[1] + r * np.sin(theta)
        z = 0

        # Create pose data in the format expected by PoseProjector
        # The projector expects [x, y, z, rx, ry, rz] where positions are in mm
        pose_data = [x, y, z, 0, 0, 0]  # Add zero rotations

        # Create a pandas Series in the format expected by visualize_pose_on_frame
        column_name = f"observation_states_ee_pose_{self.arm_side}"
        pose_series = pd.Series({column_name: pose_data})

        return pose_series

    def run(self):
        for event in self.node:
            if event["id"] == "image":
                image = event["value"]

                # Transform center point from robot frame to camera frame and project to image
                center_3d_robot = np.array(
                    [self.center[0], self.center[1], 0]
                )  # z=0 for ground plane
                center_3d_camera = self.pose_projector.transform_pose_to_camera_frame(
                    center_3d_robot
                )

                # Only project if point is in front of camera
                if center_3d_camera[2] > 0:
                    center_image = self.pose_projector.project_3d_to_image(
                        center_3d_camera
                    )

                    # Calculate circle radius in image space by projecting a point at the edge
                    edge_3d_robot = np.array(
                        [self.center[0] + self.radius, self.center[1], 0]
                    )
                    edge_3d_camera = self.pose_projector.transform_pose_to_camera_frame(
                        edge_3d_robot
                    )

                    if edge_3d_camera[2] > 0:
                        edge_image = self.pose_projector.project_3d_to_image(
                            edge_3d_camera
                        )
                        radius_image = int(
                            np.sqrt(
                                (edge_image[0] - center_image[0]) ** 2
                                + (edge_image[1] - center_image[1]) ** 2
                            )
                        )
                    else:
                        radius_image = 0
                else:
                    center_image = None
                    radius_image = 0

                # Visualize the pose if pose_data exists
                if (
                    hasattr(self.pose_projector, "pose_data")
                    and self.pose_projector.pose_data is not None
                ):
                    frame = self.pose_projector.visualize_pose_on_frame(
                        image, self.pose_projector.pose_data
                    )
                else:
                    frame = image.copy()

                # Draw the center circle if visualization is enabled and center is visible
                if VISUALIZE_POSE and center_image is not None:
                    cv2.circle(
                        frame, center_image, 5, (255, 0, 0), -1
                    )  # Blue filled circle for center
                    if radius_image > 0:
                        cv2.circle(
                            frame, center_image, radius_image, (0, 0, 255), 2
                        )  # Red circle boundary

                    cv2.imshow("frame", frame)
                    cv2.waitKey(1)

            elif event["id"] == "update":
                self.pose_projector.pose_data = self.random_pose()
            elif event["id"] == "stop":
                break


def main():
    node = DataCollectionHelperNode("data_collection_helper")
    node.run()


if __name__ == "__main__":
    main()

#!/usr/bin/env python
from dora import Node
import rerun as rr
import os
import numpy as np
from scipy.spatial.transform import Rotation
from typing import List, Tuple


class RerunPoseTrajectoryNode:
    """Pose trajectory visualization node using Rerun

    Usage:
        - include it in the graph.yaml file
        - give it the eepose input (x, y, z, roll, pitch, yaw)
        - optionally add a stop input to exit the node
    """

    def __init__(
        self,
        dashboard_name: str,
        recording_id: str | None = None,
        world_bounds: List[float] = None,
    ):
        """Initialize the RerunPoseTrajectoryNode.

        Args:
            dashboard_name (str): Name of the Rerun dashboard.
            recording_id (str, optional): Recording ID for the Rerun dashboard. Defaults to None.
            world_bounds (List[float], optional): List of [minx, miny, minz, maxx, maxy, maxz] for view bounds. Defaults to None.
        """
        # Initialize rerun
        rr.init(dashboard_name, recording_id=recording_id)
        if recording_id is None:
            rr.spawn(memory_limit="10%")
        else:
            rr.connect_grpc()
        self.node = Node()
        self.world_bounds = world_bounds

        # Store trajectory points
        self.trajectory_points: List[Tuple[float, float, float]] = []
        self.x_arrow = rr.Arrows3D(origins=[[0, 0, 0]], vectors=[[1, 0, 0]], colors=[[255, 0, 0]])  # 红色 X 轴
        self.y_arrow = rr.Arrows3D(origins=[[0, 0, 0]], vectors=[[0, 1, 0]], colors=[[0, 255, 0]])  # 绿色 Y 轴
        self.z_arrow = rr.Arrows3D(origins=[[0, 0, 0]], vectors=[[0, 0, 1]], colors=[[0, 0, 255]])  # 蓝色 Z 轴

        # Initialize the coordinate frame
        self._setup_coordinate_frame()

    def _setup_coordinate_frame(self):
        """Set up the initial coordinate frame visualization."""
        # Create a coordinate frame at the origin
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

        # Add a grid to help with spatial reference
        rr.log("world/grid", rr.Grid3D(), static=True)

        # Set up view bounds if provided
        if self.world_bounds is not None:
            minx, miny, minz, maxx, maxy, maxz = self.world_bounds
            # Create a transform that centers the view on the bounds
            center = [(maxx + minx) / 2, (maxy + miny) / 2, (maxz + minz) / 2]
            scale = max(maxx - minx, maxy - miny, maxz - minz)
            
            # Set up the view transform
            rr.log(
                "world/view",
                rr.Transform3D(
                    translation=center,
                    scale=scale,
                ),
                static=True,
            )

    def _euler_to_rotation_matrix(
        self, roll: float, pitch: float, yaw: float
    ) -> np.ndarray:
        """Convert Euler angles to a rotation matrix."""
        # Roll (around X)
        Rx = np.array(
            [
                [1, 0, 0],
                [0, np.cos(roll), -np.sin(roll)],
                [0, np.sin(roll), np.cos(roll)],
            ]
        )

        # Pitch (around Y)
        Ry = np.array(
            [
                [np.cos(pitch), 0, np.sin(pitch)],
                [0, 1, 0],
                [-np.sin(pitch), 0, np.cos(pitch)],
            ]
        )

        # Yaw (around Z)
        Rz = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        )

        return Rz @ Ry @ Rx

    def log_pose(
        self, pose_data: np.ndarray, frame_nr: int, trajectory_name: str
    ) -> None:
        """Log the current pose and update trajectory.

        Args:
            pose_data: Array containing (x, y, z, roll, pitch, yaw)
            frame_nr: Current frame number
            trajectory_name: Name of the trajectory
        """
        x, y, z, roll, pitch, yaw = pose_data

        # Update trajectory points
        self.trajectory_points.append((x, y, z))

        # Set the time for this frame
        rr.set_time("frame_nr", sequence=frame_nr)

        # Convert euler angles to quaternion
        rotation = Rotation.from_euler("xyz", [roll, pitch, yaw])
        #quaternion_np = np.array(rotation.as_quat()).astype(np.float32)
        transform = rr.Transform3D(
            translation=np.array([x, y, z]),
            quaternion=rotation,
            # from_parent=True
        )
        
        # print(f"quaternion_np: {quaternion_np}")

        # Create transform object and log it
        # rr.log(
        #     f"world/{trajectory_name}/ee_pose",
        #     rr.Transform3D(
        #         translation=np.array([x, y, z]),
        #         rotation=RotationQuat(xyzw=quaternion_np),
        #     ),
        # )
        rr.log(f"{trajectory_name}/x", transform)
        # print(f"transform: {transform}")
        rr.log(f"{trajectory_name}/y", transform)
        rr.log(f"{trajectory_name}/z", transform)
        rr.log(f"{trajectory_name}/x", self.x_arrow)
        rr.log(f"{trajectory_name}/y", self.y_arrow)
        rr.log(f"{trajectory_name}/z", self.z_arrow)
        # Log the trajectory
        if len(self.trajectory_points) > 1:
            trajectory_array = np.array(self.trajectory_points)
            rr.log(
                f"world/{trajectory_name}/trajectory",
                rr.LineStrips3D(
                    [trajectory_array],  # Wrap in a list for a single strip
                    colors=np.array([[0, 255, 0, 255]]),  # Green color
                ),
            )

    def run(self) -> None:
        frame_nr = 0
        for event in self.node:
            if event["type"] != "INPUT":
                continue

            if event["id"] == "stop":
                print("[Server] Exit server dora node.")
                break

            # Check if the input ID is in the format "trajectory/<name>"
            if not event["id"].startswith("trajectory/"):
                print(
                    f"[Warning] Invalid input ID format: {event['id']}. Expected format: 'trajectory/<name>'. Skipping frame."
                )
                continue

            trajectory_name = event["id"].split("/")[1]
            pose_data = event["value"].to_numpy()
            self.log_pose(pose_data, frame_nr, trajectory_name)
            frame_nr += 1


if __name__ == "__main__":
    node = RerunPoseTrajectoryNode(
        dashboard_name=os.getenv("DASHBOARD_NAME", "pose_trajectory"),
        recording_id=os.getenv("RECORDING_ID", None),
    )
    node.run()

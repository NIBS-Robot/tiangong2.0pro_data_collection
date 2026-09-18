"""
Author: Zhexin Sheng
Date: 2025-02-07 15:11:19
Description: Convert replay buffer dataset to LeRobot dataset format.
"""

# import os
import numpy as np
import torch
import click
# import zarr
# from pathlib import Path
from tqdm import tqdm
from robot_learning.dataset.umi_utils.replay_buffer import ReplayBuffer
from robot_learning.dataset.lerobot_dataset import LeRobotDataset
from robot_common.utils.transform_util import Transform


def convert_rotation(rot_axis_angle):
    """Convert axis-angle rotation to rotation 6d."""
    # Convert to torch tensor if numpy
    if isinstance(rot_axis_angle, np.ndarray):
        rot_axis_angle = torch.from_numpy(rot_axis_angle)

    # Create Transform from axis-angle
    rot_matrix = Transform.axis_angle_to_matrix(rot_axis_angle)
    # Convert to 6d rotation
    rot_6d = Transform.matrix_to_rotation_6d(rot_matrix)
    return rot_6d


@click.command()
@click.argument("input_zarr", type=str)
@click.argument("output_dir", type=str)
@click.option(
    "--repo_id", type=str, required=True, help="Repository ID for the output dataset"
)
@click.option("--fps", type=int, default=10, help="FPS of the dataset")
def main(input_zarr, output_dir, repo_id, fps):
    """Convert replay buffer zarr dataset to LeRobot dataset format.

    Args:
        input_zarr: Path to input zarr dataset
        output_dir: Path to output directory
        repo_id: Repository ID for the output dataset
        fps: FPS of the dataset
    """
    # Load replay buffer
    replay_buffer = ReplayBuffer.copy_from_path(input_zarr)

    # Get dataset info
    n_episodes = len(replay_buffer.episode_ends)
    episode_ends = replay_buffer.episode_ends
    episode_starts = [0] + episode_ends[:-1].tolist()

    # Create feature dict
    features = {
        "index": {
            "shape": [1],
            "dtype": "int64",
        },
        "episode_index": {
            "shape": [1],
            "dtype": "int64",
        },
        "task_index": {
            "shape": [1],
            "dtype": "int64",
        },
        "frame_index": {
            "shape": [1],
            "dtype": "int64",
        },
        "timestamp": {
            "shape": [1],
            "dtype": "float32",
        },
        # State observations
        "observation_state_eef_pos": {
            "shape": [3],
            "dtype": "float32",
        },
        "observation_state_eef_rot": {
            "shape": [6],  # Using rotation 6d
            "dtype": "float32",
            "rep": "rotation_6d",
        },
        "observation_state_gripper_width": {
            "shape": [1],
            "dtype": "float32",
        },
        # Action - same as state but for next timestep
        "action_pos": {
            "shape": [3],
            "dtype": "float32",
        },
        "action_rot": {
            "shape": [6],  # Using rotation 6d
            "dtype": "float32",
            "rep": "rotation_6d",
        },
        "action_gripper": {
            "shape": [1],
            "dtype": "float32",
        },
    }

    # Add camera features
    n_cameras = len([k for k in replay_buffer.data.keys() if k.startswith("camera")])
    for i in range(n_cameras):
        features[f"observation_images_camera{i}"] = {
            "shape": list(replay_buffer.data[f"camera{i}_rgb"].shape[1:]),
            "dtype": "video",
        }

    # Create LeRobot dataset
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=output_dir,
        features=features,
        use_videos=True,
        robot_type="ur5e",  # This can be changed based on your robot
    )

    # Convert data episode by episode
    for ep_idx in tqdm(range(n_episodes), desc="Converting episodes"):
        start_idx = episode_starts[ep_idx]
        end_idx = episode_ends[ep_idx]

        # Create episode buffer
        dataset.episode_buffer = dataset.create_episode_buffer(ep_idx)

        # Convert each frame
        for frame_idx in range(start_idx, end_idx):
            # Get robot state
            eef_pos = replay_buffer.data["robot0_eef_pos"][frame_idx]
            eef_rot_axis_angle = replay_buffer.data["robot0_eef_rot_axis_angle"][
                frame_idx
            ]
            gripper_width = replay_buffer.data["robot0_gripper_width"][frame_idx]

            # Convert rotation to 6d
            eef_rot_6d = convert_rotation(eef_rot_axis_angle)

            # Get next state as action (except for last frame)
            if frame_idx < end_idx - 1:
                action_pos = replay_buffer.data["robot0_eef_pos"][frame_idx + 1]
                action_rot_axis_angle = replay_buffer.data["robot0_eef_rot_axis_angle"][
                    frame_idx + 1
                ]
                action_gripper = replay_buffer.data["robot0_gripper_width"][
                    frame_idx + 1
                ]
                action_rot_6d = convert_rotation(action_rot_axis_angle)
            else:
                # For last frame, use same state as action
                action_pos = eef_pos
                action_rot_6d = eef_rot_6d
                action_gripper = gripper_width

            # Create frame dict
            frame = {
                "timestamp": frame_idx / fps,
                "observation_state_eef_pos": torch.from_numpy(eef_pos),
                "observation_state_eef_rot": eef_rot_6d,
                "observation_state_gripper_width": torch.from_numpy(gripper_width),
                "action_pos": torch.from_numpy(action_pos),
                "action_rot": action_rot_6d,
                "action_gripper": torch.from_numpy(action_gripper),
            }

            # Add images
            for i in range(n_cameras):
                frame[f"observation_images_camera{i}"] = torch.from_numpy(
                    replay_buffer.data[f"camera{i}_rgb"][frame_idx]
                )

            # Add frame to episode buffer
            dataset.add_frame(frame)

        # Save episode
        dataset.save_episode(
            task="demo",  # You can change this based on your needs
            encode_videos=True,
            additional_metadata={
                "demo_start_pose": replay_buffer.data["robot0_demo_start_pose"][
                    start_idx
                ].tolist(),
                "demo_end_pose": replay_buffer.data["robot0_demo_end_pose"][
                    start_idx
                ].tolist(),
            },
        )

    # Consolidate dataset
    dataset.consolidate(run_compute_stats=True)
    print(f"Dataset converted and saved to {output_dir}")


if __name__ == "__main__":
    main()

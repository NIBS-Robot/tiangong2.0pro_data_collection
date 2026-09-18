"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-26 15:28:21
FilePath: /code/policy_learning_pipline/robot_learning/dataset/test/add_frame_memory_test.py
Description:
Test memory usage when adding frames to LeRobotDataset with 3 cameras x 1024 frames
"""

import os
import time
import argparse
import numpy as np
import psutil

# import torch
from pathlib import Path
import matplotlib.pyplot as plt
import shutil
import logging

# import pyarrow as pa
from typing import List

from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import (
    MultiDataRingBuffer,
)
from robot_common.utils.transform_util import Transform

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)


def get_process_memory():
    """Get current process memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def create_buffer_features(image_shape: tuple = (480, 640, 3)):
    """Create features dict for the observation buffer"""
    features = {
        # Group all observations under 'obs' prefix
        "observation_camera_0": {"shape": image_shape, "dtype": "image", "hz": 30},
        "observation_camera_1": {"shape": image_shape, "dtype": "image", "hz": 30},
        "observation_camera_2": {"shape": image_shape, "dtype": "image", "hz": 30},
        "observation_robot_state": {"shape": (7,), "dtype": "float32", "hz": 30},
        "action": {"shape": (7,), "dtype": "float32", "hz": 30},
    }
    return features


def create_dataset_features(image_shape: tuple = (480, 640, 3)):
    """Create features dict for the dataset"""
    features = {
        "observation_camera_0": {
            "shape": image_shape,
            "dtype": "image",
        },  # Keep as "image" for dataset
        "observation_camera_1": {"shape": image_shape, "dtype": "image"},
        "observation_camera_2": {"shape": image_shape, "dtype": "image"},
        "observation_robot_state": {"shape": (10,), "dtype": "float32"},
        "action": {"shape": (10,), "dtype": "float32"},
    }
    return features


def plot_memory_usage(memory_usage: List[float], save_path: str):
    """Plot memory usage over time"""
    plt.figure(figsize=(10, 6))
    plt.plot(memory_usage)
    plt.title("Memory Usage Over Time")
    plt.xlabel("Frame Number")
    plt.ylabel("Memory Usage (MB)")
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()


def create_frame(image_shape: tuple = (480, 640, 3)):
    """Create a frame with random data"""
    frame = {
        "camera_0": np.random.randint(0, 255, image_shape, dtype=np.uint8),
        "camera_1": np.random.randint(0, 255, image_shape, dtype=np.uint8),
        "camera_2": np.random.randint(0, 255, image_shape, dtype=np.uint8),
        "robot_state": np.random.randn(10).astype(
            np.float32
        ),  # pos(3) + rot6d(6) + gripper(1)
        "action": np.random.randn(10).astype(
            np.float32
        ),  # pos(3) + rot6d(6) + gripper(1)
    }
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames_per_episode", type=int, default=1024)
    parser.add_argument("--num_episodes", type=int, default=25)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--image_shape", type=tuple, default=(480, 640, 3))
    parser.add_argument("--keep_data", action="store_true")
    args = parser.parse_args()

    # Define test directory
    test_dir = Path(__file__).parent / "memory_test_data"
    if test_dir.exists():
        shutil.rmtree(test_dir)
    logging.info(f"Test directory will be: {test_dir}")

    # Create buffer and dataset features
    buffer_features = create_buffer_features(args.image_shape)
    dataset_features = create_dataset_features(args.image_shape)

    # Initialize buffer
    shared_obs_buffer = MultiDataRingBuffer(
        feature=buffer_features,
        obs_step=1,
        sample_fps=args.fps,
        redundency_step=2,
        buffer_action=True,
        data_retrival_latency=0.001,
        flatten_data=True,
    )
    # print(shared_obs_buffer.obs_buffers)
    dataset = None
    memory_usage = []

    try:
        # Create dataset
        dataset = LeRobotDatasetManager.create(
            repo_id="memory_test",
            fps=args.fps,
            root=str(test_dir),
            features=dataset_features,
            use_videos=True,
            robot_type="xarm",
            image_writer_threads=8,
        )

        initial_memory = get_process_memory()
        logging.info(f"Initial memory usage: {initial_memory:.2f} MB")
        logging.info("\nStarting data collection simulation:")
        logging.info(f"- Frames per episode: {args.frames_per_episode}")
        logging.info(f"- Number of episodes: {args.num_episodes}")
        logging.info(f"- Total frames: {args.frames_per_episode * args.num_episodes}")
        logging.info(f"- FPS: {args.fps}")
        logging.info(f"- Image shape: {args.image_shape}")

        total_start_time = time.time()

        for episode in range(args.num_episodes):
            episode_start_memory = get_process_memory()
            logging.info(f"\nStarting episode {episode}")
            logging.info(f"Memory at episode start: {episode_start_memory:.2f} MB")

            start_time = time.time()
            last_log_time = start_time
            frames_since_last_log = 0

            for frame_idx in range(args.frames_per_episode):
                # Add random data to buffer
                for key in [
                    "observation_camera_0",
                    "observation_camera_1",
                    "observation_camera_2",
                    "observation_robot_state",
                ]:
                    if key.startswith("observation_camera"):
                        value = np.random.randint(
                            0, 255, size=np.prod(args.image_shape), dtype=np.uint8
                        )
                    else:  # robot_state
                        value = np.random.randn(7).astype(np.float32)
                    shared_obs_buffer.put(key=key, value=value)

                # Add action separately
                value = np.random.randn(7).astype(np.float32)
                shared_obs_buffer.put(key="action", value=value)

                # Get frame from buffer and convert rotations
                frame = shared_obs_buffer.get_last()
                for key in ["observation_robot_state", "action"]:
                    gripper = frame[key][..., 6:]
                    pose_converted = Transform.convert(
                        frame[key][..., :6],
                        from_rep="euler",
                        to_rep="rotation_6d",
                        seq="ZYX",
                        degrees=False,
                        euler_in_rpy=True,
                    )
                    frame[key] = np.concatenate([pose_converted, gripper], axis=-1)

                # Add frame to dataset
                dataset.add_frame(frame)
                frames_since_last_log += 1

                # Log every second
                current_time = time.time()
                if current_time - last_log_time >= 1.0:
                    current_memory = get_process_memory()
                    memory_usage.append(current_memory)
                    actual_fps = frames_since_last_log / (current_time - last_log_time)
                    logging.info(
                        f"Episode {episode}, Frame {frame_idx}/{args.frames_per_episode}, "
                        f"Memory: {current_memory:.2f} MB, "
                        f"Delta: {current_memory - episode_start_memory:.2f} MB, "
                        f"Actual FPS: {actual_fps:.1f}"
                    )
                    last_log_time = current_time
                    frames_since_last_log = 0

            # Save episode
            logging.info(f"\nSaving episode {episode}...")
            save_start_memory = get_process_memory()
            dataset.save_episode(
                task="test_task",
                encode_videos=False,
                additional_metadata={"task_status": "success"},
            )

            save_end_memory = get_process_memory()
            episode_time = time.time() - start_time
            logging.info(f"Episode {episode} completed in {episode_time:.2f} seconds")
            logging.info(f"Memory after save: {save_end_memory:.2f} MB")
            logging.info(
                f"Save operation memory delta: {save_end_memory - save_start_memory:.2f} MB"
            )

        # Final statistics
        total_time = time.time() - total_start_time
        average_fps = (args.frames_per_episode * args.num_episodes) / total_time
        logging.info("\nTest completed:")
        logging.info(f"Total time: {total_time:.2f} seconds")
        logging.info(f"Average FPS: {average_fps:.1f}")
        logging.info(f"Initial memory: {initial_memory:.2f} MB")
        logging.info(f"Final memory: {get_process_memory():.2f} MB")
        logging.info(f"Peak memory: {max(memory_usage):.2f} MB")

    finally:
        # Clean up
        if dataset is not None:
            dataset.stop_image_writer()

        # Plot memory usage
        if memory_usage:
            plot_path = test_dir / "memory_usage.png"
            plot_memory_usage(memory_usage, plot_path)
            if plot_path.exists():
                shutil.copy2(plot_path, "./memory_usage.png")
                logging.info("Memory usage plot copied to current directory")

        if not args.keep_data:
            shutil.rmtree(test_dir)
            logging.info(f"Cleaned up test directory: {test_dir}")
        else:
            logging.info(f"Test data kept at: {test_dir}")


if __name__ == "__main__":
    main()

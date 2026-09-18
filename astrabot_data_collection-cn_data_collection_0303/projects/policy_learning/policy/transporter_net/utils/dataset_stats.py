"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-23 23:22:11
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-24 00:12:44
FilePath: /code/projects/robot_learning/robot_learning/policy/transporter_net/utils/dataset_stats.py
Description: Compute dataset statistics for normalization.
"""

import numpy as np
import cv2
import os
from tqdm import tqdm


def compute_dataset_stats(dataset, bounds):
    """
    Compute mean and std for color and depth data from transporter dataset.

    Args:
        dataset: Dataset object from transporter_net_dataset

    Returns:
        dict with color_mean, color_std, depth_mean, depth_std
    """
    print("Computing statistics from Dataset object...")

    color_values = []
    depth_values = []

    total_episodes = dataset.n_episodes
    print(f"Computing statistics from {total_episodes} episodes...")

    for episode_idx in tqdm(range(total_episodes), desc="Processing episodes"):
        episode = dataset.load_original(episode_idx)
        for step_idx in range(len(episode)):
            try:
                episode, _ = dataset.load_original(episode_idx)
                obs, action, reward, info = episode[0]

                if "color" in obs and "depth" in obs:
                    color_img = obs["color"]
                    depth_img = obs["depth"]
                    depth_img = (depth_img / 255.0) * (
                        bounds[2, 1] - bounds[2, 0]
                    ) + bounds[2, 0]

                    if isinstance(color_img, list):
                        # Multiple camera views
                        for c_img, d_img in zip(color_img, depth_img):
                            if c_img is not None and d_img is not None:
                                color_data = np.array(c_img).astype(np.float32) / 255.0
                                depth_data = np.array(d_img).astype(np.float32)
                                color_values.append(color_data.flatten())
                                depth_values.append(depth_data.flatten())
                    else:
                        # Single camera view
                        if color_img is not None and depth_img is not None:
                            color_data = np.array(color_img).astype(np.float32) / 255.0
                            depth_data = np.array(depth_img).astype(np.float32)
                            color_values.append(color_data.flatten())
                            depth_values.append(depth_data.flatten())
            except Exception as e:
                print(f"Error processing episode {episode_idx}, step {step_idx}: {e}")
                continue

    # Check if we have valid data
    if not color_values or not depth_values:
        print("No valid data found for statistics computation!")
        return None

    # Concatenate all values
    print("Computing final statistics...")
    all_color_values = np.concatenate(color_values)
    all_depth_values = np.concatenate(depth_values)

    # Compute statistics
    color_mean = np.mean(all_color_values)
    color_std = np.std(all_color_values)
    depth_mean = np.mean(all_depth_values)
    depth_std = np.std(all_depth_values)

    stats = {
        "color_mean": color_mean,
        "color_std": color_std,
        "depth_mean": depth_mean,
        "depth_std": depth_std,
    }

    print(f"Dataset Statistics:")
    print(f"Color - Mean: {color_mean:.8f}, Std: {color_std:.8f}")
    print(f"Depth - Mean: {depth_mean:.8f}, Std: {depth_std:.8f}")
    print(f"Computed from {len(color_values)} samples")
    print(f"Total color pixels: {len(all_color_values)}")
    print(f"Total depth pixels: {len(all_depth_values)}")

    return stats


def save_stats(stats, filepath):
    """Save computed statistics to a file."""
    np.save(filepath, stats)
    print(f"Statistics saved to: {filepath}")


def load_stats(filepath):
    """Load statistics from a file."""
    stats = np.load(filepath, allow_pickle=True).item()
    return stats


# Example usage functions:


def compute_from_image_folder(
    folder_path, color_pattern="*rgb*.png", depth_pattern="*depth*.png"
):
    """
    Compute stats from a folder of images.

    Args:
        folder_path: Path to folder containing images
        color_pattern: Glob pattern for color images
        depth_pattern: Glob pattern for depth images
    """
    import glob

    color_files = glob.glob(os.path.join(folder_path, color_pattern))
    depth_files = glob.glob(os.path.join(folder_path, depth_pattern))

    color_values = []
    depth_values = []

    print(
        f"Processing {len(color_files)} color images and {len(depth_files)} depth images..."
    )

    for color_file in tqdm(color_files):
        color_img = cv2.imread(color_file)
        if color_img is not None:
            color_data = color_img.astype(np.float32) / 255.0
            color_values.append(color_data.flatten())

    for depth_file in tqdm(depth_files):
        depth_img = cv2.imread(depth_file, cv2.IMREAD_UNCHANGED)
        if depth_img is not None:
            depth_data = depth_img.astype(np.float32)
            depth_values.append(depth_data.flatten())

    if color_values and depth_values:
        all_color_values = np.concatenate(color_values)
        all_depth_values = np.concatenate(depth_values)

        stats = {
            "color_mean": np.mean(all_color_values),
            "color_std": np.std(all_color_values),
            "depth_mean": np.mean(all_depth_values),
            "depth_std": np.std(all_depth_values),
        }

        print(f"Dataset Statistics:")
        print(f"Color - Mean: {stats['color_mean']:.8f}, Std: {stats['color_std']:.8f}")
        print(f"Depth - Mean: {stats['depth_mean']:.8f}, Std: {stats['depth_std']:.8f}")

        return stats
    else:
        print("No valid images found!")
        return None


if __name__ == "__main__":
    # Example usage - modify based on your dataset structure

    # Option 1: From image folder
    # stats = compute_from_image_folder("/path/to/your/dataset")

    # Option 2: From file paths list
    # image_paths = [...]  # List of your image file paths
    # stats = compute_dataset_stats(image_paths, is_data_loader=False)

    # Option 3: From PyTorch DataLoader
    # data_loader = ...  # Your PyTorch DataLoader
    # stats = compute_dataset_stats(data_loader, is_data_loader=True)

    # Save the computed statistics
    # save_stats(stats, "dataset_stats.npy")

    pass

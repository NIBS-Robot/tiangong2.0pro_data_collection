'''
Author: Zhexin Shen
Date: 2025-02-12 13:04:12
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-21 18:12:38
FilePath: /code/policy_learning_pipline/robot_learning/dataset/script/dataset_termination_labeling.py
Description: 
'''
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from pathlib import Path
import numpy as np
from datetime import datetime
import shutil
from tqdm import tqdm
import json


def generate_termination_mask(breakpoints: list[int], num_frames: int):
    """
    Generate termination mask based on breakpoints, with values corresponding to subtasks.
    
    Args:
        breakpoints: List of frame indices where subtasks change
        num_frames: Total number of frames in episode
    """
    mask = np.zeros(num_frames)
    
    # Add end index to make iteration easier
    all_points = [0] + breakpoints + [num_frames]
    
    # Label each segment with increasing termination values
    for i in range(len(all_points) - 1):
        start_idx = all_points[i]
        end_idx = all_points[i + 1]
        mask[start_idx:end_idx] = i
        
    return mask


def backup_dataset(dataset: Path):
    """Create a backup of the dataset before modifying it"""
    backup_path = dataset.parent / f"{dataset.name}_bkp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copytree(dataset, backup_path)
    print(f"Created backup at: {backup_path}")


def main(path: Path, visualize: bool = False, use_input: bool = False, fixed_offset: int = 0):
    # Initialize the dataset
    dataset_path = path
    
    # Load episode information from jsonl file
    episodes_file = dataset_path / "meta" / "episodes.jsonl"
    episodes = []
    with open(episodes_file, 'r') as f:
        for line in f:
            episodes.append(json.loads(line))
    
    # Initialize dataset manager
    dataset = LeRobotDatasetManager(
        repo_id="bean_4_labeling_test",
        root=dataset_path,
        tolerance_s=1e-4,
        debug_sampling=True,
        video_backend="pyav",
        local_files_only=True
    )
    
    for ep_idx in tqdm(range(dataset.num_episodes)):
        # Get episode data from parquet
        start_idx = dataset.episode_data_index['from'][ep_idx].item()
        end_idx = dataset.episode_data_index['to'][ep_idx].item()
        episode_length = end_idx - start_idx
        
        # Get breakpoints from episodes.jsonl
        episode_info = episodes[ep_idx]
        breakpoints = episode_info["breakpoints"]
        #tasks = episode_info["tasks"][0].split(",")  # Split tasks string into list
        
        # Generate termination mask
        mask = generate_termination_mask(breakpoints, episode_length)
        
        # Add termination field to episode
        dataset.add_field_to_episode_parquet(
            ep_idx,
            field_name="termination",
            field_data=mask
        )
    
    # Update the info
    dataset.meta.features["termination"] = {
        "dtype": "int64",
        "shape": (1,),
        "names": None
    }
    dataset.meta.save_info()
    print("Info updated")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    args = parser.parse_args()
    main(args.path)


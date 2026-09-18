"""
Simple script to create a subset of a LeRobot dataset using create_dataset_f_index
"""

import argparse
from pathlib import Path
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True,
                      help='Path to the LeRobot dataset')
    parser.add_argument('--indices', type=int, nargs='+', required=True,
                      help='List of episode indices to include in subset')
    return parser.parse_args()

def main():
    args = parse_args()
    dataset_path = Path(args.dataset_path)
    
    # Load original dataset
    dataset = LeRobotDatasetManager(
        repo_id=dataset_path.name,
        root=dataset_path,
        local_files_only=True
    )
    
    # Create subset using specified indices
    subset = dataset.create_dataset_f_index(args.indices, saved=True)
    
    print(f"Created subset dataset at: {subset.root}")
    print(f"Original episodes: {dataset.meta.total_episodes}")
    print(f"Subset episodes: {subset.meta.total_episodes}")

if __name__ == "__main__":
    main()

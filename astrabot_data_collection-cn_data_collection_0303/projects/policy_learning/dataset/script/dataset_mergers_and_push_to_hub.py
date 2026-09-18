'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-12 11:46:07
FilePath: /code/policy_learning_pipline/robot_learning/dataset/script/dataset_mergers.py
Description: Script to merge all datasets under a specified folder into one dataset
'''

import argparse
from pathlib import Path
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from pycsghub.repository import Repository


def merge_datasets_in_dir(base_folder: Path, target_repo_id: str):
    """
    Merge all datasets found in the base folder into a single dataset
    
    Args:
        base_folder (Path): Path to folder containing all datasets
        target_repo_id (str): Repository ID for the merged dataset
    """
    # Get all subdirectories that could be datasets
    dataset_dirs = [d for d in base_folder.iterdir() if d.is_dir()]
    
    if len(dataset_dirs) < 2:
        raise ValueError(f"Found fewer than 2 datasets in {base_folder}. Need at least 2 datasets to merge.")

    print(f"Found {len(dataset_dirs)} potential dataset directories")
    
    # Initialize the first dataset as our base dataset
    base_dataset = LeRobotDatasetManager(
        repo_id=target_repo_id,
        root=dataset_dirs[0],
        tolerance_s=1e-4,
        debug_sampling=True,
        video_backend="pyav",
        local_files_only=True
    )
    

    path = dataset_dirs[0]
    print(f"\nUsing {dataset_dirs[0]} as base dataset")
    print(f"Initial episodes: {base_dataset.meta.total_episodes}")
    print(f"Initial frames: {base_dataset.meta.total_frames}")
    print(f"Initial tasks: {len(base_dataset.meta.tasks)}")
    
    # Merge each remaining dataset
    for dataset_dir in dataset_dirs[1:]:
        print(f"\nMerging dataset from {dataset_dir}")
        
        try:
            # Initialize the dataset to merge
            merge_dataset = LeRobotDatasetManager(
                repo_id=f"{target_repo_id}_{dataset_dir.name}",
                root=dataset_dir,
                tolerance_s=1e-4,
                debug_sampling=True,
                video_backend="pyav",
                local_files_only=True
            )
            
            print(f"Dataset episodes: {merge_dataset.meta.total_episodes}")
            print(f"Dataset frames: {merge_dataset.meta.total_frames}")
            print(f"Dataset tasks: {len(merge_dataset.meta.tasks)}")
            
            # Perform the merge
            base_dataset.merge_lerobot_datasets(merge_dataset)
            
            print("Merge successful")
            print(f"Current total episodes: {base_dataset.meta.total_episodes}")
            print(f"Current total frames: {base_dataset.meta.total_frames}")
            print(f"Current total tasks: {len(base_dataset.meta.tasks)}")
            
        except Exception as e:
            print(f"Error merging dataset {dataset_dir}: {str(e)}")
            continue
    
    print("\nMerge complete!")
    print(f"Final episodes: {base_dataset.meta.total_episodes}")
    print(f"Final frames: {base_dataset.meta.total_frames}")
    print(f"Final tasks: {len(base_dataset.meta.tasks)}")
    
    return path


def merge_list_of_datasets(dataset_dirs: list[str | Path], target_repo_id: str):
    """
    Merge all datasets found in the base folder into a single dataset
    
    Args:
        base_folder (Path): Path to folder containing all datasets
        target_repo_id (str): Repository ID for the merged dataset
    """
    # Get all subdirectories that could be datasets
    
    if len(dataset_dirs) < 2:
        raise ValueError("Only one dataset provided. Need at least 2 datasets to merge.")

    print(f"Found {len(dataset_dirs)} datasets to merge")
    
    # Initialize the first dataset as our base dataset
    base_dataset = LeRobotDatasetManager(
        repo_id=target_repo_id,
        root=dataset_dirs[0],
        tolerance_s=1e-4,
        debug_sampling=True,
        video_backend="pyav",
        local_files_only=True
    )
    
    # print(f"\nUsing {dataset_dirs[0]} as base dataset")
    # print(f"Initial episodes: {base_dataset.meta.total_episodes}")
    # print(f"Initial frames: {base_dataset.meta.total_frames}")
    # print(f"Initial tasks: {len(base_dataset.meta.tasks)}")
    
    # Merge each remaining dataset
    for dataset_dir in dataset_dirs[1:]:
        print(f"\nMerging dataset from {dataset_dir}")
        
        try:
            # Initialize the dataset to merge
            merge_dataset = LeRobotDatasetManager(
                repo_id=f"{target_repo_id}_{dataset_dir.name}",
                root=dataset_dir,
                tolerance_s=1e-4,
                debug_sampling=True,
                video_backend="pyav",
                local_files_only=True
            )
            
            print(f"Dataset episodes to merge: {merge_dataset.meta.total_episodes}")
            print(f"Dataset frames to merge: {merge_dataset.meta.total_frames}")
            print(f"Dataset tasks to merge: {len(merge_dataset.meta.tasks)}")
            
            # Perform the merge
            base_dataset.merge_lerobot_datasets(merge_dataset)
            
            print("Merge successful")
            print(f"Current total episodes: {base_dataset.meta.total_episodes}")
            print(f"Current total frames: {base_dataset.meta.total_frames}")
            print(f"Current total tasks: {len(base_dataset.meta.tasks)}")
            
        except Exception as e:
            print(f"Error merging dataset {dataset_dir}: {str(e)}")
            continue
    
    print("\nMerge complete!")
    print(f"Final episodes: {base_dataset.meta.total_episodes}")
    print(f"Final frames: {base_dataset.meta.total_frames}")
    print(f"Final tasks: {len(base_dataset.meta.tasks)}")


def main():
    parser = argparse.ArgumentParser(description='Merge multiple LeRobot datasets into one')
    parser.add_argument('--base_folder', type=str, help='Path to folder containing all datasets to merge')
    parser.add_argument("--repo_id", type=str, default="astrabot/dataset1")

    args = parser.parse_args()
    base_folder = Path(args.base_folder)
    
    if not base_folder.exists():
        raise ValueError(f"Base folder {base_folder} does not exist")
    
    upload_path = merge_datasets_in_dir(base_folder, args.repo_id)

    # token = "your access token"
    token = "504f5c535db34fbdbdeab6503014c1b4"
    endpoint = "http://csghub.astrabot.com:8080"
    repo_type = "dataset"
    user_name = "shared"

    r = Repository(
        repo_id=args.repo_id,
        upload_path=upload_path,
        user_name=user_name,
        token=token,
        repo_type=repo_type,
        endpoint=endpoint,
    )

    print(f"Uploading dataset to {args.repo_id} at {upload_path}")    

    r.upload()


if __name__ == '__main__':
    main()

# if __name__ == '__main__':
#     merge_list_of_datasets(
#         dataset_dirs=[
#             Path("/scratch/hsy/code/policy_learning_pipline/data/xarm_dual/poursweep_1250"),
#             Path("/scratch/hsy/code/policy_learning_pipline/data/xarm_dual/pour_1000_new")
#         ],
#         target_repo_id="dataset/xarm_dual_pour_sweep"
#     )
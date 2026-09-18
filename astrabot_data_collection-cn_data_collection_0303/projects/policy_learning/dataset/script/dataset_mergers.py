'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-12 11:46:07
FilePath: /code/policy_learning_pipline/robot_learning/dataset/script/dataset_mergers.py
Description: Script to merge all datasets under a specified folder into one dataset
'''

import argparse
from pathlib import Path
from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager


def merge_datasets_in_dir(base_folder: Path, target_repo_id: str):
    """
    Merge all datasets found in the base folder into a single dataset.
    The dataset with the maximum number of features will be used as the base dataset.
    
    Args:
        base_folder (Path): Path to folder containing all datasets
        target_repo_id (str): Repository ID for the merged dataset
    """
    # Get all subdirectories that could be datasets
    dataset_dirs = [d for d in base_folder.iterdir() if d.is_dir()]
    
    if len(dataset_dirs) < 2:
        raise ValueError(f"Found fewer than 2 datasets in {base_folder}. Need at least 2 datasets to merge.")

    print(f"Found {len(dataset_dirs)} potential dataset directories")
    
    # First, initialize all datasets to find the one with max features
    datasets = []
    feature_counts = []
    for dataset_dir in dataset_dirs:
        dataset = LeRobotDatasetManager(
            repo_id=f"{target_repo_id}_{dataset_dir.name}",
            root=dataset_dir,
            tolerance_s=1e-4,
            debug_sampling=True,
            video_backend="pyav",
            local_files_only=True
        )
        datasets.append(dataset)
        feature_counts.append(len(dataset.meta.info["features"]))
    
    # Find the dataset with maximum features
    max_features_idx = feature_counts.index(max(feature_counts))
    base_dataset = datasets[max_features_idx]
    
    print(f"\nUsing {dataset_dirs[max_features_idx]} as base dataset (has maximum {feature_counts[max_features_idx]} features)")
    print(f"Initial episodes: {base_dataset.meta.total_episodes}")
    print(f"Initial frames: {base_dataset.meta.total_frames}")
    print(f"Initial tasks: {len(base_dataset.meta.tasks)}")
    
    # Merge each remaining dataset
    for idx, merge_dataset in enumerate(datasets):
        if idx == max_features_idx:  # Skip the base dataset
            continue
            
        print(f"\nMerging dataset from {dataset_dirs[idx]}")
        #try:
        print(f"Dataset episodes to merge: {merge_dataset.meta.total_episodes}")
        print(f"Dataset frames to merge: {merge_dataset.meta.total_frames}")
        print(f"Dataset tasks to merge: {len(merge_dataset.meta.tasks)}")
        print(f"Dataset features: {len(merge_dataset.meta.info['features'])}")
        
        # Perform the merge
        base_dataset.merge_lerobot_datasets(merge_dataset)
        
        print("Merge successful")
        print(f"Current total episodes: {base_dataset.meta.total_episodes}")
        print(f"Current total frames: {base_dataset.meta.total_frames}")
        print(f"Current total tasks: {len(base_dataset.meta.tasks)}")
            
        # except Exception as e:
        #     print(f"Error merging dataset {dataset_dirs[idx]}: {str(e)}")
        #     continue
    
    print("\nMerge complete!")
    print(f"Final episodes: {base_dataset.meta.total_episodes}")
    print(f"Final frames: {base_dataset.meta.total_frames}")
    print(f"Final tasks: {len(base_dataset.meta.tasks)}")
    print(f"Final features: {len(base_dataset.meta.info['features'])}")


def merge_list_of_datasets(dataset_dirs: list[str | Path], target_repo_id: str):
    """
    Merge all datasets found in the base folder into a single dataset.
    The dataset with the maximum number of features will be used as the base dataset.
    
    Args:
        dataset_dirs (list[str | Path]): List of paths to datasets
        target_repo_id (str): Repository ID for the merged dataset
    """
    if len(dataset_dirs) < 2:
        raise ValueError("Only one dataset provided. Need at least 2 datasets to merge.")

    print(f"Found {len(dataset_dirs)} datasets to merge")
    
    # First, initialize all datasets to find the one with max features
    datasets = []
    feature_counts = []
    for dataset_dir in dataset_dirs:
        dataset = LeRobotDatasetManager(
            repo_id=f"{target_repo_id}_{Path(dataset_dir).name}",
            root=dataset_dir,
            tolerance_s=1e-4,
            debug_sampling=True,
            video_backend="pyav",
            local_files_only=True
        )
        datasets.append(dataset)
        feature_counts.append(len(dataset.meta.info["features"]))
    
    # Find the dataset with maximum features
    max_features_idx = feature_counts.index(max(feature_counts))
    base_dataset = datasets[max_features_idx]
    
    print(f"\nUsing {dataset_dirs[max_features_idx]} as base dataset (has maximum {feature_counts[max_features_idx]} features)")
    print(f"Initial episodes: {base_dataset.meta.total_episodes}")
    print(f"Initial frames: {base_dataset.meta.total_frames}")
    print(f"Initial tasks: {len(base_dataset.meta.tasks)}")
    
    # Merge each remaining dataset
    for idx, merge_dataset in enumerate(datasets):
        if idx == max_features_idx:  # Skip the base dataset
            continue
            
        print(f"\nMerging dataset from {dataset_dirs[idx]}")
        try:
            print(f"Dataset episodes to merge: {merge_dataset.meta.total_episodes}")
            print(f"Dataset frames to merge: {merge_dataset.meta.total_frames}")
            print(f"Dataset tasks to merge: {len(merge_dataset.meta.tasks)}")
            print(f"Dataset features: {len(merge_dataset.meta.info['features'])}")
            
            # Perform the merge
            base_dataset.merge_lerobot_datasets(merge_dataset)
            
            print("Merge successful")
            print(f"Current total episodes: {base_dataset.meta.total_episodes}")
            print(f"Current total frames: {base_dataset.meta.total_frames}")
            print(f"Current total tasks: {len(base_dataset.meta.tasks)}")
            
        except Exception as e:
            print(f"Error merging dataset {dataset_dirs[idx]}: {str(e)}")
            continue
    
    print("\nMerge complete!")
    print(f"Final episodes: {base_dataset.meta.total_episodes}")
    print(f"Final frames: {base_dataset.meta.total_frames}")
    print(f"Final tasks: {len(base_dataset.meta.tasks)}")
    print(f"Final features: {len(base_dataset.meta.info['features'])}")


def main():
    parser = argparse.ArgumentParser(description='Merge multiple LeRobot datasets into one')
    parser.add_argument('base_folder', type=str, help='Path to folder containing all datasets to merge')
    parser.add_argument('target_repo_id', type=str, help='Repository ID for the merged dataset')
    
    args = parser.parse_args()
    base_folder = Path(args.base_folder)
    
    if not base_folder.exists():
        raise ValueError(f"Base folder {base_folder} does not exist")
    
    merge_datasets_in_dir(base_folder, args.target_repo_id)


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
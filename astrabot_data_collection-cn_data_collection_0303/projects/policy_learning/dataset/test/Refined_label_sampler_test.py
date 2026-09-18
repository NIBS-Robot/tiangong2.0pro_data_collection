'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-26 18:34:18
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-27 14:21:41
FilePath: /code/policy_learning_pipline/robot_learning/dataset/test/Refined_label_sampler_test.py
Description: Test for RefinedSamplerByRate class
'''

# import pytest
import argparse
from pathlib import Path
# import pyarrow.parquet as pq
from robot_learning.dataset.dataset_sampler import RefinedSamplerByRate
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
import datasets
from tqdm import tqdm
import time

def find_episode_index(dataset, frame_idx):
    """
    Find which episode a specific frame belongs to
    
    Args:
        dataset: The LeRobotDatasetManager instance
        frame_idx: Global frame index in the dataset
        
    Returns:
        The episode index and local frame index within that episode
    """
    for ep_idx in range(len(dataset.episode_data_index["from"])):
        if dataset.episode_data_index["from"][ep_idx] <= frame_idx < \
                dataset.episode_data_index["to"][ep_idx]:
            # Calculate the local frame index within the episode
            local_frame_idx = frame_idx - dataset.episode_data_index["from"][ep_idx]
            # If episodes is not None, this is an index into dataset.episodes
            if dataset.episodes is not None:
                return dataset.episodes[ep_idx], local_frame_idx
            return ep_idx, local_frame_idx
    return None, None  # Frame not found in any episode

def test_refined_sampler_rate():
    # Setup command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str, required=True, help='Path to dataset')
    args = parser.parse_args()

    # First inspect the parquet files
    dataset_path = Path(args.path)
    print("\nInspecting parquet files...")
    # if not inspect_parquet_schema(dataset_path):
    #     print("Warning: Inconsistent schemas found in parquet files")
    #     return

    # Initialize dataset
    print("\nInitializing dataset...")
    dataset = LeRobotDatasetManager(
        repo_id=dataset_path.name,  # Use directory name as repo_id
        root=dataset_path,
        local_files_only=True  # Ensure we only use local files
    )

    # Test rate = 1.0 (should only sample frames where refined = 1)
    print("\nRunning sampler with rate 1.0...")
    start_time = time.time()
    sampler_rate_1 = RefinedSamplerByRate(dataset, rate=1.0)
    indices_rate_1 = list(iter(sampler_rate_1))
    print(f"Sampling completed in {time.time() - start_time:.2f} seconds")
    print(f"Number of frames sampled with rate 1.0: {len(indices_rate_1)}")
    
    # Create a cache of episode data to avoid repeated loading
    print("\nVerifying frames with refined=1...")
    episode_data_cache = {}
    
    # Verify all sampled frames have refined = 1
    for idx in tqdm(indices_rate_1, desc="Verifying refined=1 frames"):
        ep_idx, local_frame_idx = find_episode_index(dataset, idx)
        
        # Use cached episode data if available, otherwise load it
        if ep_idx not in episode_data_cache:
            parquet_path = dataset.root / dataset.meta.get_data_file_path(ep_idx)
            episode_data_cache[ep_idx] = datasets.Dataset.from_parquet(str(parquet_path))
        
        episode_data = episode_data_cache[ep_idx]
        assert episode_data['refined'][local_frame_idx] == 1, f"Frame {idx} should have refined=1"

    # Test rate = 0.0 (should only sample frames where refined = 0)
    print("\nRunning sampler with rate 0.0...")
    start_time = time.time()
    sampler_rate_0 = RefinedSamplerByRate(dataset, rate=0.0)
    indices_rate_0 = list(iter(sampler_rate_0))
    print(f"Sampling completed in {time.time() - start_time:.2f} seconds")
    print(f"Number of frames sampled with rate 0.0: {len(indices_rate_0)}")
    
    # Clear cache to free memory if needed
    episode_data_cache.clear()
    
    # Verify all sampled frames have refined = 0
    print("\nVerifying frames with refined=0...")
    for idx in tqdm(indices_rate_0, desc="Verifying refined=0 frames"):
        ep_idx, local_frame_idx = find_episode_index(dataset, idx)
        
        # Use cached episode data if available, otherwise load it
        if ep_idx not in episode_data_cache:
            parquet_path = dataset.root / dataset.meta.get_data_file_path(ep_idx)
            episode_data_cache[ep_idx] = datasets.Dataset.from_parquet(str(parquet_path))
        
        episode_data = episode_data_cache[ep_idx]
        assert episode_data['refined'][local_frame_idx] == 0, f"Frame {idx} should have refined=0"

    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_refined_sampler_rate() 
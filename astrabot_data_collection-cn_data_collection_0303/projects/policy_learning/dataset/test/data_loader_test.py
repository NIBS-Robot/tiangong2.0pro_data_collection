'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-17 10:50:21
FilePath: /undefined/home/qtus-szx/code/policy_learning_pipline/robot_learning/dataset/test/data_loader_test.py
Description: 
python data_loader_test.py --root /path/to/your/dataset
'''
#import torch
#import tqdm
import argparse
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from robot_common.dataset.dataset_utils.compute_stats import compute_stats
import random

def test_compute_stats(dataset: LeRobotDatasetManager, index=None):
    if index is None:
        index = random.sample(range(dataset.meta.total_episodes), min(10, dataset.meta.total_episodes))
    
    # Create new subset dataset and assign it back
    subset_dataset = dataset.create_dataset_f_index(index, saved=True)
    
    # Compute stats on the subset dataset
    try:
        compute_stats(subset_dataset)
        print("Test stats computed")
        print("DataLoader test passed")
    except Exception as e:
        print(f"Error during stats computation: {str(e)}")
        raise
    return subset_dataset

def main():
    # Add argument parser
    parser = argparse.ArgumentParser(description='Test data loader with specified dataset root')
    parser.add_argument('--root', type=str, required=True,
                      help='Root path to the dataset')
    args = parser.parse_args()

    dataset = LeRobotDatasetManager(
        repo_id="coffee_test",
        root=args.root
    )
    
    # Get the subset dataset with computed stats
    subset_dataset = test_compute_stats(dataset)
    
    print("dataset info:")
    print(subset_dataset.meta.info)  # Now this will show the correct subset info
if __name__ == "__main__":
    main()
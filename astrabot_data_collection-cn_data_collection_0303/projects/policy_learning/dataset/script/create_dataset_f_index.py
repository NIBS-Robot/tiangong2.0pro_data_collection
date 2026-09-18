'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-14 19:11:40
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-18 12:54:14
FilePath: /undefined/home/qtus-szx/code/policy_learning_pipline/robot_learning/dataset/script/create_dataset_f_index.py
Description: Create a new dataset from selected episodes of an existing dataset
'''
import argparse
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
#from robot_common.dataset.dataset_utils.compute_stats import compute_stats

def parse_index_list(index_str):
    """Parse comma-separated or space-separated index string into list of integers"""
    if ',' in index_str:
        return [int(x.strip()) for x in index_str.split(',')]
    return [int(index_str)]

def main():
    parser = argparse.ArgumentParser(description='Create dataset from index')
    parser.add_argument('--repo_id', type=str, default='beijing_task1', help='Repository ID')
    parser.add_argument('--root', type=str, default='/home/qtus-szx/Data/Beijing_data/task1', help='Root path to dataset')
    parser.add_argument('--index', type=str, required=True, help='Indices of the dataset (comma-separated or space-separated)')
    parser.add_argument('--consolidate', action='store_true', help='Consolidate the new dataset')
    args = parser.parse_args()

    # Parse indices
    indices = []
    for index_str in args.index.split():
        indices.extend(parse_index_list(index_str))

    # Load original dataset
    dataset = LeRobotDatasetManager(repo_id=args.repo_id, root=args.root)
    
    # Create new dataset with selected indices
    new_dataset = dataset.create_dataset_f_index(indices, saved=True)
    print(f"Created new dataset with {len(indices)} episodes at: {new_dataset.root}")
    
    # Optionally consolidate the new dataset
    if args.consolidate:
        print("Consolidating new dataset...")
        new_dataset.consolidate(
            run_compute_stats=True,
            keep_image_files=False,
            ignore_video_stats=True
        )
        print("Dataset consolidated successfully")

if __name__ == '__main__':
    main()
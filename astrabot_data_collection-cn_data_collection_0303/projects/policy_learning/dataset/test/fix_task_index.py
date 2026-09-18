'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Description: 
Fix task_index values in parquet files where episode_num >= 2170
Changes task_index from 0 to 9 for all frames in affected episodes
'''

import argparse
from pathlib import Path
import numpy as np
from datasets import Dataset
import os
import glob
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description='Fix task_index values in parquet files')
    parser.add_argument('--root', type=str, required=True,
                      help='Path to the dataset directory')
    parser.add_argument('--dry_run', action='store_true',
                      help='Only print what would be changed without making changes')
    return parser.parse_args()

def get_episode_num_from_path(path):
    """Extract episode number from filename like episode_002170.parquet"""
    filename = os.path.basename(path)
    return int(filename.split('_')[1].split('.')[0])

def find_affected_episodes(dataset_path):
    """Find all episodes with episode_num >= 2170"""
    affected_files = []
    
    # Look for parquet files in all chunk directories
    chunk_dirs = sorted(glob.glob(str(dataset_path / "data" / "chunk-*")))
    
    for chunk_dir in chunk_dirs:
        parquet_files = glob.glob(os.path.join(chunk_dir, "episode_*.parquet"))
        for parquet_file in parquet_files:
            episode_num = get_episode_num_from_path(parquet_file)
            if episode_num >= 2170:
                affected_files.append(Path(parquet_file))
    
    return affected_files

def fix_task_index(parquet_path, dry_run=False):
    """Fix task_index from 0 to 9 for the given episode"""
    # Load parquet file
    dataset = Dataset.from_parquet(str(parquet_path))
    data_dict = dataset.to_dict()
    
    # Check if task_index exists
    if 'task_index' not in data_dict:
        print(f"Warning: task_index not found in {parquet_path}")
        return False
    
    # Get current task_index array
    task_index = data_dict['task_index']
    
    # Count zeros that need to be changed
    # Handle both list and numpy array cases
    if isinstance(task_index, list):
        zero_count = task_index.count(0)
    else:
        zero_count = np.sum(task_index == 0)
    
    if zero_count == 0:
        print(f"No changes needed for {parquet_path} (no zeros found)")
        return False
    
    print(f"File: {parquet_path} - Found {zero_count} frames with task_index=0")
    
    if dry_run:
        return True
    
    # Create a modified copy of the data
    modified_data = data_dict.copy()
    
    # Handle both list and numpy array cases
    if isinstance(task_index, list):
        modified_task_index = [9 if x == 0 else x for x in task_index]
    else:
        modified_task_index = task_index.copy()
        modified_task_index[modified_task_index == 0] = 9
        
    modified_data['task_index'] = modified_task_index
    
    # Create a new dataset with the modified data
    modified_dataset = Dataset.from_dict(modified_data)
    
    # Save back to parquet
    modified_dataset.to_parquet(str(parquet_path))
    print(f"Updated {parquet_path} - Changed {zero_count} frames from task_index=0 to task_index=9")
    
    return True

def main():
    args = parse_args()
    dataset_path = Path(args.root)
    
    print(f"Looking for episodes with number >= 2170 in {dataset_path}")
    affected_files = find_affected_episodes(dataset_path)
    
    if not affected_files:
        print("No affected episodes found!")
        return
    
    print(f"Found {len(affected_files)} affected episode files")
    
    if args.dry_run:
        print("DRY RUN MODE: No changes will be made")
    
    changed_count = 0
    for parquet_path in tqdm(affected_files, desc="Processing files"):
        if fix_task_index(parquet_path, args.dry_run):
            changed_count += 1
    
    if args.dry_run:
        print(f"DRY RUN: Would modify {changed_count} out of {len(affected_files)} files")
    else:
        print(f"Successfully modified {changed_count} out of {len(affected_files)} files")

if __name__ == "__main__":
    main() 
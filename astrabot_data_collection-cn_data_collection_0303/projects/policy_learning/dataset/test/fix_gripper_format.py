#!/usr/bin/env python3

import argparse
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
from datasets import Dataset
import glob
import os

def fix_gripper_format(file_path):
    """Fix gripper position format in a single parquet file."""
    print(f"Processing {file_path}")
    
    # Read the parquet file
    table = pq.read_table(str(file_path))
    data_dict = table.to_pydict()
    
    # Keys to fix
    gripper_keys = [
        'observation_states_gripper_position_left',
        'observation_states_gripper_position_right'
    ]
    
    modified = False
    for key in gripper_keys:
        if key in data_dict:
            values = data_dict[key]
            # Check if the format needs to be changed (if it's not already a list/array)
            if not isinstance(values[0], (list, np.ndarray)):
                print(f"  Converting {key} from shape ({len(values)},) to ({len(values)},1)")
                data_dict[key] = [[v] for v in values]
                modified = True
    
    if modified:
        # Convert back to dataset and save
        dataset = Dataset.from_dict(data_dict)
        dataset.to_parquet(file_path)
        print(f"  Saved changes to {file_path}")
    else:
        print(f"  No changes needed for {file_path}")

def main():
    parser = argparse.ArgumentParser(description='Fix gripper position format in parquet files')
    parser.add_argument('path', type=str, help='Path to dataset directory')
    args = parser.parse_args()
    
    root_path = Path(args.path)
    if not root_path.exists():
        print(f"Error: Path {root_path} does not exist")
        return
    
    # Find all parquet files in the data directory
    data_dir = root_path / "data"
    if not data_dir.exists():
        print(f"Error: Data directory {data_dir} does not exist")
        return
    
    # Search for parquet files in all chunk directories
    parquet_files = []
    for chunk_dir in data_dir.glob("chunk-*"):
        if chunk_dir.is_dir():
            parquet_files.extend(glob.glob(os.path.join(str(chunk_dir), "*.parquet")))
    
    if not parquet_files:
        print("No parquet files found")
        return
    
    print(f"Found {len(parquet_files)} parquet files")
    
    # Process each file
    for file_path in parquet_files:
        try:
            fix_gripper_format(file_path)
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
    
    print("\nDone!")

if __name__ == "__main__":
    main() 
'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-10 18:57:20
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-27 
FilePath: /code/policy_learning_pipline/robot_learning/dataset/script/data_label_change.py
Description: 
Script to add or convert labels in a LeRobot dataset in the frame level and update the info.json file accordingly
'''
import datasets
import argparse
import logging
import json
import glob
# import os
from pathlib import Path
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager

def convert_label(file_path, label_name, dtype='int64'):
    """Convert a list label to a simple value in a parquet file
    
    Args:
        file_path: Path to the parquet file
        label_name: Name of the label to convert
        dtype: Data type of the label (default: int64)
    """
    # Load using datasets
    dataset = datasets.Dataset.from_parquet(file_path)
    data_dict = dataset.to_dict()
    
    # Convert list label to simple value
    if label_name in data_dict:
        # Extract the first value from each list
        data_dict[label_name] = [int(x[0]) if isinstance(x, list) else int(x) for x in data_dict[label_name]]
    
    # Create new features dictionary with converted label
    features = dataset.features.copy()
    features[label_name] = datasets.Value(dtype=dtype)
    
    # Create new dataset with converted feature
    new_dataset = datasets.Dataset.from_dict(
        data_dict,
        features=features
    )
    
    # Save back to parquet
    new_dataset.to_parquet(file_path)
    logging.info(f"Converted {label_name} label in {file_path}")
    return True

def add_label(file_path, label_name, dtype='int64', label_value=0):
    """Add a label to a parquet file
    
    Args:
        file_path: Path to the parquet file
        label_name: Name of the label to add
        dtype: Data type of the label (default: int64)
        label_value: Value of the label to add (default: 0)
    """
    # Load using datasets
    dataset = datasets.Dataset.from_parquet(file_path)
    data_dict = dataset.to_dict()

    # Check if label already exists
    if label_name in data_dict:
        logging.warning(f"Label {label_name} already exists in {file_path}, skipping")
        return False
    
    # Determine number of rows in the dataset
    num_rows = len(next(iter(data_dict.values())))
    
    # Add new label column to the dictionary
    data_dict[label_name] = [label_value] * num_rows
    
    # Create new features dictionary with new label
    features = dataset.features.copy()
    features[label_name] = datasets.Value(dtype=dtype)  
    
    # Create new dataset with added feature
    new_dataset = datasets.Dataset.from_dict(
        data_dict,
        features=features
    )   
    
    # Save back to parquet
    new_dataset.to_parquet(file_path)
    logging.info(f"Added {label_name} label in {file_path}")
    return True

def update_info_json(dataset_path, label_name, dtype='int64', operation='add'):
    """Update the info.json file with the new label
    
    Args:
        dataset_path: Path to the dataset
        label_name: Name of the label
        dtype: Data type of the label
        operation: 'add' or 'convert'
    """
    info_path = Path(dataset_path) / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Info file not found: {info_path}")
    
    # Load info.json
    with open(info_path, "r") as f:
        info = json.load(f)
    
    # Check if the feature already exists in info.json
    if operation == 'add' and label_name in info.get("features", {}):
        logging.warning(f"Feature {label_name} already exists in info.json")
        return False
    
    # Create feature metadata
    feature_metadata = {
        "dtype": dtype,
        "shape": [1],
        "names": None
    }
    
    # Update info.json
    if "features" not in info:
        info["features"] = {}
    
    info["features"][label_name] = feature_metadata
    
    # Save updated info.json
    with open(info_path, "w") as f:
        json.dump(info, f, indent=4)
    
    logging.info(f"Updated info.json with {label_name} feature")
    return True

def process_dataset(args):
    """Process the dataset based on the provided arguments
    
    Args:
        args: Command line arguments
    """
    logging.basicConfig(level=logging.INFO)
    dataset_path = args.dataset_path
    logging.info(f"Processing dataset at {dataset_path}")
    
    # Load dataset using LeRobotDatasetManager
    dataset = LeRobotDatasetManager(
        repo_id="label_change",  # Temporary repo ID
        root=dataset_path,
        local_files_only=True,
    )
    
    # Determine parquet files to process
    if args.chunked:
        # Handle chunked data format
        parquet_files = []
        for chunk_idx in range(dataset.meta.info.get("total_chunks", 1)):
            chunk_files = glob.glob(f"{dataset_path}/data/chunk-{chunk_idx:03d}/episode_*.parquet")
            parquet_files.extend(chunk_files)
    else:
        # Regular data format
        parquet_files = glob.glob(f"{dataset_path}/data/episode_*.parquet")
    
    if not parquet_files:
        logging.error(f"No parquet files found in {dataset_path}")
        return False
    
    logging.info(f"Found {len(parquet_files)} parquet files")
    
    # Process each file
    success = True
    for file_path in sorted(parquet_files):
        if args.operation == 'add':
            file_success = add_label(file_path, args.label_name, args.dtype, args.label_value)
        elif args.operation == 'convert':
            file_success = convert_label(file_path, args.label_name, args.dtype)
        
        success = success and file_success
    
    # Update info.json
    if success:
        update_success = update_info_json(
            dataset_path, 
            args.label_name, 
            args.dtype, 
            args.operation
        )
        success = success and update_success
    
    return success

def main():
    parser = argparse.ArgumentParser(description='Add or convert labels in a LeRobot dataset')
    parser.add_argument('--dataset_path', type=str, required=True, 
                        help='Path to the dataset')
    parser.add_argument('--operation', type=str, choices=['add', 'convert'], required=True,
                        help='Operation to perform: add or convert label')
    parser.add_argument('--label_name', type=str, required=True, 
                        help='Name of the label to add or convert')
    parser.add_argument('--dtype', type=str, default='int64', 
                        help='Data type of the label (default: int64)')
    parser.add_argument('--label_value', type=int, default=0, 
                        help='Value of the label to add (default: 0)')
    parser.add_argument('--chunked', action='store_true', default=True,
                        help='Whether the dataset uses the chunked format')
    
    args = parser.parse_args()
    
    success = process_dataset(args)
    
    if success:
        print(f"Successfully {args.operation}ed {args.label_name} in dataset at {args.dataset_path}")
    else:
        print(f"Failed to {args.operation} {args.label_name} in dataset at {args.dataset_path}")

if __name__ == "__main__":
    main() 
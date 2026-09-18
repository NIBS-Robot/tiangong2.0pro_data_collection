"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-21 11:50:21
FilePath: /code/projects/robot_learning/robot_learning/dataset/test/parquet_viewer.py
Description:
Utility script to view parquet files in a dataset
Usage: python dataset/test/parquet_viewer.py --root /path/to/dataset --episode 0
       python dataset/test/parquet_viewer.py --file /path/to/specific/episode.parquet
"""

import argparse
from pathlib import Path

# import pandas as pd
from datasets import Dataset
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Parquet file viewer")
    parser.add_argument("--root", type=str, help="Path to the dataset directory")
    parser.add_argument("--episode", type=int, default=0, help="Episode number to view")
    parser.add_argument(
        "--file", type=str, help="Direct path to a specific parquet file"
    )
    parser.add_argument(
        "--head", type=int, default=185, help="Number of rows to display"
    )
    parser.add_argument(
        "--keys", type=str, nargs="+", help="Specific keys to view (optional)"
    )
    return parser.parse_args()


def get_parquet_path(dataset_path: Path, episode: int) -> Path:
    """Get path to parquet file for given episode"""
    chunk_idx = episode // 1000  # 1000 episodes per chunk
    chunk_dir = f"chunk-{chunk_idx:03d}"
    return dataset_path / "data" / chunk_dir / f"episode_{episode:06d}.parquet"


def print_array_info(name: str, array: np.ndarray):
    """Print information about a numpy array"""
    print(f"\n{name}:")
    print(f"  Shape: {array.shape}")
    print(f"  Type: {array.dtype}")
    if array.size > 0:
        print(f"  Min: {array.min()}")
        print(f"  Max: {array.max()}")
        print(f"  Mean: {array.mean()}")


def view_parquet(parquet_path: Path, num_rows: int = 185, keys: list = None):
    """View contents of a parquet file"""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    print(f"\nReading parquet file: {parquet_path}")

    # Load using datasets
    dataset = Dataset.from_parquet(str(parquet_path))
    data_dict = dataset.to_dict()

    # Print keys with their value shapes
    print("\nKeys and their shapes:")
    for key in data_dict.keys():
        value = data_dict[key]
        print(f"  - {key}: shape {np.array(value).shape}")


def main():
    args = parse_args()

    try:
        if args.file:
            # Direct file mode
            parquet_path = Path(args.file)
            view_parquet(parquet_path, args.head, args.keys)
        elif args.root:
            # Dataset + episode mode
            dataset_path = Path(args.root)
            parquet_path = get_parquet_path(dataset_path, args.episode)
            view_parquet(parquet_path, args.head, args.keys)
        else:
            print("Error: Either --root or --file must be provided")
            print("Usage examples:")
            print("  python parquet_viewer.py --root /path/to/dataset --episode 0")
            print("  python parquet_viewer.py --file /path/to/specific/episode.parquet")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()

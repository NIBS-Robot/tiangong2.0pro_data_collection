'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-03-05 15:27:30
LastEditors: Zhexin Shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-05 15:27:30
FilePath: /policy_learning_pipline/robot_learning/dora_node/replay/visualize_parquet.py
Description: Script to visualize parquet file contents
'''

import pandas as pd
import argparse
import os
import numpy as np

def visualize_parquet(file_path: str):
    # Read the parquet file
    df = pd.read_parquet(file_path)
    
    # Print basic information
    print("\n=== Parquet File Information ===")
    print(f"Number of rows: {len(df)}")
    print("\n=== Column Names (Keys) ===")
    for col in df.columns:
        print(f"- {col}")
        # Print first value and its type for each column
        first_val = df[col].iloc[0]
        print(f"  Type: {type(first_val).__name__}")
        if hasattr(first_val, 'shape'):
            print(f"  Shape: {first_val.shape}")
            
        # Special handling for action vectors
        if col in ['action_left', 'action_right']:
            print(f"  First value: {first_val}")
            # Convert to a stacked array and then find min/max
            stacked = np.vstack(df[col].values)
            print(f"  Min values per dimension: {np.min(stacked, axis=0)}")
            print(f"  Max values per dimension: {np.max(stacked, axis=0)}")
        print()

def main():
    parser = argparse.ArgumentParser(description='Visualize parquet file contents')
    parser.add_argument('--file_path', type=str, default='/scratch/szx/mar2_pour_beans/data/chunk-000/episode_000200.parquet',
                        help='Path to the parquet file')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.file_path):
        print(f"Error: File not found at {args.file_path}")
        return
        
    visualize_parquet(args.file_path)

if __name__ == "__main__":
    main()

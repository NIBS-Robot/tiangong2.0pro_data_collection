import argparse
from pathlib import Path
import os
import shutil
import pandas as pd
import numpy as np

def count_identical_consecutive_rows(series):
    """Count how many rows at the beginning are identical to the first row."""
    if len(series) == 0:
        return 0
    
    first_value = series.iloc[0]
    count = 0
    
    for i, value in enumerate(series):
        # For array-like values, use numpy array comparison
        if isinstance(first_value, (list, np.ndarray)):
            if np.array_equal(value, first_value):
                count += 1
            else:
                break
        else:
            if value == first_value:
                count += 1
            else:
                break
    
    return count

def find_first_different_value(series, identical_count):
    """Find the first value that is different from the initial identical values."""
    if identical_count >= len(series):
        return None  # All values are the same
    
    return series.iloc[identical_count]

def update_df_with_fill_value(df, key, identical_count):
    # Process action_left if there are identical rows at the beginning
    if identical_count > 0 and identical_count < len(df):
        fill_value = df.loc[identical_count, key]
        original_value = df.loc[0, key]
        # Calculate the norm of the first 3 dimension of the original value
        norm = np.linalg.norm(original_value[:3] - fill_value[:3])
        normal_norm = np.linalg.norm(fill_value[:3] - df.loc[identical_count+1, key][:3])
        print(f"Norm: {norm}, normal value: {normal_norm}")
        # Calculate the norm of the fill value
        if norm > normal_norm:
            print(f"Filling {identical_count} identical rows in {key} with first different value")
            # Handle array-like values by assigning to each row individually
            for i in range(identical_count):
                df.at[i, key] = fill_value
    elif identical_count >= len(df):
        print(f"Warning: All {key} values are identical, no correction applied")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)  # Path to dataset
    
    args = parser.parse_args()

    dataset_path = args.dataset
    parquet_path = f"{dataset_path}/data"
    parquet_backup_path = f"{dataset_path}/data_bkp"
    dataset_name = dataset_path.rstrip("/").split("/")[-1]
    output_path = f"./data/{dataset_name}/data"
    # output_path = f"{dataset_path}/data"
    os.rename(parquet_path, parquet_backup_path)
    print(f"Renamed {parquet_path} to {parquet_backup_path}")
    os.makedirs(output_path, exist_ok=True)

    for chunk_name in os.listdir(parquet_backup_path):
        chunk_backup_path = os.path.join(parquet_backup_path, chunk_name)
        chunk_output_path = os.path.join(output_path, chunk_name)
        os.makedirs(chunk_output_path, exist_ok=True)
        
        for parquet_file in os.listdir(chunk_backup_path):
            parquet_file_path = os.path.join(chunk_backup_path, parquet_file)
            output_file_path = os.path.join(chunk_output_path, parquet_file)
            
            print(f"Processing: {parquet_file_path}")
            df = pd.read_parquet(parquet_file_path)
            
            # Get action columns
            action_left = df["action_left"]
            action_right = df["action_right"]
            
            # Count identical consecutive rows at the beginning for each action column
            identical_count_left = count_identical_consecutive_rows(action_left)
            identical_count_right = count_identical_consecutive_rows(action_right)
            update_df_with_fill_value(df, "action_left", identical_count_left)
            update_df_with_fill_value(df, "action_right", identical_count_right)
            
            # Save with explicit engine to handle complex data types
            df.to_parquet(output_file_path, engine='pyarrow')
            print(f"Successfully saved corrected file to: {output_file_path}")
            file_size = os.path.getsize(output_file_path)
            print(f"Saved file size: {file_size} bytes")
            
            # Try to read it back to verify integrity
            test_df = pd.read_parquet(output_file_path)
            print(f"Verification: Read back shape {test_df.shape}")
            
            print("---")
    
    # copy the output_path folder to the parquet_path
    shutil.copytree(output_path, parquet_path)
    print(f"Copied {output_path} to {parquet_path}")


if __name__ == "__main__":
    main()
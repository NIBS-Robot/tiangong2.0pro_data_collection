import pandas as pd
import glob
import os
import numpy as np
from typing import Dict, Tuple
from rich import print
from rich.progress import track

def get_detailed_schema_info(parquet_file: str) -> Tuple[Dict, Dict]:
    """
    Get detailed schema information including object structure from a parquet file
    """
    df = pd.read_parquet(parquet_file)
    schema = dict(df.dtypes)
    
    # Get detailed info for object columns
    object_info = {}
    for col, dtype in schema.items():
        if dtype == 'object':
            # Get the first non-null value
            sample = next((x for x in df[col] if x is not None), None)
            if sample is not None:
                if isinstance(sample, np.ndarray):
                    object_info[col] = {
                        'type': 'numpy.ndarray',
                        'shape': sample.shape,
                        'dtype': str(sample.dtype)
                    }
                else:
                    object_info[col] = {
                        'type': type(sample).__name__,
                        'value_example': str(sample)[:100]  # First 100 chars if string
                    }
    
    return schema, object_info

def check_parquet_consistency(directory: str) -> None:
    """
    Check if all parquet files have the same schema and object structure
    """
    parquet_files = sorted(glob.glob(os.path.join(directory, "*.parquet")))
    total_files = len(parquet_files)
    
    if not parquet_files:
        print("[red]No parquet files found in the directory![/red]")
        return

    print(f"[blue]Found {total_files} parquet files to check[/blue]")

    # Get schema and object info of the first file as reference
    reference_schema, reference_object_info = get_detailed_schema_info(parquet_files[0])
    
    print(f"\n[green]Reference schema from {os.path.basename(parquet_files[0])}:[/green]")
    for col, dtype in reference_schema.items():
        print(f"\nColumn: {col}, Type: {dtype}")
        if col in reference_object_info:
            info = reference_object_info[col]
            if info['type'] == 'numpy.ndarray':
                print(f"  └─ Array shape: {info['shape']}, dtype: {info['dtype']}")
            else:
                print(f"  └─ Type: {info['type']}, Example: {info['value_example']}")

    # Check all other files
    inconsistent_files = []
    
    print("\n[blue]Checking all files against reference...[/blue]")
    for file in track(parquet_files[1:], description="Checking files"):
        current_schema, current_object_info = get_detailed_schema_info(file)
        
        inconsistencies = {
            'file': os.path.basename(file),
            'different_columns': set(current_schema.keys()) ^ set(reference_schema.keys()),
            'different_types': {
                col: (current_schema.get(col), reference_schema.get(col))
                for col in set(current_schema.keys()) & set(reference_schema.keys())
                if current_schema[col] != reference_schema[col]
            },
            'different_object_structure': {}
        }
        
        # Check object structure differences
        for col in set(current_object_info.keys()) & set(reference_object_info.keys()):
            if current_object_info[col] != reference_object_info[col]:
                inconsistencies['different_object_structure'][col] = {
                    'reference': reference_object_info[col],
                    'current': current_object_info[col]
                }
        
        if inconsistencies['different_columns'] or \
                inconsistencies['different_types'] or \
                inconsistencies['different_object_structure']:
            inconsistent_files.append(inconsistencies)

    # Report results
    print(f"\n[blue]Finished checking all {total_files} files[/blue]")
    if not inconsistent_files:
        print("\n[green]✓ All parquet files have consistent schema and object structure![/green]")
    else:
        print(f"\n[red]× Found inconsistencies in {len(inconsistent_files)} files:[/red]")
        for info in inconsistent_files:
            print(f"\nFile: {info['file']}")
            if info['different_columns']:
                print("Different columns:", info['different_columns'])
            if info['different_types']:
                print("Different types:")
                for col, (current, reference) in info['different_types'].items():
                    print(f"  Column '{col}': {current} (current) vs {reference} (reference)")
            if info['different_object_structure']:
                print("Different object structures:")
                for col, diff in info['different_object_structure'].items():
                    print(f"  Column '{col}':")
                    print(f"    Reference: {diff['reference']}")
                    print(f"    Current:   {diff['current']}")

if __name__ == "__main__":
    directory = "/scratch/szx/data/pour_1000/data/chunk-001/"
    check_parquet_consistency(directory)

'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-27 14:21:41
Description: Compare schemas of two datasets
'''

import argparse
from pathlib import Path
import pyarrow.parquet as pq

def analyze_schema_differences(schema1, schema2):
    """Analyze and categorize differences between two schemas"""
    type_mismatches = []
    structure_mismatches = []
    
    fields1 = {field.name: field for field in schema1}
    fields2 = {field.name: field for field in schema2}
    
    all_keys = set(fields1.keys()) | set(fields2.keys())
    
    for key in all_keys:
        if key not in fields1:
            structure_mismatches.append(f"Field {key} only in schema 2")
            continue
        if key not in fields2:
            structure_mismatches.append(f"Field {key} only in schema 1")
            continue
            
        type1 = str(fields1[key].type)
        type2 = str(fields2[key].type)
        
        if type1 != type2:
            if ('float' in type1 and 'double' in type2) or ('double' in type1 and 'float' in type2):
                type_mismatches.append(f"{key}: {type1} vs {type2}")
            else:
                structure_mismatches.append(f"{key}: {type1} vs {type2}")
    
    return type_mismatches, structure_mismatches

def get_dataset_schema(path):
    """Get schema from first parquet file in dataset"""
    parquet_files = []
    for chunk_dir in Path(path).glob('data/chunk*'):
        parquet_files.extend(list(chunk_dir.glob('*.parquet')))
    
    if not parquet_files:
        print(f"No parquet files found in {path}")
        return None
        
    print(f"Found {len(parquet_files)} parquet files in {path}")
    
    # Check if all files in this dataset have consistent schema
    first_schema = pq.read_schema(str(parquet_files[0]))
    inconsistent_files = []
    
    for pfile in parquet_files[1:]:
        schema = pq.read_schema(str(pfile))
        if schema != first_schema:
            inconsistent_files.append(pfile)
    
    if inconsistent_files:
        print(f"\nWarning: Found {len(inconsistent_files)} files with different schema in {path}")
        print("Example inconsistent file:", inconsistent_files[0])
    else:
        print(f"All files in {path} have consistent schema")
    
    return first_schema

def main():
    parser = argparse.ArgumentParser(description='Compare schemas of two datasets')
    parser.add_argument('--dataset_a', type=str, required=True, help='Path to first dataset')
    parser.add_argument('--dataset_b', type=str, required=True, help='Path to second dataset')
    
    args = parser.parse_args()
    
    print("\nAnalyzing Dataset A:", args.dataset_a)
    schema_a = get_dataset_schema(args.dataset_a)
    
    print("\nAnalyzing Dataset B:", args.dataset_b)
    schema_b = get_dataset_schema(args.dataset_b)
    
    if schema_a and schema_b:
        print("\nComparing schemas between datasets:")
        type_mismatches, structure_mismatches = analyze_schema_differences(schema_a, schema_b)
        
        if type_mismatches:
            print("\nType mismatches between datasets (float vs double):")
            for mismatch in type_mismatches:
                print(f"  {mismatch}")
                
        if structure_mismatches:
            print("\nStructure mismatches between datasets (more serious):")
            for mismatch in structure_mismatches:
                print(f"  {mismatch}")
                
        if not type_mismatches and not structure_mismatches:
            print("\nBoth datasets have identical schemas!")

if __name__ == '__main__':
    main() 
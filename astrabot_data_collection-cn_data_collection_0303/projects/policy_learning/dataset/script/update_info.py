'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-27
Description: 
Script to update info.json in a LeRobot dataset
'''

# import os
import json
import argparse
import logging
import re
from pathlib import Path
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from datasets import load_dataset

def update_info_json(dataset_path):
    """
    Update the info.json file for a LeRobot dataset by recounting frames,
    episodes, videos, and ensuring consistency with actual files.
    
    Args:
        dataset_path (str): Path to the dataset
    """
    logging.basicConfig(level=logging.INFO)
    logging.info(f"Loading dataset from {dataset_path}...")
    
    # Load dataset
    dataset = LeRobotDatasetManager(
        repo_id="updating_info",  # Temporary repo ID for updating
        root=dataset_path,
        local_files_only=True,
    )
    
    # Path to info.json
    info_path = Path(dataset_path) / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Info file not found: {info_path}")
    
    # Load current info
    with open(info_path, "r") as f:
        info = json.load(f)
    
    logging.info("Current dataset info:")
    logging.info(f"Total episodes: {info.get('total_episodes', 'N/A')}")
    logging.info(f"Total frames: {info.get('total_frames', 'N/A')}")
    logging.info(f"Total videos: {info.get('total_videos', 'N/A')}")
    
    # Calculate actual values
    total_episodes = dataset.meta.total_episodes
    total_frames = 0
    for ep_idx in range(total_episodes):
        total_frames += dataset.meta.episodes[ep_idx]["length"]
    
    total_videos = len(list(Path(dataset_path).rglob("*.mp4")))
    
    # Print differences
    logging.info("Updated dataset info:")
    logging.info(f"Total episodes: {total_episodes}")
    logging.info(f"Total frames: {total_frames}")
    logging.info(f"Total videos: {total_videos}")
    
    # Update info.json
    info["total_episodes"] = total_episodes
    info["total_frames"] = total_frames
    info["total_videos"] = total_videos
    
    # Check for missing features in info.json compared to parquet files
    logging.info("Checking for missing features in info.json...")
    
    # Load features from the first parquet file to get the actual features
    parquet_files = list(Path(dataset_path).glob("data/*.parquet"))
    if not parquet_files:
        # Try the chunked data format if no files found
        chunk_pattern = re.compile(r"data/chunk-(\d+)/.*\.parquet")
        all_parquet_files = list(Path(dataset_path).glob("data/chunk-*/episode_*.parquet"))
        if all_parquet_files:
            parquet_files = [all_parquet_files[0]]
            
            # While we're here, update chunk info if needed
            chunks = set()
            for file_path in all_parquet_files:
                match = chunk_pattern.match(str(file_path.relative_to(dataset_path)))
                if match:
                    chunks.add(int(match.group(1)))
            
            if chunks:
                info["total_chunks"] = len(chunks)
                info["chunks_size"] = info.get("chunks_size", 1000)  # Default if not present
    
    if parquet_files:
        first_parquet = str(parquet_files[0])
        try:
            parquet_dataset = load_dataset("parquet", data_files=first_parquet, split="train")
            parquet_features = set(parquet_dataset.features.keys())
            
            # Get features from info.json
            info_features = set(info.get("features", {}).keys())
            
            # Find missing features
            missing_features = parquet_features - info_features
            
            if missing_features:
                logging.info(f"Found missing features in info.json: {missing_features}")
                
                # Add missing features to info.json with inferred types and preserve format
                for feature in missing_features:
                    feature_type = str(parquet_dataset.features[feature])
                    feature_data = parquet_dataset[0][feature]
                    
                    # Default template that matches the info.json structure
                    feature_metadata = {
                        "dtype": "float32",  # Default, will be updated
                        "shape": [1],        # Default, will be updated
                        "names": None,
                    }
                    
                    # Infer feature metadata based on the feature type and data
                    if 'Image' in feature_type:
                        raise NotImplementedError(f"Image type not implemented for {feature}")
                    
                    elif 'Value(dtype=\'float' in feature_type:
                        # For float values
                        feature_metadata["dtype"] = "float32"
                        
                        # Determine shape from the example data
                        if hasattr(feature_data, "shape"):
                            feature_metadata["shape"] = list(feature_data.shape)
                        
                        # Add specific metadata for action types
                        # if feature.startswith("action_"):
                        #     feature_metadata.update({
                        #         "raw_shape": [7],  # Common for actions
                        #         "rep": "rotation_6d",
                        #         "from_rep": "euler",
                        #         "hz": 75,
                        #     })
                            
                        #     # Find a matching observation state to use as reference
                        #     for obs_key in info_features:
                        #         if obs_key.startswith("observation_states_ee_pose"):
                        #             arm_type = feature.replace("action_", "")
                        #             if arm_type in obs_key:
                        #                 feature_metadata["relative_to_pose"] = obs_key
                        #                 break
                    
                    elif 'Value(dtype=\'int' in feature_type:
                        feature_metadata["dtype"] = "int64"
                        
                    elif 'Value(dtype=\'string' in feature_type:
                        feature_metadata["dtype"] = "string"
                        
                    elif 'Array' in feature_type:
                        # Extract shape from Array type definition
                        shape_match = re.search(r'shape=\((.*?)\)', feature_type)
                        if shape_match:
                            shape_str = shape_match.group(1)
                            try:
                                shape = [int(dim) for dim in shape_str.split(',') if dim.strip()]
                                feature_metadata["shape"] = shape
                            except Exception as e:
                                logging.error(f"Error parsing shape for {feature}: {str(e)}")
                                pass
                    
                    # Add the inferred metadata to info.json
                    info["features"][feature] = feature_metadata
                
                logging.info("Added missing features to info.json with appropriate metadata")
        except Exception as e:
            logging.error(f"Error analyzing parquet features: {str(e)}")
    
    # Save updated info
    with open(info_path, "w") as f:
        json.dump(info, f, indent=4)
    
    logging.info(f"Updated info.json at {info_path}")
    
    
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update info.json for a LeRobot dataset")
    parser.add_argument("dataset_path", type=str, help="Path to the dataset")
    args = parser.parse_args()
    
    update_result = update_info_json(args.dataset_path)
    if update_result:
        print(f"Successfully updated info.json for dataset at {args.dataset_path}")
    else:
        print(f"Failed to update info.json for dataset at {args.dataset_path}")

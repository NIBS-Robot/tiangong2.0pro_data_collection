"""
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-12-03 18:59:52
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-04 16:15:52
FilePath: /rndcode/projects/robot_data_collection/umi/scripts/umi_postprocessing.py
Description: 
- Convert the UMI dataset consisting only of actions to a dataset with low level states.
- Change the name of the cameras
- 
"""
import shutil
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


GRIPPER_MAX_WIDTH = 850


FEATURE_NAME_REMAPPING = {
    "observation_images_left_wrist_camera": "observation_images_left_wrist",
    "observation_images_right_wrist_camera": "observation_images_right_wrist",
}


EE_POSE_FEATURE_META = {
    "dtype": "float32",
    "rep": "rotation_6d",
    "shape": [9],
    "names": ["x", "y", "z", "a11", "a12", "a13", "a21", "a22", "a23"],
}


GRIPPER_FEATURE_META = {
    "shape": [1],
    "dtype": "float32",
    "names": ["gripper_position"],
}

def read_parquet_file(parquet_file: Path) -> pd.DataFrame:
    """Read a single parquet file into a DataFrame with basic validation."""
    if not parquet_file.exists():
        raise FileNotFoundError(f"Parquet file does not exist: {parquet_file}")

    try:
        df = pd.read_parquet(parquet_file)
    except Exception as exc:
        logging.exception("Failed to read parquet file %s", parquet_file)
        raise exc

    return df


def shift_actions_with_offset(actions: np.ndarray, offset: int) -> np.ndarray:
    """Shift actions backward by `offset` timesteps, padding with last valid row."""
    if offset <= 0 or offset >= len(actions):
        logging.debug(
            "Skipping action offset shift because len=%s <= offset=%s",
            len(actions),
            offset,
        )
        return actions

    shifted = np.copy(actions)
    shifted[:-offset, :] = shifted[offset:, :]
    shifted[-offset:, :] = shifted[-offset - 1, :]
    return shifted


def parse_umi_dataset(dataset_path: Path, action_offset: int = 2):
    if not isinstance(dataset_path, Path):
        dataset_path = Path(dataset_path)
    logging.info("Parsing dataset at %s", dataset_path)

    info_file = dataset_path / "meta" / "info.json"
    if not info_file.exists():
        raise FileNotFoundError(f"Missing dataset info file: {info_file}")

    with open(info_file, "r") as f:
        info = json.load(f)
    logging.info("Dataset info: %s", info)

    num_episodes = info.get("total_episodes", 0)
    logging.info("Number of episodes: %s", num_episodes)

    parquet_file_path = dataset_path / "data"
    if not parquet_file_path.exists():
        raise FileNotFoundError(f"Missing parquet directory: {parquet_file_path}")

    shutil.make_archive("data_bkp", "tar.gz", parquet_file_path)
    logging.info("Created backup data tar.gz file: %s", "data_bkp.tar.gz")

    parquet_files = sorted(parquet_file_path.rglob("*.parquet"))
    if not parquet_files:
        logging.warning("No parquet files found under %s", parquet_file_path)
        return

    logging.info("Number of parquet files: %s", len(parquet_files))


    # Parse the parquet files.
    for current_parquet_file in tqdm(parquet_files, desc="Reading parquet files"):
        df = read_parquet_file(current_parquet_file)
        # logging.info(
        #     "Loaded %s rows × %s columns from %s",
        #     len(df),
        #     len(df.columns),
        #     current_parquet_file.name,
        # )
        # logging.debug("Columns: %s", df.columns.tolist())
        
        action_right_column = "action_right"
        if action_right_column not in df.columns:
            logging.warning(f"No action_right column found in {current_parquet_file}")
            continue
        
        action_right = np.stack(df[action_right_column].to_numpy())
        print(action_right.shape)
        ee_pose_right = action_right[:, :-1]
        gripper_width = action_right[:, [-1]]
        
        df["observation_states_ee_pose_right"] = ee_pose_right.tolist()
        df["observation_states_gripper_position_right"] = (np.round((1.0 - gripper_width) * GRIPPER_MAX_WIDTH).astype(int)).tolist()

        # print(df["observation_states_gripper_position_right"].head())

        grip_close_threshold = 0.05
        gripper_binarized = (gripper_width < grip_close_threshold).astype(action_right.dtype)

        action_right[:, -1] = gripper_binarized[:, 0]
        action_right_offset = shift_actions_with_offset(action_right, action_offset)
        df[action_right_column] = action_right_offset.tolist()
        
        action_left_column = "action_left"
        if action_left_column in df.columns:
            action_left = np.stack(df[action_left_column].to_numpy())
            ee_pose_left = action_left[:, :-1]
            gripper_width_left = action_left[:, [-1]]

            df["observation_states_ee_pose_left"] = ee_pose_left.tolist()
            df["observation_states_gripper_position_left"] = (
                np.round((1.0 - gripper_width_left) * GRIPPER_MAX_WIDTH).astype(int)
            ).tolist()

            gripper_binarized_left = (gripper_width_left < grip_close_threshold).astype(
                action_left.dtype
            )
            action_left[:, -1] = gripper_binarized_left[:, 0]
            action_left_offset = shift_actions_with_offset(action_left, action_offset)
            df[action_left_column] = action_left_offset.tolist()
        else:
            logging.warning(
                "No action_left column found in %s. Skipping left-arm processing.",
                current_parquet_file,
            )
        
        # relative_parquet = current_parquet_file.relative_to(parquet_file_path)
        # output_file = modified_data_path / relative_parquet
        # output_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(current_parquet_file, index=False)
    
    # modify and save the info.json file.
    # import shutil
    bkp_info_file = dataset_path / "meta" / "info_bkp.json"
    # info_path = dataset_path / "meta" / "info.json"
    shutil.copy(info_file, bkp_info_file)

    info["features"]["observation_states_ee_pose_right"] = EE_POSE_FEATURE_META
    info["features"]["observation_states_gripper_position_right"] = GRIPPER_FEATURE_META
    info["features"]["observation_states_ee_pose_left"] = EE_POSE_FEATURE_META
    info["features"]["observation_states_gripper_position_left"] = GRIPPER_FEATURE_META
    # Rename the images to the new names
    for original_name, new_name in FEATURE_NAME_REMAPPING.items():
        if original_name not in info["features"]:
            logging.warning(f"Original feature {original_name} not found in info.json")
            continue
        feature_meta = info["features"].pop(original_name)
        info["features"][new_name] = feature_meta
    with open(info_file, "w") as f:
        json.dump(info, f, indent=4)

    # Rename the image folders to the new names
    original_image_folders = dataset_path / "images"
    # Iterate over all the chunk subfolders,
    # and if there are any subfolder inside of them
    # that has a name matching the original_name, rename it to the new name
    

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True)
    args = parser.parse_args()

    parse_umi_dataset(args.dataset_path)
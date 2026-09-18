"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-06 16:54:55
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-10 10:00:00
FilePath: /rndcode/projects/robot_data_collection/umi/data/data_postprocessor_v2.py
Description:
"""

from pathlib import Path
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
import json
from robot_common.constants import (
    RIGHT_SUFFIX,
    OBS_STATE_PREFIX,
)
from robot_common.utils.transform_util import Transform, Rotation


class UmiDataProcessor:
    def __init__(self):
        self.if_data_was_processed = False
        self.parquet_files = []

    def load_data(self, data_path: str, force_reprocess: bool = False):
        data_path = Path(data_path)
        self.info_file = data_path / "meta" / "info.json"
        self._validate_if_data_was_processed(force_reprocess)
        self.parquet_files = sorted(list(data_path.rglob("*.parquet")))
        logging.info(f"Found {len(self.parquet_files)} parquet files")
        logging.info(f"File names: {[f.name for f in self.parquet_files]}")
        return self.parquet_files

    def _validate_if_data_was_processed(self, force_reprocess: bool = False):
        if not self.info_file.exists():
            raise AssertionError(f"No info.json found")
        with open(self.info_file, "r") as f:
            info = json.load(f)

        if info.get("post_process", False) and not force_reprocess:
            self.if_data_was_processed = True
            raise AssertionError(
                f"Data was already processed. Use force_reprocess=True to override."
            )
        else:
            self.if_data_was_processed = False

    def offset_gripper_width_from_action(
        self,
        width_idx: int = -1,
        out_column: str = f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}_gripper_width",
        forward_frames: int = 10,
    ):
        """
        Extract the width dimension from the action_right vector and process it in two ways:
        1. Multiply by 4, clip to 0-1, denormalize to 0-87, assign to same timestamp
        2. Multiply by 100, clip to 0-1, shift the entire sequence forward by forward_frames and overwrite action_right
        """
        if not self.parquet_files:
            logging.error("No parquet files loaded. Please call load_data first.")
            return

        if forward_frames < 0:
            raise ValueError("forward_frames must be >= 0")

        for parquet_file in tqdm(self.parquet_files, desc="Converting files"):
            try:
                df = pd.read_parquet(parquet_file)

                if "action_right" not in df.columns:
                    logging.warning(f"No action_right column found in {parquet_file}")
                    continue

                n = len(df)
                if n == 0:
                    df[out_column] = []
                    df.to_parquet(parquet_file, index=False)
                    continue

                # Extract width sequence (ensure it's a scalar sequence)
                def _get_width(x):
                    # x could be list/np.ndarray; or already a scalar (return directly)
                    if isinstance(x, (list, tuple, np.ndarray)):
                        return float(x[width_idx])
                    return float(x)

                width_series = df["action_right"].apply(_get_width)

                # Process 1: Multiply by 4, clip to 0-1, denormalize to 0-87
                processed_series_1 = np.clip(width_series * 3, 0, 1)
                denormalized_series_1 = 87 - processed_series_1 * 87

                # Process 2: Multiply by 100, clip to 0-1, then shift forward
                processed_series_2 = (width_series > 0.1).astype(float)

                # Shift the entire sequence forward by forward_frames
                shifted_series_2 = processed_series_2.shift(-forward_frames)

                # Fill the last forward_frames positions with the last value
                if n > forward_frames:
                    last_value = processed_series_2.iloc[-1]
                    shifted_series_2.iloc[-forward_frames:] = last_value

                # Assign the denormalized values (process 1) to the output column
                df[out_column] = denormalized_series_1.astype(np.float32)

                # Overwrite the action_right column with the shifted values (process 2)
                # We need to modify the action_right column to replace the width component
                def _update_action_right(row, new_width_value):
                    action_right = row["action_right"]
                    if isinstance(action_right, (list, tuple, np.ndarray)):
                        # Create a copy and update the width component
                        new_action = list(action_right)
                        new_action[width_idx] = new_width_value
                        return new_action
                    else:
                        # If it's already a scalar, return the new width value
                        return new_width_value

                # Apply the update to action_right column
                df["action_right"] = df.apply(
                    lambda row: _update_action_right(
                        row, shifted_series_2.iloc[row.name]
                    ),
                    axis=1,
                )

                df.to_parquet(parquet_file, index=False)
                logging.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logging.error(f"Error processing {parquet_file.name}: {e}")

        logging.info(f"Adding post_process key to info.json")

        # Add feature information to info.json
        self._add_feature_to_info(out_column)

        # Update post_process flag
        self._update_post_process_flag()

        logging.info("Conversion completed!")

    def _add_feature_to_info(
        self, feature_name: str, dtype: str = "float32", shape: list = [1], names=None
    ):
        """
        Add feature information to info.json
        """
        with open(self.info_file, "r") as f:
            info = json.load(f)

        info["features"][feature_name] = {
            "dtype": dtype,
            "shape": shape,
            "names": names,
        }

        with open(self.info_file, "w") as f:
            json.dump(info, f, indent=4)

        logging.info(f"Added feature '{feature_name}' to info.json")

    def _update_post_process_flag(self):
        """
        Update the post_process flag in info.json to True.
        """
        with open(self.info_file, "r") as f:
            info = json.load(f)

        info["post_process"] = True

        with open(self.info_file, "w") as f:
            json.dump(info, f, indent=4)

        logging.info("Updated post_process flag to True in info.json")

    def _update_abs_action_right(self, action: np.ndarray):
        """
        Update the action_right column to be the absolute value of the action_right column.
        """
        action = Transform.from_rep(action, from_rep="rotation_6d")

        fixed_tf_to_ee = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
            ),
            translation=np.zeros(3),
        )

        tf_offset_umi = Transform(
            rotation=Rotation.identity(),
            translation=np.array([-16, 0.0, 0.0]),
        )

        new_action = action * fixed_tf_to_ee.inverse() * tf_offset_umi * fixed_tf_to_ee

        new_action = new_action.to_rep(to_rep="rotation_6d")

        return np.array(new_action)

    def apply_abs_action_right_to_all(self):
        """
        Apply the _update_abs_action_right transformation to all action_right data.
        """
        if not self.parquet_files:
            logging.error("No parquet files loaded. Please call load_data first.")
            return

        for parquet_file in tqdm(
            self.parquet_files, desc="Applying abs action_right transformation"
        ):
            try:
                df = pd.read_parquet(parquet_file)

                if "action_right" not in df.columns:
                    logging.warning(f"No action_right column found in {parquet_file}")
                    continue

                n = len(df)
                if n == 0:
                    df.to_parquet(parquet_file, index=False)
                    continue

                # Apply the transformation to each action_right
                def _update_action_right_row(row):
                    action_right = row["action_right"]
                    if isinstance(action_right, (list, tuple, np.ndarray)):
                        # Convert to numpy array if it's not already
                        action_array = np.array(action_right)
                        # Apply the transformation
                        updated_action = self._update_abs_action_right(action_array)
                        return updated_action.tolist()
                    else:
                        # If it's already a scalar, return as is
                        return action_right

                # Apply the update to action_right column
                df["action_right"] = df.apply(_update_action_right_row, axis=1)

                df.to_parquet(parquet_file, index=False)
                logging.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logging.error(f"Error processing {parquet_file.name}: {e}")

        logging.info("Abs action_right transformation completed!")

        # Update post_process flag
        self._update_post_process_flag()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    p = UmiDataProcessor()

    # Load data
    p.load_data(
        "/home/qtus-szx/workspace/junhao_code/projects/robot_data_collection/graph/data/UMI_300_2025-08-13-of14",
        force_reprocess=True,
    )

    # Offset gripper width from action vector
    # p.offset_gripper_width_from_action(
    #     width_idx=-1,
    #     out_column=f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}_gripper_width",
    #     forward_frames=14,
    # )

    # Apply abs action_right transformation to all data
    p.apply_abs_action_right_to_all()

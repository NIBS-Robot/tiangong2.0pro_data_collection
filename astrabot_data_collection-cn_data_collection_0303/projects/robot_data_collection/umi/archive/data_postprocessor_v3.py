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

    def process_action_right(
        self,
        width_idx: int = -1,
        out_column1: str = f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}",
        out_column2: str = f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}_wrt_start",
        forward_frames: int = 10,
    ):
        """
        Extract the width dimension from the action_right vector and process it in three ways:
        1. The action right previous 9 element remain unchanged; the last element is the width value, multiply by 4, clip to 0-1, denormalize to 0-87；these assign to same timestamp as out_column1
        2. Calculate relative position [0:3] and relative rotation 6d [3:9] with respect to the start of the sequence, combine as relative position + relative rotation 6d (9 elements total), assign to same timestamp as out_column2
        3. Binary classify the width value (>0.1 -> 1.0, else -> 0.0), shift the entire action_right sequence (all 10 elements) forward by forward_frames and overwrite action_right
        """
        if not self.parquet_files:
            logging.error("No parquet files loaded. Please call load_data first.")
            return

        if forward_frames < 0:
            raise ValueError("forward_frames must be >= 0")

        for parquet_file in tqdm(self.parquet_files, desc="Processing action_right"):
            try:
                df = pd.read_parquet(parquet_file)

                if "action_right" not in df.columns:
                    logging.warning(f"No action_right column found in {parquet_file}")
                    continue

                n = len(df)
                if n == 0:
                    df[out_column1] = []
                    df[out_column2] = []
                    df.to_parquet(parquet_file, index=False)
                    continue

                # Helper function to extract action components
                def _get_action_components(x):
                    if isinstance(x, (list, tuple, np.ndarray)):
                        action_array = np.array(x)
                        return action_array[:9], float(
                            action_array[width_idx]
                        )  # first 9 elements, width
                    else:
                        return np.array([x]), float(x)  # scalar case

                # Extract action components for all rows
                action_components = df["action_right"].apply(_get_action_components)

                # Separate the first 9 elements and width values
                first_9_elements = [comp[0] for comp in action_components]
                width_series = pd.Series([comp[1] for comp in action_components])

                # Process 1: Keep first 9 elements unchanged, process width (multiply by 4, clip, denormalize)
                processed_width_1 = np.clip(width_series * 4, 0, 1)
                denormalized_width_1 = 87 - processed_width_1 * 87

                # Combine first 9 elements with processed width for out_column1
                out_column1_data = []
                for i, first_9 in enumerate(first_9_elements):
                    if len(first_9) >= 9:
                        combined = np.concatenate(
                            [first_9[:9], [denormalized_width_1.iloc[i]]]
                        )
                    else:
                        combined = np.concatenate(
                            [first_9, [denormalized_width_1.iloc[i]]]
                        )
                    out_column1_data.append(combined.tolist())

                df[out_column1] = out_column1_data

                # Process 2: Calculate relative position and rotation with respect to start
                if n > 0 and len(first_9_elements[0]) >= 9:
                    # Get the first frame as reference - construct 9D input [position + rotation_6d]
                    first_9d = np.array(first_9_elements[0][:9])
                    first_transform = Transform.from_rep(
                        first_9d, from_rep="rotation_6d"
                    )

                    out_column2_data = []
                    for first_9 in first_9_elements:
                        if len(first_9) >= 9:
                            # Construct 9D input [position + rotation_6d]
                            current_9d = np.array(first_9[:9])
                            current_transform = Transform.from_rep(
                                current_9d, from_rep="rotation_6d"
                            )

                            # Calculate relative transform: current * first^(-1)
                            relative_transform = (
                                current_transform * first_transform.inverse()
                            )

                            # Convert back to 9D representation (relative position + relative rotation 6d)
                            relative_9d = relative_transform.to_rep(
                                to_rep="rotation_6d"
                            )

                            out_column2_data.append(relative_9d.tolist())
                        else:
                            out_column2_data.append(
                                [0.0] * 9
                            )  # fallback for relative position + 6D rotation

                    df[out_column2] = out_column2_data
                else:
                    # Fallback for empty or insufficient data
                    df[out_column2] = [[0.0] * 9] * n

                # Process 3: Shift entire action_right forward by forward_frames
                # Binary classification for gripper: >0.1 -> 1.0, else -> 0.0
                processed_width_3 = (width_series > 0.1).astype(float)

                # Debug: Log original vs processed width for first few entries
                if len(processed_width_3) > 0:
                    logging.debug(f"File: {parquet_file.name}")
                    logging.debug(
                        f"Original width (first 5): {width_series.head().tolist()}"
                    )
                    logging.debug(
                        f"Processed width (first 5): {processed_width_3.head().tolist()}"
                    )

                # Create DataFrame for easier shifting of all components
                action_df = pd.DataFrame(
                    first_9_elements, columns=[f"elem_{i}" for i in range(9)]
                )
                action_df["width"] = processed_width_3

                # Shift the entire action_right (all 10 elements) forward by forward_frames
                shifted_action_df = action_df.shift(-forward_frames)

                # Fill the last forward_frames positions with the last values
                if n > forward_frames:
                    last_row = action_df.iloc[-1]
                    for col in shifted_action_df.columns:
                        shifted_action_df.iloc[
                            -forward_frames:, shifted_action_df.columns.get_loc(col)
                        ] = last_row[col]
                else:
                    # If n <= forward_frames, fill all NaN with the last values
                    if n > 0:
                        last_row = action_df.iloc[-1]
                        shifted_action_df = shifted_action_df.fillna(last_row)

                # Debug: Log shift effect
                if len(shifted_action_df) > 0:
                    logging.debug(
                        f"After shift(-{forward_frames}) width (first 5): {shifted_action_df['width'].head().tolist()}"
                    )
                    logging.debug(
                        f"After shift(-{forward_frames}) elem_0 (first 5): {shifted_action_df['elem_0'].head().tolist()}"
                    )

                # Convert back to list format for action_right
                updated_action_right = []
                for i in range(len(shifted_action_df)):
                    row = shifted_action_df.iloc[i]
                    # Reconstruct the 10-element action_right
                    combined = [row[f"elem_{j}"] for j in range(9)] + [row["width"]]
                    updated_action_right.append(combined)

                df["action_right"] = updated_action_right

                df.to_parquet(parquet_file, index=False)
                logging.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logging.error(f"Error processing {parquet_file.name}: {e}")

        logging.info(f"Adding post_process key to info.json")

        # Add feature information to info.json for both output columns
        self._add_feature_to_info(out_column1, shape=[10])
        self._add_feature_to_info(out_column2, shape=[9])

        # Update post_process flag
        self._update_post_process_flag()

        logging.info("Action right processing completed!")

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

        # fixed_tf_to_ee = Transform(
        #     rotation=Rotation.from_euler(
        #         seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
        #     ),
        #     translation=np.zeros(3),
        # )

        # tf_offset_umi = Transform(
        #     rotation=Rotation.identity(),
        #     translation=np.array([-20, 0.0, 0.0]),
        # )

        tf_offset_umi_2 = Transform(
            rotation=Rotation.identity(),
            translation=np.array([0.0, 0.0, -20]),
        )

        # new_action = action * fixed_tf_to_ee.inverse() * tf_offset_umi * fixed_tf_to_ee
        new_action = action * tf_offset_umi_2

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
                        action_array = np.array(action_right[:-1])
                        # Apply the transformation
                        updated_action = self._update_abs_action_right(action_array)
                        updated_action = np.concatenate(
                            [updated_action, [action_right[-1]]]
                        )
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
        "/home/qtus-szx/workspace/junhao_code/projects/robot_data_collection/graph/data/UMI_300_2025-08-13-test",
        force_reprocess=True,
    )

    # Apply abs action_right transformation to all data
    p.apply_abs_action_right_to_all()

    # Offset gripper width from action vector
    p.process_action_right(
        width_idx=-1,
        out_column1=f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}",
        out_column2=f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}_wrt_start",
        forward_frames=8,
    )

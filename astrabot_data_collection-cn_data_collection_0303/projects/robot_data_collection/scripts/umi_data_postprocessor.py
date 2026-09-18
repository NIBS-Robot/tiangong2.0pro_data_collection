"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-06 16:54:55
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-03 19:00:58
FilePath: /rndcode/projects/robot_data_collection/scripts/umi_data_postprocessor.py
Description:
"""

import argparse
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


class UmiDataProcessor:
    def __init__(self):
        self.if_data_was_processed = False
        self.parquet_files = []

    def load_data(self, data_path: str):
        data_path = Path(data_path)
        self.info_file = data_path / "meta" / "info.json"
        self._validate_if_data_was_processed()
        self.parquet_files = sorted(list(data_path.rglob("*.parquet")))
        logging.info(f"Found {len(self.parquet_files)} parquet files")
        logging.info(f"File names: {[f.name for f in self.parquet_files]}")
        return self.parquet_files

    def _validate_if_data_was_processed(self):
        if not self.info_file.exists():
            raise AssertionError(f"No info.json found")
        with open(self.info_file, "r") as f:
            info = json.load(f)

        if info.get("post_process", True):
            self.if_data_was_processed = True
            raise AssertionError(f"Data was already processed")
        else:
            self.if_data_was_processed = False

    def offset_gripper_width_from_action(
        self,
        num_offset_frame: int = 3,
        width_idx: int = -1,
        out_column: str = f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}_gripper_width",
    ):
        """
        Extract the width dimension from the action_right vector and offset it backward by k frames as state.
        Only offset the width, without affecting the pose dimension.
        """
        if not self.parquet_files:
            logging.error("No parquet files loaded. Please call load_data first.")
            return

        if num_offset_frame < 0:
            raise ValueError("num_offset_frame must be >= 0")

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

                # Offset and fill
                k = min(num_offset_frame, max(n - 1, 0))
                prev_series = width_series.shift(k)

                # Fill the first k frames with the first value (or 0)
                first_val = width_series.iloc[0]
                prev_series.iloc[:k] = first_val

                # Denormalize from 0-1 to 110-0
                prev_series = 110 - prev_series * 110

                df[out_column] = prev_series.astype(np.float32)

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--num_offset_frame", type=int, default=3)
    parser.add_argument("--width_idx", type=int, default=-1)
    parser.add_argument("--out_column", type=str, default=f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}_gripper_width")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    p = UmiDataProcessor()

    # Load data
    p.load_data(args.data_path)

    # Offset gripper width from action vector
    p.offset_gripper_width_from_action(
        num_offset_frame=args.num_offset_frame,
        width_idx=args.width_idx,
        out_column=args.out_column,
    )

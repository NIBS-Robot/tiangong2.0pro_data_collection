"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-06 16:54:55
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-10-30 18:03:19
FilePath: /rndcode/projects/robot_data_collection/umi/utils/data_processor.py
Description: Data processor with dataclass-based configuration for optional post-processing
"""

import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from loguru import logger

from robot_common.constants import (
    ACTION_PREFIX,
    # RIGHT_SUFFIX,
    OBS_STATE_PREFIX,
)
from robot_data_collection.umi.utils.ik_solver import IKSolver
from robot_common.utils.transform_util import Transform, Rotation
from robot_data_collection.umi.utils.data_processor_cfg import DataProcessorCfg


class DataProcessor:
    """Refactored data processor with dataclass-based configuration for optional post-processing"""

    def __init__(self, cfg: DataProcessorCfg):
        self.cfg = cfg
        self.if_data_was_processed = False
        self.parquet_files = []
        self.info_file = None
        self.detected_arms = []  # Will store "left", "right", or both

    def load_data(self, data_path: str):
        """Load data from the specified path and validate processing status"""
        data_path = Path(data_path)
        self.info_file = data_path / "meta" / "info.json"
        self._validate_if_data_was_processed()
        self.parquet_files = sorted(list(data_path.rglob("*.parquet")))
        logger.info(f"Found {len(self.parquet_files)} parquet files")
        logger.info(f"File names: {[f.name for f in self.parquet_files]}")

        # Auto-detect available action columns
        self._detect_action_columns()

        return self.parquet_files

    def _detect_action_columns(self):
        """Detect which action columns (action_left, action_right) exist in the data"""
        if not self.parquet_files:
            logger.warning("No parquet files to detect action columns from")
            return

        # Check the first parquet file to see what columns exist
        sample_df = pd.read_parquet(self.parquet_files[0])

        detected = []
        if "action_left" in sample_df.columns:
            detected.append("left")
        if "action_right" in sample_df.columns:
            detected.append("right")

        self.detected_arms = detected
        logger.info(f"Detected action columns: {['action_' + arm for arm in detected]}")

        if not detected:
            logger.warning("No action_left or action_right columns found in data")

    def _get_arms_to_process(self, config_arms: str) -> list:
        """
        Determine which arms to process based on config and detected arms.

        Args:
            config_arms: Configuration value ("left", "right", "both", or "auto")

        Returns:
            List of arms to process (e.g., ["left", "right"])
        """
        if config_arms == "auto":
            return self.detected_arms
        elif config_arms == "both":
            return [arm for arm in ["left", "right"] if arm in self.detected_arms]
        elif config_arms in self.detected_arms:
            return [config_arms]
        else:
            logger.warning(
                f"Requested arm '{config_arms}' not found in data. Detected: {self.detected_arms}"
            )
            return []

    def _validate_if_data_was_processed(self):
        """Validate if data was already processed"""
        if not self.info_file.exists():
            raise AssertionError(f"No info.json found")
        with open(self.info_file, "r") as f:
            info = json.load(f)

        if info.get("post_process", False) and not self.cfg.force_reprocess:
            self.if_data_was_processed = True
            raise AssertionError(
                f"Data was already processed. Use force_reprocess=True to override."
            )
        else:
            self.if_data_was_processed = False

    def process(self, data_path: str):
        """Main processing method that applies all enabled post-processing steps"""
        self.load_data(data_path)

        # Apply action offset transformation if enabled (supports multiple arms)
        if self.cfg.action_offset.enabled:
            arms_to_process = self._get_arms_to_process(self.cfg.action_offset.arms)
            for arm in arms_to_process:
                self.apply_offset_to_action(arm)

        # Apply action relative processing if enabled (supports multiple arms)
        if self.cfg.action_relative_processing.enabled:
            arms_to_process = self._get_arms_to_process(
                self.cfg.action_relative_processing.arms
            )
            for arm in arms_to_process:
                self.process_rel_action(
                    arm=arm,
                    width_idx=self.cfg.action_relative_processing.width_idx,
                    out_column1_template=self.cfg.action_relative_processing.out_column1_template,
                    out_column2_template=self.cfg.action_relative_processing.out_column2_template,
                    forward_frames=self.cfg.action_relative_processing.forward_frames,
                    separate_gripper=self.cfg.action_relative_processing.separate_gripper,
                    gripper_column1_template=self.cfg.action_relative_processing.gripper_column1_template,
                )

        # Apply action absolute processing if enabled (supports multiple arms)
        if self.cfg.action_absolute_processing.enabled:
            arms_to_process = self._get_arms_to_process(
                self.cfg.action_absolute_processing.arms
            )
            for arm in arms_to_process:
                self.process_abs_action(
                    arm=arm,
                    width_idx=self.cfg.action_absolute_processing.width_idx,
                    out_column_template=self.cfg.action_absolute_processing.out_column_template,
                    forward_frames=self.cfg.action_absolute_processing.forward_frames,
                    separate_gripper=self.cfg.action_absolute_processing.separate_gripper,
                    gripper_column_template=self.cfg.action_absolute_processing.gripper_column_template,
                )

        # Apply gripper normalization if enabled
        if self.cfg.gripper_normalization.enabled:
            self.process_gripper_normalization(
                only_flip_action=self.cfg.gripper_normalization.only_flip_action,
                if_binary_state=self.cfg.gripper_normalization.if_binary_state,
                if_binary_action=self.cfg.gripper_normalization.if_binary_action,
                gripper_state_range=self.cfg.gripper_normalization.gripper_state_range,
                gripper_action_range=self.cfg.gripper_normalization.gripper_action_range,
                gripper_action_threshold=self.cfg.gripper_normalization.gripper_action_threshold,
            )

        # Apply ik reachability if enabled
        if self.cfg.ik_reachability.enabled:
            self.process_ik_reachability(
                ik_solver=self.cfg.ik_reachability.ik_solver,
                num_processes=self.cfg.ik_reachability.num_processes,
            )

    def process_gripper_normalization(
        self,
        only_flip_action: bool = False,
        if_binary_state: bool = False,
        if_binary_action: bool = True,
        gripper_state_range: tuple = (0, 85),
        gripper_action_range: tuple = (0, 1),
        gripper_action_threshold: float = 0.7,
    ):
        """
        Binary classification for gripper state and action. (if_binary_state and if_binary_action)
        Auto search "ACTION_PREFIX" and "OBS_STATE_PREFIX" at data.

        Note:
        - Action is reversed: larger action value -> smaller gripper width
        - State is direct: larger state value -> larger gripper width
        """
        if not self.parquet_files:
            logger.error("No parquet files loaded. Please call load_data first.")
            return

        state_min, state_max = gripper_state_range
        action_min, action_max = gripper_action_range

        for parquet_file in tqdm(
            self.parquet_files, desc="Processing gripper normalization"
        ):
            try:
                df = pd.read_parquet(parquet_file)

                # Automatically identify action and state columns
                action_columns = [
                    col for col in df.columns if col.startswith(ACTION_PREFIX)
                ]
                state_columns = [
                    col for col in df.columns if col.startswith(OBS_STATE_PREFIX)
                ]

                if not action_columns and not state_columns:
                    logger.warning(
                        f"No action or state columns found in {parquet_file}"
                    )
                    continue

                modified = False

                # Process action columns
                for col in action_columns:
                    if col not in df.columns:
                        continue

                    # Extract gripper width from action (last element)
                    def _process_action_gripper(x):
                        if isinstance(x, (list, tuple, np.ndarray)):
                            action_array = np.array(x)
                            if len(action_array) == 0:
                                return x

                            # Extract width (last element)
                            width = float(action_array[-1])

                            if only_flip_action:
                                action_array[-1] = 1.0 - width
                            elif if_binary_action:
                                # Binary classification for action
                                # Since action is reversed (large action -> small width),
                                # we check if action < threshold (meaning gripper is open/wide)
                                # Typically, action values are normalized to [0, 1]
                                # action < 0.5 means gripper is open (width is large)
                                # action >= 0.5 means gripper is closed (width is small)
                                binary_width = (
                                    1.0 if width < gripper_action_threshold else 0.0
                                )
                                action_array[-1] = binary_width
                            else:
                                # Normalize action to [0, 1] range if not already
                                normalized_width = np.clip(
                                    (width - action_min) / (action_max - action_min),
                                    0,
                                    1,
                                )
                                action_array[-1] = normalized_width

                            return action_array.tolist()
                        else:
                            # Scalar case (single gripper value)
                            width = float(x)
                            if if_binary_action:
                                return 0.0 if width < 0.5 else 1.0
                            else:
                                return np.clip(
                                    (width - action_min) / (action_max - action_min),
                                    0,
                                    1,
                                )

                    df[col] = df[col].apply(_process_action_gripper)
                    modified = True
                    logger.info(
                        f"Processed action column: {col} (binary={if_binary_action})"
                    )

                # Process state columns
                for col in state_columns:
                    if col not in df.columns:
                        continue

                    # Extract gripper width from state (last element)
                    # Note: state is derived from action and is already in [0, 1] range
                    def _process_state_gripper(x):
                        if isinstance(x, (list, tuple, np.ndarray)):
                            state_array = np.array(x)
                            if len(state_array) == 0:
                                return x

                            # Extract width (last element) - already in [0, 1] range
                            # First denormalize by multiplying with state_max
                            width = float(state_array[-1]) * state_max

                            if if_binary_state:
                                # Binary classification for state
                                # Since state is direct (large state -> large width),
                                # we check if state > threshold (meaning gripper is open/wide)
                                # Use middle of range as threshold
                                threshold = (state_min + state_max) / 2
                                binary_width = 1.0 if width > threshold else 0.0
                                state_array[-1] = binary_width
                            else:
                                # Normalize state to [0, 1] range
                                normalized_width = np.clip(
                                    (width - state_min) / (state_max - state_min), 0, 1
                                )
                                state_array[-1] = normalized_width

                            return state_array.tolist()
                        else:
                            # Scalar case (single gripper value)
                            # First denormalize by multiplying with state_max
                            width = float(x) * state_max
                            if if_binary_state:
                                threshold = (state_min + state_max) / 2
                                return 1.0 if width > threshold else 0.0
                            else:
                                return np.clip(
                                    (width - state_min) / (state_max - state_min), 0, 1
                                )

                    df[col] = df[col].apply(_process_state_gripper)
                    modified = True
                    logger.info(
                        f"Processed state column: {col} (binary={if_binary_state})"
                    )

                if modified:
                    df.to_parquet(parquet_file, index=False)
                    logger.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logger.error(
                    f"Error processing gripper normalization in {parquet_file.name}: {e}"
                )

        logger.info("Gripper normalization completed!")

        # Update post_process flag
        self._update_post_process_flag()

    def process_abs_action(
        self,
        arm: str,
        width_idx: int = -1,
        out_column_template: str = f"{OBS_STATE_PREFIX}_{{suffix}}",
        forward_frames: int = 10,
        separate_gripper: bool = False,
        gripper_column_template: str = f"{OBS_STATE_PREFIX}_gripper_{{suffix}}",
    ):
        """
        Process absolute action for a specific arm (left or right).
        1. forward frames action and overwrite action
        2. change action key to out_column (or split into state + gripper columns if separate_gripper=True)

        Args:
            arm: Which arm to process ("left" or "right")
            width_idx: Index of gripper width in action array
            out_column_template: Template for column name for state (9D if separated, 10D otherwise)
            forward_frames: Number of frames to shift forward
            separate_gripper: If True, split state (9D) and gripper (1D) into separate columns
            gripper_column_template: Template for column name for gripper when separated
        """
        if not self.parquet_files:
            logger.error("No parquet files loaded. Please call load_data first.")
            return

        if forward_frames < 0:
            raise ValueError("forward_frames must be >= 0")

        action_col = f"action_{arm}"
        out_column = out_column_template.format(suffix=arm)
        gripper_column = gripper_column_template.format(suffix=arm)

        for parquet_file in tqdm(
            self.parquet_files, desc=f"Processing absolute {action_col}"
        ):
            try:
                df = pd.read_parquet(parquet_file)

                if action_col not in df.columns:
                    logger.warning(f"No {action_col} column found in {parquet_file}")
                    continue

                n = len(df)
                if n == 0:
                    if separate_gripper:
                        df[out_column] = []
                        df[gripper_column] = []
                    else:
                        df[out_column] = []
                    df.to_parquet(parquet_file, index=False)
                    continue

                # Step 1: Save current action, potentially splitting state and gripper
                if separate_gripper:
                    # Split into state (9D) and gripper (1D)
                    def _split_action(x):
                        if isinstance(x, (list, tuple, np.ndarray)):
                            action_array = np.array(x)
                            state = action_array[:9].tolist()  # First 9 elements
                            gripper = float(action_array[width_idx])  # Last element
                            return state, gripper
                        else:
                            return [x], float(x)

                    split_data = df[action_col].apply(_split_action)
                    df[out_column] = split_data.apply(lambda x: x[0])
                    df[gripper_column] = split_data.apply(lambda x: x[1])
                else:
                    # Keep as 10D combined
                    df[out_column] = df[action_col].copy()

                # Step 2: Shift action forward by forward_frames
                # Use pandas shift with negative value to shift forward in time
                shifted_action = df[action_col].shift(-forward_frames)

                # Fill the last forward_frames positions with the last valid value
                if n > forward_frames:
                    last_action = df[action_col].iloc[-1]
                    for i in range(n - forward_frames, n):
                        shifted_action.iloc[i] = last_action
                else:
                    # If n <= forward_frames, fill all NaN with the last value
                    if n > 0:
                        last_action = df[action_col].iloc[-1]
                        shifted_action = shifted_action.fillna(last_action)

                # Overwrite action with shifted version
                df[action_col] = shifted_action

                df.to_parquet(parquet_file, index=False)
                logger.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logger.error(f"Error processing {parquet_file.name}: {e}")

        logger.info(f"Adding post_process key to info.json")

        # Add feature information to info.json
        if separate_gripper:
            # Add separate features for state (9D) and gripper (1D)
            self._add_feature_to_info(out_column, shape=[9], rep="rotation_6d")
            self._add_feature_to_info(gripper_column, shape=[1], rep=None)
            logger.info(f"Split into {out_column} (9D) and {gripper_column} (1D)")
        else:
            # Add combined feature (10D)
            self._add_feature_to_info(out_column, shape=[10], rep="rotation_6d")

        # Update post_process flag
        self._update_post_process_flag()

        logger.info(f"Absolute action {arm} processing completed!")

    def process_rel_action(
        self,
        arm: str,
        width_idx: int = -1,
        out_column1_template: str = f"{OBS_STATE_PREFIX}_{{suffix}}",
        out_column2_template: str = f"{OBS_STATE_PREFIX}_{{suffix}}_wrt_start",
        forward_frames: int = 10,
        separate_gripper: bool = False,
        gripper_column1_template: str = f"{OBS_STATE_PREFIX}_gripper_{{suffix}}",
    ):
        """
        Process relative action for a specific arm (left or right).
        1. The action previous 9 element remain unchanged; the last element is the width value, multiply by 4, clip to 0-1, denormalize to 0-87；these assign to same timestamp as out_column1 (or split if separate_gripper=True)
        2. Calculate relative position [0:3] and relative rotation 6d [3:9] with respect to the start of the sequence, combine as relative position + relative rotation 6d (9 elements total), assign to same timestamp as out_column2
        3. Binary classify the width value (>0.1 -> 1.0, else -> 0.0), shift the entire action sequence (all 10 elements) forward by forward_frames and overwrite action

        Args:
            arm: Which arm to process ("left" or "right")
            width_idx: Index of gripper width in action array
            out_column1_template: Template for column name for state (9D if separated, 10D otherwise)
            out_column2_template: Template for column name for relative state (always 9D)
            forward_frames: Number of frames to shift forward
            separate_gripper: If True, split state (9D) and gripper (1D) into separate columns
            gripper_column1_template: Template for column name for gripper when separated
        """
        if not self.parquet_files:
            logger.error("No parquet files loaded. Please call load_data first.")
            return

        if forward_frames < 0:
            raise ValueError("forward_frames must be >= 0")

        action_col = f"action_{arm}"
        out_column1 = out_column1_template.format(suffix=arm)
        out_column2 = out_column2_template.format(suffix=arm)
        gripper_column1 = gripper_column1_template.format(suffix=arm)

        for parquet_file in tqdm(self.parquet_files, desc=f"Processing {action_col}"):
            try:
                df = pd.read_parquet(parquet_file)

                if action_col not in df.columns:
                    logger.warning(f"No {action_col} column found in {parquet_file}")
                    continue

                n = len(df)
                if n == 0:
                    df[out_column1] = []
                    df[out_column2] = []
                    if separate_gripper:
                        df[gripper_column1] = []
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
                action_components = df[action_col].apply(_get_action_components)

                # Separate the first 9 elements and width values
                first_9_elements = [comp[0] for comp in action_components]
                width_series = pd.Series([comp[1] for comp in action_components])

                # Process 1: Keep first 9 elements unchanged, process width (multiply by 4, clip, denormalize)
                processed_width_1 = np.clip(width_series * 4, 0, 1)
                denormalized_width_1 = 87 - processed_width_1 * 87

                # Create output for out_column1 based on separate_gripper flag
                if separate_gripper:
                    # Save only 9D state to out_column1
                    out_column1_data = []
                    for i, first_9 in enumerate(first_9_elements):
                        if len(first_9) >= 9:
                            out_column1_data.append(first_9[:9].tolist())
                        else:
                            out_column1_data.append(first_9.tolist())
                    df[out_column1] = out_column1_data

                    # Save gripper separately to gripper_column1
                    df[gripper_column1] = denormalized_width_1.tolist()
                else:
                    # Combine first 9 elements with processed width for out_column1 (10D)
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

                # Process 3: Shift entire action forward by forward_frames
                # Binary classification for gripper: >0.1 -> 1.0, else -> 0.0
                processed_width_3 = (width_series > 0.1).astype(float)

                # Debug: Log original vs processed width for first few entries
                if len(processed_width_3) > 0:
                    logger.debug(f"File: {parquet_file.name}")
                    logger.debug(
                        f"Original width (first 5): {width_series.head().tolist()}"
                    )
                    logger.debug(
                        f"Processed width (first 5): {processed_width_3.head().tolist()}"
                    )

                # Create DataFrame for easier shifting of all components
                action_df = pd.DataFrame(
                    first_9_elements, columns=[f"elem_{i}" for i in range(9)]
                )
                action_df["width"] = processed_width_3

                # Shift the entire action (all 10 elements) forward by forward_frames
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
                    logger.debug(
                        f"After shift(-{forward_frames}) width (first 5): {shifted_action_df['width'].head().tolist()}"
                    )
                    logger.debug(
                        f"After shift(-{forward_frames}) elem_0 (first 5): {shifted_action_df['elem_0'].head().tolist()}"
                    )

                # Convert back to list format for action
                updated_action = []
                for i in range(len(shifted_action_df)):
                    row = shifted_action_df.iloc[i]
                    # Reconstruct the 10-element action
                    combined = [row[f"elem_{j}"] for j in range(9)] + [row["width"]]
                    updated_action.append(combined)

                df[action_col] = updated_action

                df.to_parquet(parquet_file, index=False)
                logger.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logger.error(f"Error processing {parquet_file.name}: {e}")

        logger.info(f"Adding post_process key to info.json")

        # Add feature information to info.json for output columns
        if separate_gripper:
            # out_column1: [position(3) + rotation_6d(6)] = 9 elements
            self._add_feature_to_info(out_column1, shape=[9], rep="rotation_6d")
            # gripper_column1: [gripper(1)] = 1 element
            self._add_feature_to_info(gripper_column1, shape=[1], rep=None)
            logger.info(f"Split into {out_column1} (9D) and {gripper_column1} (1D)")
        else:
            # out_column1: [position(3) + rotation_6d(6) + gripper(1)] = 10 elements
            self._add_feature_to_info(out_column1, shape=[10], rep="rotation_6d")

        # out_column2: [relative_position(3) + relative_rotation_6d(6)] = 9 elements (always 9D)
        self._add_feature_to_info(out_column2, shape=[9], rep="rotation_6d")

        # Update post_process flag
        self._update_post_process_flag()

        logger.info(f"Relative action {arm} processing completed!")

    def _add_feature_to_info(
        self,
        feature_name: str,
        dtype: str = "float32",
        shape: list = [1],
        names=None,
        rep: str = None,
    ):
        """
        Add feature information to info.json

        Args:
            feature_name: Name of the feature
            dtype: Data type of the feature
            shape: Shape of the feature
            names: Names of the dimensions
            rep: Representation type (e.g., "rotation_6d", "euler", etc.)
        """
        with open(self.info_file, "r") as f:
            info = json.load(f)

        feature_info = {
            "dtype": dtype,
            "shape": shape,
            "names": names,
        }

        # Add rep field if provided
        if rep is not None:
            feature_info["rep"] = rep

        info["features"][feature_name] = feature_info

        with open(self.info_file, "w") as f:
            json.dump(info, f, indent=4)

        logger.info(f"Added feature '{feature_name}' to info.json (rep={rep})")

    def _update_post_process_flag(self):
        """
        Update the post_process flag in info.json to True.
        """
        with open(self.info_file, "r") as f:
            info = json.load(f)

        info["post_process"] = True

        with open(self.info_file, "w") as f:
            json.dump(info, f, indent=4)

        logger.info("Updated post_process flag to True in info.json")

    def _update_offset_to_action(self, action: np.ndarray):
        """
        Update the action column by applying an offset transformation.
        """
        action = Transform.from_rep(action, from_rep="rotation_6d")

        tf_offset = Transform(
            rotation=Rotation.identity(),
            translation=np.array(
                [
                    self.cfg.action_offset.x_offset,
                    self.cfg.action_offset.y_offset,
                    self.cfg.action_offset.z_offset,
                ]
            ),
        )
        new_action = action * tf_offset
        new_action = new_action.to_rep(to_rep="rotation_6d")

        return np.array(new_action)

    def apply_offset_to_action(self, arm: str):
        """
        Apply the offset transformation to all action data for a specific arm.

        Args:
            arm: Which arm to process ("left" or "right")
        """
        if not self.parquet_files:
            logger.error("No parquet files loaded. Please call load_data first.")
            return

        action_col = f"action_{arm}"

        for parquet_file in tqdm(
            self.parquet_files, desc=f"Applying offset to {action_col} transformation"
        ):
            try:
                df = pd.read_parquet(parquet_file)

                if action_col not in df.columns:
                    logger.warning(f"No {action_col} column found in {parquet_file}")
                    continue

                n = len(df)
                if n == 0:
                    df.to_parquet(parquet_file, index=False)
                    continue

                # Apply the transformation to each action
                def _update_action_row(row):
                    action = row[action_col]
                    if isinstance(action, (list, tuple, np.ndarray)):
                        # Convert to numpy array if it's not already
                        action_array = np.array(action[:-1])
                        # Apply the transformation
                        updated_action = self._update_offset_to_action(action_array)
                        updated_action = np.concatenate([updated_action, [action[-1]]])
                        return updated_action.tolist()
                    else:
                        # If it's already a scalar, return as is
                        return action

                # Apply the update to action column
                df[action_col] = df.apply(_update_action_row, axis=1)

                df.to_parquet(parquet_file, index=False)
                logger.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logger.error(f"Error processing {parquet_file.name}: {e}")

        logger.info(f"Offset to {action_col} transformation completed!")

        # Update post_process flag
        self._update_post_process_flag()

    def process_ik_reachability(self, ik_solver: IKSolver, num_processes: int = 5):
        """
        Process the ik reachability of the data.
        """
        pass


if __name__ == "__main__":
    # init processor
    cfg = DataProcessorCfg()
    processor = DataProcessor(cfg)

    # Process data with all enabled methods
    processor.process(
        "/home/qtus-szx/workspace/junhao_code/projects/robot_data_collection/graph/data/UMI_300_2025-08-13-test"
    )

"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-24 12:02:49
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-12-05 16:43:41
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/data_preprocessor.py
Description:

"""

from __future__ import annotations

import cv2
import json
import shutil
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from loguru import logger
from datetime import datetime
# from collections import defaultdict
# from concurrent.futures import ThreadPoolExecutor, as_completed

from robot_common.utils.transform_util import Transform
from robot_data_collection.umi.dataset.configs.data_preprocessor_cfg import (
    DataPreProcessorCfg,
)
from robot_data_collection.umi.hardware import QuestUmi
from robot_data_collection.umi.utils.gripper_detector import (
    GripperDetector,
    # GripperDetectionConfig,
)
from robot_data_collection.umi.utils.time_aligned_buffer import TimeAlignedBuffer


class DataPreProcessor:
    """Data preprocessor for UMI dataset

    Converts offline recorded UMI data to adjusted LeRobot format.

    Processing Pipeline:
    1. Frame alignment: Aligns timestamps across multiple data sources
    2. Gripper width detection: Detects gripper width from wrist camera images
    3. Action format conversion: Converts 7D actions to 10D with gripper
    4. Metadata generation: Generates info.json and updates episodes.jsonl
    """

    def __init__(self, cfg: DataPreProcessorCfg):
        self.cfg = cfg
        self.data_path = Path()
        self.parquet_files = []
        self.episodes_metadata = []
        self.tasks_metadata = {}
        self.global_frame_counter = 0

        # Gripper detectors for left and right arms
        self.gripper_detectors = {}
        if self.cfg.gripper_detection.enabled:
            self._initialize_gripper_detectors()

    def _initialize_gripper_detectors(self):
        """Initialize gripper detectors for actions with gripper"""
        for idx, quest_umi_type in enumerate(
            self.cfg.gripper_detection.quest_umi_types
        ):
            quest_umi_class = QuestUmi.get_choice_class(quest_umi_type)
            quest_umi = quest_umi_class()
            detector = GripperDetector.from_quest_umi(
                quest_umi, self.cfg.gripper_detection.gripper_detection_config
            )
            action_key = self.cfg.gripper_detection.action_keys_with_gripper[idx]
            camera_key = self.cfg.gripper_detection.camera_keys_for_gripper[idx]
            self.gripper_detectors[action_key] = {
                "detector": detector,
                "camera_key": camera_key,
                "quest_umi": quest_umi,
            }
            logger.info(
                f"Initialized gripper detector for {action_key} with camera {camera_key}"
            )

    def process(self, data_path: str):
        """Process the offline UMI data

        Args:
            data_path: Path to the offline UMI data directory

        Processing Steps:
        0. Convert raw data format (parse string timestamps and actions)
        1. Load and validate dataset
        2. Detect gripper width from images (before alignment, based on original video frames)
        3. Align timestamps across data sources (interpolates both actions and gripper data)
        4. Convert action format from 7D to 10D (combines action + gripper)
        5. Generate metadata
        """
        self.data_path = Path(data_path)
        logger.info(f"Processing offline UMI data at {self.data_path}")

        # Reset global frame counter
        self.global_frame_counter = 0

        # Load dataset
        self._load_dataset()

        # Process each episode
        for parquet_file in tqdm(self.parquet_files, desc="Processing episodes"):
            episode_idx = self._extract_episode_index(parquet_file)
            logger.info(f"Processing episode {episode_idx}")

            # Load parquet data
            df = pd.read_parquet(parquet_file)

            # Step 0: Convert raw data format (parse strings)
            df = self._convert_raw_data_format(df, episode_idx)

            # Step 0.5: Add metadata columns (episode_index, index, task_id, skill_id, etc.)
            df = self._add_metadata_columns(df, episode_idx)

            # Step 1: Detect gripper width from videos BEFORE frame alignment
            # This ensures gripper detection uses the original frame count matching the video
            if self.cfg.gripper_detection.enabled:
                df = self._detect_gripper_widths(df, episode_idx)

            # Step 2: Frame alignment (interpolates actions and gripper data together)
            original_frame_count = len(df)
            if self.cfg.frame_alignment.enabled:
                df = self._align_frames(df, episode_idx)

            # If frame count changed after alignment, recalculate global index
            if len(df) != original_frame_count:
                # Recalculate global frame counter for this episode
                # Subtract the old count and add the new count
                self.global_frame_counter -= original_frame_count
                df["index"] = np.arange(
                    self.global_frame_counter, self.global_frame_counter + len(df)
                )
                self.global_frame_counter += len(df)
                logger.info(
                    f"Episode {episode_idx}: Frame count changed from {original_frame_count} to {len(df)}, recalculated global index"
                )
            elif "index" not in df.columns:
                # If index column is missing (e.g., after interpolation), recreate it
                df["index"] = np.arange(
                    self.global_frame_counter - len(df), self.global_frame_counter
                )
                logger.debug(f"Episode {episode_idx}: Recreated index column")

            # Step 3: Convert action format (combine 7D actions with gripper data)
            if self.cfg.action_conversion.enabled:
                df = self._convert_actions_with_gripper_data(df, episode_idx)

            # Verify required columns exist before saving
            required_cols = [
                "timestamp",
                "frame_index",
                "episode_index",
                "index",
                "task_index",
                "task_id",
                "skill_id",
            ]
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                logger.error(
                    f"Episode {episode_idx}: Missing required columns: {missing_cols}"
                )
                logger.info(f"Available columns: {df.columns.tolist()}")

            # Save processed parquet
            df.to_parquet(parquet_file, index=False)
            logger.info(f"Saved processed episode {episode_idx} with {len(df)} frames")

        # Step 4: Generate metadata
        if self.cfg.metadata_generation.enabled:
            self._generate_metadata()

        logger.info("Data preprocessing completed successfully")

    def _load_dataset(self):
        """Load offline dataset and validate structure"""
        if not self.data_path.exists():
            raise AssertionError(f"Data path {self.data_path} does not exist")

        # Find all parquet files
        self.parquet_files = sorted(list(self.data_path.glob("data/**/*.parquet")))
        if not self.parquet_files:
            raise AssertionError(f"No parquet files found at {self.data_path}")

        logger.info(f"Found {len(self.parquet_files)} parquet files")

        # Load episodes metadata
        episodes_path = self.data_path / "meta" / "episodes.jsonl"
        if episodes_path.exists():
            with open(episodes_path, "r") as f:
                for line in f:
                    self.episodes_metadata.append(json.loads(line))
            logger.info(f"Loaded {len(self.episodes_metadata)} episodes metadata")
        else:
            logger.warning("No episodes.jsonl found, will generate from parquet files")

        # Load tasks metadata
        tasks_path = self.data_path / "meta" / "tasks.jsonl"
        if tasks_path.exists():
            with open(tasks_path, "r") as f:
                for line in f:
                    task_data = json.loads(line)
                    self.tasks_metadata[task_data["task_index"]] = task_data["task"]
            logger.info(f"Loaded {len(self.tasks_metadata)} tasks metadata")

    def _extract_episode_index(self, parquet_file: Path) -> int:
        """Extract episode index from parquet filename"""
        # Format: episode-XXXXXX.parquet or episode_XXXXXX.parquet
        filename = parquet_file.stem
        if "-" in filename:
            return int(filename.split("-")[-1])
        else:
            return int(filename.split("_")[-1])

    def _add_metadata_columns(self, df: pd.DataFrame, episode_idx: int) -> pd.DataFrame:
        """Add metadata columns to dataframe

        Adds:
        - episode_index: Episode index
        - index: Global frame index
        - frame_index: Local frame index within episode
        - task_index: Task index from tasks metadata
        - task_id: Task ID string
        - skill_id: Skill ID string (per-frame if available, otherwise episode-level)
        """
        num_frames = len(df)

        # Add episode_index column
        df["episode_index"] = episode_idx

        # Add global index column
        df["index"] = np.arange(
            self.global_frame_counter, self.global_frame_counter + num_frames
        )
        self.global_frame_counter += num_frames

        # Add frame_index if not present
        if "frame_index" not in df.columns:
            df["frame_index"] = np.arange(num_frames)

        # Get episode metadata
        if episode_idx < len(self.episodes_metadata):
            episode_meta = self.episodes_metadata[episode_idx]

            # Add task_id (first task in the list)
            tasks = episode_meta.get("tasks", [])
            task_id = tasks[0] if tasks else ""
            df["task_id"] = task_id

            # Find task_index from tasks_metadata (search by matching task name)
            task_index = 0  # Default to 0
            for idx, task_name in self.tasks_metadata.items():
                if task_name == task_id:
                    task_index = idx
                    break
            df["task_index"] = task_index

            # Add skill_id from frame_labels
            frame_labels = episode_meta.get("frame_labels", {})
            skill_info = frame_labels.get("skill", {})
            skill_sequence = skill_info.get("skill_sequence", [])

            # Use first skill as default for all frames in this episode
            # (frame-level skill assignment would require breakpoint information)
            skill_id = skill_sequence[0] if skill_sequence else ""
            df["skill_id"] = skill_id
        else:
            # No metadata available, use defaults
            df["task_id"] = ""
            df["task_index"] = 0  # Default to 0 instead of -1
            df["skill_id"] = ""
            logger.warning(
                f"No metadata found for episode {episode_idx}, using default values"
            )

        return df

    def _convert_raw_data_format(
        self, df: pd.DataFrame, episode_idx: int
    ) -> pd.DataFrame:
        """Convert raw data format to standard format

        Handles:
        1. String timestamp -> float timestamp (relative seconds)
        2. String action arrays -> parsed numeric arrays
        3. Remove unnecessary columns (e.g., action_head)

        Input format:
        - timestamp: "2025-11-20 21-26-45.961623"
        - action_right/left: "[x,y,z,qw,qx,qy,qz]" (string)

        Output format:
        - timestamp: 0.0, 0.033, ... (float, relative seconds)
        - action_right/left: [x,y,z,qw,qx,qy,qz] (list)
        """
        # Parse timestamp strings to datetime and convert to relative seconds
        if "timestamp" in df.columns and isinstance(df["timestamp"].iloc[0], str):
            # Parse timestamp strings
            timestamps = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S.%f")
            # Convert to relative seconds from episode start
            start_time = timestamps.iloc[0]
            df["timestamp"] = (
                (timestamps - start_time).dt.total_seconds().astype(np.float32)
            )
            logger.info(f"Converted {len(df)} timestamp strings to relative seconds")

        # Parse action strings to numeric arrays
        for col in df.columns:
            if col.startswith("action_") and isinstance(df[col].iloc[0], str):
                # Parse string arrays like "[x,y,z,qx,qy,qz,qw]"
                # Convert xyz from meters to millimeters (quaternion already in correct order)
                df[col] = df[col].apply(self._parse_action_string)
                logger.info(f"Parsed {col}: xyz converted from meters to millimeters")

        # Ensure we have required columns
        all_action_keys = (
            self.cfg.gripper_detection.action_keys_with_gripper
            + self.cfg.gripper_detection.action_keys_without_gripper
        )
        required_cols = ["timestamp"] + all_action_keys
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            logger.warning(f"Missing required columns: {missing_cols}")

        return df

    def _parse_action_string(self, action_str: str) -> list[float]:
        """Parse action string to list of floats and convert units

        Input format: "[x,y,z,qx,qy,qz,qw]" (string, xyz in meters)
        Output format: [x,y,z,qx,qy,qz,qw] (list, xyz in millimeters)

        Conversions:
        1. xyz: meters -> millimeters (multiply by 1000)

        Note: Quest data is already in [qx,qy,qz,qw] format, no reordering needed
        """
        if isinstance(action_str, str):
            # Remove brackets and split by comma
            action_str = action_str.strip("[]")
            values = [float(v.strip()) for v in action_str.split(",")]

            # Process 7D action [xyz, quat]
            if len(values) == 7:
                # Convert xyz from meters to millimeters
                xyz = [v * 1000.0 for v in values[:3]]
                quat = values[3:7]
                values = xyz + quat

            return values
        elif isinstance(action_str, (list, np.ndarray)):
            # Already parsed
            return action_str if isinstance(action_str, list) else action_str.tolist()
        else:
            logger.warning(f"Unexpected action type: {type(action_str)}")
            return [0.0] * 7  # Return default 7D action

    def _align_frames(self, df: pd.DataFrame, episode_idx: int) -> pd.DataFrame:
        """Align timestamps across multiple data sources using TimeAlignedBuffer

        Uses episode metadata (start_timestamp, stop_timestamp, skill_switching_timestamps)
        to align frames from different sources.
        """
        if episode_idx >= len(self.episodes_metadata):
            logger.warning(f"No metadata for episode {episode_idx}, skipping alignment")
            return df

        episode_meta = self.episodes_metadata[episode_idx]

        # Parse timestamps from metadata
        start_ts_str = episode_meta.get("start_timestamp", "")
        stop_ts_str = episode_meta.get("stop_timestamp", "")

        if not start_ts_str or not stop_ts_str:
            logger.warning(
                f"Episode {episode_idx} missing timestamps, skipping alignment"
            )
            return df

        # Convert timestamp strings to datetime objects
        start_ts = datetime.strptime(start_ts_str, "%Y-%m-%d %H-%M-%S.%f")
        stop_ts = datetime.strptime(stop_ts_str, "%Y-%m-%d %H-%M-%S.%f")

        # Calculate episode duration and expected number of frames
        duration = (stop_ts - start_ts).total_seconds()
        expected_frames = int(duration * self.cfg.frame_alignment.fps)

        logger.info(
            f"Episode {episode_idx}: duration={duration:.2f}s, expected_frames={expected_frames}, actual_frames={len(df)}"
        )

        # Skip alignment if not needed
        if (
            not self.cfg.frame_alignment.interpolate_missing
            or len(df) == expected_frames
        ):
            return df

        # Use TimeAlignedBuffer for robust alignment
        buffer = TimeAlignedBuffer(
            target_fps=self.cfg.frame_alignment.fps,
            tolerance_s=self.cfg.frame_alignment.tolerance_s,
        )

        # Add timestamp column if not present
        if "timestamp" not in df.columns:
            if len(df) > 0:
                df["timestamp"] = np.linspace(0, duration, len(df))

        # Only add columns that need temporal alignment (actions and gripper data)
        # Metadata columns (task_id, skill_id, etc.) should NOT be interpolated
        alignable_columns = []
        for col in df.columns:
            # Skip metadata columns that should not be interpolated
            if col in [
                "timestamp",
                "frame_index",
                "episode_index",
                "index",
                "task_id",
                "skill_id",
                "task_index",
            ]:
                continue

            # Only align action columns and gripper columns
            if col.startswith("action_") or col.startswith("gripper_"):
                alignable_columns.append(col)
                buffer.add_stream(col)
                buffer.add_batch(col, df["timestamp"].tolist(), df[col].tolist())

        # Align all streams
        aligned_data = buffer.align_all(
            num_workers=self.cfg.frame_alignment.num_workers
        )

        if not aligned_data:
            logger.warning(
                f"Episode {episode_idx}: No data aligned, returning original"
            )
            return df

        # Reconstruct DataFrame from aligned data
        new_df = pd.DataFrame()

        # Add aligned columns (actions and gripper data)
        for stream_name, (timestamps, values) in aligned_data.items():
            new_df[stream_name] = values

        # Add timestamp and frame_index from aligned data
        first_timestamps = list(aligned_data.values())[0][0]
        new_df["timestamp"] = first_timestamps
        new_df["frame_index"] = np.arange(len(first_timestamps))

        # Copy metadata columns (same value for all frames in an episode)
        metadata_cols = ["episode_index", "task_index", "task_id", "skill_id"]
        for col in metadata_cols:
            if col in df.columns:
                new_df[col] = df[col].iloc[0]

        logger.debug(
            f"Episode {episode_idx}: Aligned {len(alignable_columns)} columns, "
            f"copied {len(metadata_cols)} metadata columns"
        )

        return new_df

    def _detect_gripper_widths(
        self, df: pd.DataFrame, episode_idx: int
    ) -> pd.DataFrame:
        """Detect gripper width from videos and store as separate columns

        This should be called BEFORE frame alignment to ensure frame count matches video.
        Adds gripper_width and gripper_action columns for each arm.
        """
        video_dir = self.data_path / "videos"
        chunk_idx = episode_idx // 1000

        # Detect gripper for each arm
        for action_key, detector_info in self.gripper_detectors.items():
            if action_key not in df.columns:
                logger.warning(
                    f"Action key {action_key} not found in dataframe, skipping gripper detection"
                )
                continue

            detector = detector_info["detector"]
            camera_key = detector_info["camera_key"]

            # Find video file for this camera
            video_path = (
                video_dir
                / f"chunk-{chunk_idx:03d}"
                / camera_key
                / f"episode-{episode_idx:06d}.mp4"
            )
            if not video_path.exists():
                # Try alternative naming
                video_path = (
                    video_dir
                    / f"chunk-{chunk_idx:03d}"
                    / camera_key
                    / f"episode_{episode_idx:06d}.mp4"
                )

            # Generate column names for gripper data
            gripper_width_col = f"gripper_width_{action_key.split('_')[-1]}"
            gripper_action_col = f"gripper_action_{action_key.split('_')[-1]}"

            if not video_path.exists():
                logger.warning(
                    f"Video file not found: {video_path}, using default gripper values"
                )
                df[gripper_width_col] = (
                    detector.interpolator.config.default_gripper_state
                )
                df[gripper_action_col] = 0.5
            else:
                # Read video and detect gripper width for each frame
                # Get video info first to check frame count
                cap = cv2.VideoCapture(str(video_path))
                video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                video_fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()

                parquet_frame_count = len(df)

                # Check if video and parquet frame counts match
                if video_frame_count != parquet_frame_count:
                    logger.warning(
                        f"Frame count mismatch for {camera_key}: "
                        f"video={video_frame_count}, parquet={parquet_frame_count}, "
                        f"video_fps={video_fps:.1f}"
                    )

                # Detect gripper from video
                gripper_widths, gripper_actions = self._detect_gripper_from_video(
                    video_path, detector, video_frame_count
                )

                # Align gripper data to parquet frames using interpolation
                if len(gripper_widths) != parquet_frame_count:
                    logger.info(
                        f"Interpolating gripper data from {len(gripper_widths)} to {parquet_frame_count} frames"
                    )
                    gripper_widths = self._interpolate_gripper_data(
                        gripper_widths, parquet_frame_count
                    )
                    gripper_actions = self._interpolate_gripper_data(
                        gripper_actions, parquet_frame_count
                    )

                df[gripper_width_col] = gripper_widths
                df[gripper_action_col] = gripper_actions
                logger.info(
                    f"Detected gripper for {action_key}: added columns {gripper_width_col}, {gripper_action_col}"
                )

        return df

    def _interpolate_gripper_data(
        self, gripper_data: list[float], target_frames: int
    ) -> list[float]:
        """Interpolate gripper data to match target frame count

        Args:
            gripper_data: Original gripper data
            target_frames: Target number of frames

        Returns:
            Interpolated gripper data
        """
        if len(gripper_data) == target_frames:
            return gripper_data

        # Create source and target indices
        source_indices = np.linspace(0, len(gripper_data) - 1, len(gripper_data))
        target_indices = np.linspace(0, len(gripper_data) - 1, target_frames)

        # Interpolate
        interpolated = np.interp(target_indices, source_indices, gripper_data)

        return interpolated.tolist()

    def _convert_actions_with_gripper_data(
        self, df: pd.DataFrame, episode_idx: int
    ) -> pd.DataFrame:
        """Convert action format using pre-detected gripper data

        This should be called AFTER frame alignment.
        Reads gripper data from columns and combines with actions.
        """
        # Process actions with gripper
        for action_key in self.cfg.gripper_detection.action_keys_with_gripper:
            if action_key not in df.columns:
                logger.warning(
                    f"Action key {action_key} not found in dataframe, skipping"
                )
                continue

            # Get corresponding gripper action column
            gripper_action_col = f"gripper_action_{action_key.split('_')[-1]}"

            if gripper_action_col not in df.columns:
                logger.warning(
                    f"Gripper action column {gripper_action_col} not found, using default"
                )
                gripper_actions = [0.5] * len(df)
            else:
                gripper_actions = df[gripper_action_col].tolist()

            # Convert actions from 7D to 10D (with gripper)
            new_actions = self._convert_action_with_gripper(
                df[action_key], gripper_actions
            )
            df[action_key] = new_actions
            logger.info(f"Converted {action_key} from 7D to 10D with gripper data")

        # Process actions without gripper
        for action_key in self.cfg.gripper_detection.action_keys_without_gripper:
            if action_key not in df.columns:
                logger.debug(
                    f"Action key {action_key} not found in dataframe, skipping"
                )
                continue

            # Convert actions from 7D to 9D (without gripper)
            new_actions = self._convert_action_without_gripper(df[action_key])
            df[action_key] = new_actions
            logger.info(f"Converted {action_key} from 7D to 9D (no gripper)")

        # Remove temporary gripper columns
        gripper_cols = [col for col in df.columns if col.startswith("gripper_")]
        if gripper_cols:
            df = df.drop(columns=gripper_cols)
            logger.debug(f"Removed temporary gripper columns: {gripper_cols}")

        return df

    def _convert_action_with_gripper(
        self, actions: pd.Series, gripper_actions: list[float]
    ) -> list:
        """Convert actions from 7D to 10D with gripper

        Args:
            actions: Series of action arrays
            gripper_actions: List of gripper action values [0, 1]

        Returns:
            List of 10D actions [xyz, rotation_6d, gripper]
        """
        new_actions = []
        for idx, action in enumerate(actions):
            if isinstance(action, (list, tuple, np.ndarray)):
                action_arr = np.array(action)

                # Check if action is 7D [xyz, quat]
                if len(action_arr) == 7:
                    xyz = action_arr[:3]
                    quat = action_arr[3:7]

                    # Convert quaternion to rotation_6d using Transform
                    # Create a transform with zero translation (we only need rotation)
                    pose_7d = np.concatenate([xyz, quat])  # [xyz, quat]
                    tf = Transform.from_rep(
                        pose_7d, from_rep=self.cfg.action_conversion.from_rep
                    )
                    pose_9d = tf.to_rep(
                        to_rep=self.cfg.action_conversion.to_rep
                    )  # [xyz, rotation_6d]

                    # Combine xyz + rotation_6d + gripper_action
                    new_action = np.concatenate([pose_9d, [gripper_actions[idx]]])
                    new_actions.append(new_action.tolist())
                elif len(action_arr) == 10:
                    # Already in correct format, just update gripper
                    action_arr[-1] = gripper_actions[idx]
                    new_actions.append(action_arr.tolist())
                else:
                    logger.warning(f"Unexpected action dimension: {len(action_arr)}")
                    new_actions.append(action)
            else:
                new_actions.append(action)

        return new_actions

    def _convert_action_without_gripper(self, actions: pd.Series) -> list:
        """Convert actions from 7D to 9D without gripper

        Args:
            actions: Series of action arrays

        Returns:
            List of 9D actions [xyz, rotation_6d]
        """
        new_actions = []
        for action in actions:
            if isinstance(action, (list, tuple, np.ndarray)):
                action_arr = np.array(action)

                # Check if action is 7D [xyz, quat]
                if len(action_arr) == 7:
                    xyz = action_arr[:3]
                    quat = action_arr[3:7]

                    # Convert quaternion to rotation_6d using Transform
                    pose_7d = np.concatenate([xyz, quat])  # [xyz, quat]
                    tf = Transform.from_rep(
                        pose_7d, from_rep=self.cfg.action_conversion.from_rep
                    )
                    pose_9d = tf.to_rep(
                        to_rep=self.cfg.action_conversion.to_rep
                    )  # [xyz, rotation_6d]

                    # Use pose_9d directly (no gripper)
                    new_actions.append(pose_9d.tolist())
                elif len(action_arr) == 9:
                    # Already in correct format
                    new_actions.append(action_arr.tolist())
                else:
                    logger.warning(
                        f"Unexpected action dimension for no-gripper action: {len(action_arr)}"
                    )
                    new_actions.append(action)
            else:
                new_actions.append(action)

        return new_actions

    def _detect_gripper_from_video(
        self, video_path: Path, detector: GripperDetector, expected_frames: int
    ) -> tuple[list[float], list[float]]:
        """Detect gripper width from video for all frames

        Args:
            video_path: Path to video file
            detector: GripperDetector instance
            expected_frames: Expected number of frames (for logging/validation)

        Returns:
            tuple of (gripper_widths, gripper_actions)
            - gripper_widths: list of gripper widths in mm
            - gripper_actions: list of gripper actions in [0, 1]
        """
        gripper_widths = []
        gripper_actions = []
        confidences = []

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return (
                [detector.interpolator.config.default_gripper_state] * expected_frames,
                [0.5] * expected_frames,
            )

        frame_idx = 0
        successful_detections = 0

        # Read ALL frames from video (not limited by expected_frames)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Detect gripper width (updates interpolator internally)
            gripper_width_mm, confidence = detector.detect_gripper(
                frame, timestamp=None, debug=False
            )
            gripper_widths.append(gripper_width_mm)
            confidences.append(confidence)

            if confidence > 0.0:
                successful_detections += 1

            # Get gripper action [0, 1] directly from interpolator
            gripper_action = detector.interpolator.get_gripper_action()
            gripper_actions.append(gripper_action)

            frame_idx += 1

        cap.release()

        # Log warning if no frames detected
        if not gripper_widths:
            logger.warning(f"No frames detected from video {video_path.name}")
            return (
                [detector.interpolator.config.default_gripper_state] * expected_frames,
                [0.5] * expected_frames,
            )

        # Log detection statistics
        success_rate = (successful_detections / frame_idx * 100) if frame_idx > 0 else 0
        avg_confidence = np.mean(confidences) if confidences else 0
        width_range = (min(gripper_widths), max(gripper_widths))
        action_range = (min(gripper_actions), max(gripper_actions))

        logger.info(f"Gripper detection for {video_path.name}:")
        logger.info(
            f"  Detected frames: {frame_idx}, Expected: {expected_frames}, Success rate: {success_rate:.1f}%"
        )
        logger.info(f"  Avg confidence: {avg_confidence:.3f}")
        logger.info(f"  Width range: [{width_range[0]:.1f}, {width_range[1]:.1f}] mm")
        logger.info(f"  Action range: [{action_range[0]:.3f}, {action_range[1]:.3f}]")

        if success_rate < 50:
            logger.warning(
                f"Low gripper detection success rate ({success_rate:.1f}%) for {video_path.name}"
            )

        if frame_idx != expected_frames:
            logger.info(
                f"Frame count mismatch: detected {frame_idx} frames, expected {expected_frames}. "
                f"Gripper data will be interpolated to match."
            )

        return gripper_widths, gripper_actions

    def _generate_metadata(self):
        """Generate info.json and update episodes.jsonl format

        Converts offline metadata to LeRobot standard format
        """
        logger.info("Generating metadata...")

        # Backup old episodes.jsonl if requested
        episodes_path = self.data_path / "meta" / "episodes.jsonl"
        if self.cfg.metadata_generation.backup_old_episodes and episodes_path.exists():
            backup_path = self.data_path / "meta" / "episodes_bkp.jsonl"
            shutil.copy(episodes_path, backup_path)
            logger.info(f"Backed up episodes.jsonl to {backup_path}")

        # Generate new episodes.jsonl in standard format
        new_episodes = []
        total_frames = 0

        for idx, parquet_file in enumerate(sorted(self.parquet_files)):
            episode_idx = self._extract_episode_index(parquet_file)
            df = pd.read_parquet(parquet_file)
            length = len(df)
            total_frames += length

            # Get original metadata if available
            if episode_idx < len(self.episodes_metadata):
                old_meta = self.episodes_metadata[episode_idx]

                # Convert to standard format
                new_episode = {
                    "episode_index": episode_idx,
                    "tasks": old_meta.get("tasks", []),
                    "length": length,
                    "robot_type": old_meta.get("robot_type", ""),
                    "quality": old_meta.get("quality", "unknown"),
                    "collector_name": old_meta.get("collector_name", ""),
                    "collection_time": old_meta.get("collection_time", ""),
                    "frame_labels": old_meta.get("frame_labels", {}),
                }
            else:
                # Create default metadata
                new_episode = {
                    "episode_index": episode_idx,
                    "tasks": [],
                    "length": length,
                    "robot_type": "",
                    "quality": "unknown",
                    "collector_name": "",
                    "collection_time": "",
                    "frame_labels": {},
                }

            new_episodes.append(new_episode)

        # Save new episodes.jsonl
        with open(episodes_path, "w") as f:
            for episode in new_episodes:
                f.write(json.dumps(episode) + "\n")
        logger.info(f"Saved {len(new_episodes)} episodes to episodes.jsonl")

        # Generate info.json
        info = self._generate_info_json(new_episodes, total_frames)
        info_path = self.data_path / "meta" / "info.json"
        with open(info_path, "w") as f:
            json.dump(info, f, indent=4)
        logger.info(f"Saved info.json to {info_path}")

    def _generate_info_json(self, episodes: list[dict], total_frames: int) -> dict:
        """Generate info.json from processed data"""
        # Determine robot type from first episode
        robot_type = episodes[0].get("robot_type", "") if episodes else ""

        # Count video keys by checking first parquet file
        video_keys = []
        if self.parquet_files:
            video_dir = self.data_path / "videos"
            if video_dir.exists():
                # List subdirectories in first chunk
                chunk_dirs = (
                    list((video_dir / "chunk-000").iterdir())
                    if (video_dir / "chunk-000").exists()
                    else []
                )
                video_keys = [d.name for d in chunk_dirs if d.is_dir()]

        # Determine features from first parquet file
        features = {}
        if self.parquet_files:
            df = pd.read_parquet(self.parquet_files[0])
            for col in df.columns:
                if col.startswith("action_"):
                    sample = df[col].iloc[0]
                    if isinstance(sample, (list, np.ndarray)):
                        features[col] = {
                            "dtype": "float32",
                            "shape": [len(sample)],
                            "rep": "rotation_6d",
                            "names": None,
                        }
                elif col == "timestamp":
                    features[col] = {"dtype": "float32", "shape": [1], "names": None}
                elif col in ["frame_index", "episode_index", "index", "task_index"]:
                    features[col] = {"dtype": "int64", "shape": [1], "names": None}
                elif col in ["task_id", "skill_id"]:
                    features[col] = {"dtype": "string", "shape": [1], "names": None}

        # Add video features for all observation_images based on video_keys
        for video_key in video_keys:
            features[video_key] = {
                "dtype": "video",
                "shape": [480, 640, 3],
                "names": ["height", "width", "channel"],
            }

        # Generate skills statistics from episodes
        skills = {}
        for episode in episodes:
            frame_labels = episode.get("frame_labels", {})
            skill_info = frame_labels.get("skill", {})
            skill_sequence = skill_info.get("skill_sequence", [])

            # Count frames and episodes for each skill
            for skill_id in skill_sequence:
                if skill_id not in skills:
                    skills[skill_id] = {"episode_nums": 0, "num_of_frames": 0}
                skills[skill_id]["episode_nums"] += 1
                skills[skill_id]["num_of_frames"] += episode["length"]

        info = {
            "codebase_version": self.cfg.metadata_generation.codebase_version,
            "robot_type": robot_type,
            "total_episodes": len(episodes),
            "total_frames": total_frames,
            "total_tasks": len(self.tasks_metadata),
            "total_videos": len(episodes) * len(video_keys),
            "total_chunks": (len(episodes) - 1)
            // self.cfg.metadata_generation.chunk_size
            + 1,
            "chunks_size": self.cfg.metadata_generation.chunk_size,
            "fps": self.cfg.frame_alignment.fps,
            "splits": {"train": f"0:{len(episodes)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "depth_path": None,
            "features": features,
            "skills": skills,
            "post_process": False,
            "pre_process": True,
        }

        return info

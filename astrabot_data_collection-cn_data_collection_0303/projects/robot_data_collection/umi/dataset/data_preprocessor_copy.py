from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from robot_common.utils.transform_util import Transform
from robot_data_collection.umi.dataset.configs.data_preprocessor_cfg import (
    DataPreProcessorCfg,
)
from robot_data_collection.umi.hardware import QuestUmi
from robot_data_collection.umi.utils.gripper_detector import GripperDetector
from robot_data_collection.umi.utils.time_aligned_buffer import TimeAlignedBuffer


@dataclass
class EpisodeContext:
    episode_index: int
    parquet_path: Path
    task_id: str
    task_index: int
    skill_id: str
    frame_labels: Dict[str, Any]
    episode_meta: Dict[str, Any]
    start_timestamp: str | None
    stop_timestamp: str | None
    chunk_index: int


@dataclass
class EpisodeSummary:
    episode_index: int
    length: int
    task_id: str
    task_index: int
    skill_id: str
    frame_labels: Dict[str, Any]
    robot_type: str = ""
    quality: str = "unknown"
    collector_name: str = ""
    collection_time: str = ""


@dataclass
class DatasetContext:
    data_path: Path
    episodes: List[EpisodeContext]
    tasks_metadata: Dict[int, str]
    parquet_files: List[Path]


class DatasetLoader:
    """Load parquet files and attached metadata into structured episode contexts."""

    def __init__(self, cfg: DataPreProcessorCfg):
        self.cfg = cfg

    def load(self, data_path: str) -> DatasetContext:
        data_path = Path(data_path)
        if not data_path.exists():
            raise AssertionError(f"Data path {data_path} does not exist")

        parquet_files = sorted(data_path.glob("data/**/*.parquet"))
        if not parquet_files:
            raise AssertionError(f"No parquet files found at {data_path}")
        logger.info(f"Found {len(parquet_files)} parquet files")

        raw_episodes_meta = self._read_jsonl(data_path / "meta" / "episodes.jsonl")
        raw_tasks_meta = self._read_tasks_metadata(data_path / "meta" / "tasks.jsonl")

        episodes = []
        for parquet_path in parquet_files:
            episode_index = self._extract_episode_index(parquet_path)
            raw_episode_meta = (
                raw_episodes_meta[episode_index]
                if episode_index < len(raw_episodes_meta)
                else {}
            )
            episode_context = self._build_episode_context(
                episode_index=episode_index,
                parquet_path=parquet_path,
                episode_meta=raw_episode_meta,
                tasks_meta=raw_tasks_meta,
            )
            episodes.append(episode_context)

        return DatasetContext(
            data_path=data_path,
            episodes=episodes,
            tasks_metadata=raw_tasks_meta,
            parquet_files=parquet_files,
        )

    def _read_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            logger.warning(f"{path.name} not found, continuing with empty metadata")
            return []
        with open(path, "r") as f:
            return [json.loads(line) for line in f]

    def _read_tasks_metadata(self, path: Path) -> Dict[int, str]:
        tasks: Dict[int, str] = {}
        if not path.exists():
            return tasks
        with open(path, "r") as f:
            for line in f:
                task_data = json.loads(line)
                tasks[task_data["task_index"]] = task_data["task"]
        logger.info(f"Loaded {len(tasks)} task definitions")
        return tasks

    def _extract_episode_index(self, parquet_file: Path) -> int:
        filename = parquet_file.stem
        if "-" in filename:
            return int(filename.split("-")[-1])
        return int(filename.split("_")[-1])

    def _build_episode_context(
        self,
        episode_index: int,
        parquet_path: Path,
        episode_meta: Dict[str, Any],
        tasks_meta: Dict[int, str],
    ) -> EpisodeContext:
        tasks = episode_meta.get("tasks", [])
        task_id = tasks[0] if tasks else ""

        task_index = 0
        for idx, task_name in tasks_meta.items():
            if task_name == task_id:
                task_index = idx
                break

        frame_labels = episode_meta.get("frame_labels", {})
        skill_sequence = episode_meta.get("skill", {}).get("skill_sequence", [])
        skill_id = skill_sequence[0] if skill_sequence else ""

        chunk_size = max(1, getattr(self.cfg.metadata_generation, "chunk_size", 1000))
        chunk_index = episode_index // chunk_size

        return EpisodeContext(
            episode_index=episode_index,
            parquet_path=parquet_path,
            task_id=task_id,
            task_index=task_index,
            skill_id=skill_id,
            frame_labels=frame_labels,
            episode_meta=episode_meta,
            start_timestamp=episode_meta.get("start_timestamp"),
            stop_timestamp=episode_meta.get("stop_timestamp"),
            chunk_index=chunk_index,
        )


class GripperDetection:
    """Detect and attach gripper width/action data to a dataframe."""

    def __init__(self, cfg: DataPreProcessorCfg, video_root: Path, chunk_size: int):
        self.cfg = cfg
        self.video_root = video_root
        self.chunk_size = chunk_size
        self.detectors = self._initialize_gripper_detectors()

    def _initialize_gripper_detectors(self) -> Dict[str, Dict[str, Any]]:
        detectors: Dict[str, Dict[str, Any]] = {}
        if not self.cfg.gripper_detection.enabled:
            return detectors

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
            detectors[action_key] = {
                "detector": detector,
                "camera_key": camera_key,
                "quest_umi": quest_umi,
            }
            logger.info(
                f"Initialized gripper detector for {action_key} with camera {camera_key}"
            )
        return detectors

    def attach(self, df: pd.DataFrame, episode: EpisodeContext) -> pd.DataFrame:
        if not self.detectors:
            return df

        for action_key, detector_info in self.detectors.items():
            if action_key not in df.columns:
                logger.warning(
                    f"Action key {action_key} not found in dataframe, skipping gripper detection"
                )
                continue

            detector = detector_info["detector"]
            camera_key = detector_info["camera_key"]
            video_path = self._resolve_video_path(camera_key, episode)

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
                continue

            video_frame_count, video_fps = self._probe_video(video_path)
            parquet_frame_count = len(df)
            if video_frame_count != parquet_frame_count:
                logger.warning(
                    f"Frame count mismatch for {camera_key}: "
                    f"video={video_frame_count}, parquet={parquet_frame_count}, "
                    f"video_fps={video_fps:.1f}"
                )

            gripper_widths, gripper_actions = self._detect_gripper_from_video(
                video_path, detector, expected_frames=video_frame_count
            )

            if not gripper_widths:
                gripper_widths = [
                    detector.interpolator.config.default_gripper_state
                ] * parquet_frame_count
                gripper_actions = [0.5] * parquet_frame_count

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

    def _probe_video(self, video_path: Path) -> Tuple[int, float]:
        cap = cv2.VideoCapture(str(video_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return frame_count, fps

    def _resolve_video_path(self, camera_key: str, episode: EpisodeContext) -> Path:
        chunk_dir = self.video_root / f"chunk-{episode.chunk_index:03d}" / camera_key
        dashed = chunk_dir / f"episode-{episode.episode_index:06d}.mp4"
        underscored = chunk_dir / f"episode_{episode.episode_index:06d}.mp4"
        return dashed if dashed.exists() else underscored

    def _interpolate_gripper_data(
        self, gripper_data: List[float], target_frames: int
    ) -> List[float]:
        if target_frames == 0:
            return []

        if not gripper_data:
            return [0.0] * target_frames

        if len(gripper_data) == target_frames:
            return gripper_data

        source_indices = np.linspace(0, len(gripper_data) - 1, len(gripper_data))
        target_indices = np.linspace(0, len(gripper_data) - 1, target_frames)
        interpolated = np.interp(target_indices, source_indices, gripper_data)
        return interpolated.tolist()

    def _detect_gripper_from_video(
        self, video_path: Path, detector: GripperDetector, expected_frames: int
    ) -> Tuple[List[float], List[float]]:
        gripper_widths: List[float] = []
        gripper_actions: List[float] = []
        confidences: List[float] = []

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return (
                [detector.interpolator.config.default_gripper_state] * expected_frames,
                [0.5] * expected_frames,
            )

        frame_idx = 0
        successful_detections = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            gripper_width_mm, confidence = detector.detect_gripper(
                frame, timestamp=None, debug=False
            )
            gripper_widths.append(gripper_width_mm)
            confidences.append(confidence)
            successful_detections += 1 if confidence > 0.0 else 0
            gripper_action = detector.interpolator.get_gripper_action()
            gripper_actions.append(gripper_action)
            frame_idx += 1

        cap.release()

        if not gripper_widths:
            logger.warning(f"No frames detected from video {video_path.name}")
            return (
                [detector.interpolator.config.default_gripper_state] * expected_frames,
                [0.5] * expected_frames,
            )

        success_rate = (successful_detections / frame_idx * 100) if frame_idx > 0 else 0
        avg_confidence = float(np.mean(confidences)) if confidences else 0.0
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


class FrameAligner:
    """Align timestamps across sources using TimeAlignedBuffer."""

    def __init__(self, cfg: DataPreProcessorCfg):
        self.cfg = cfg

    def align(self, df: pd.DataFrame, episode: EpisodeContext) -> pd.DataFrame:
        if not self.cfg.frame_alignment.enabled:
            return df

        start_ts_str = episode.start_timestamp
        stop_ts_str = episode.stop_timestamp
        if not start_ts_str or not stop_ts_str:
            logger.warning(
                f"Episode {episode.episode_index} missing timestamps, skipping alignment"
            )
            return df

        try:
            start_ts = datetime.strptime(start_ts_str, "%Y-%m-%d %H-%M-%S.%f")
            stop_ts = datetime.strptime(stop_ts_str, "%Y-%m-%d %H-%M-%S.%f")
        except ValueError:
            logger.warning(
                f"Episode {episode.episode_index} has invalid timestamps, skipping alignment"
            )
            return df

        duration = (stop_ts - start_ts).total_seconds()
        expected_frames = int(duration * self.cfg.frame_alignment.fps)

        logger.info(
            f"Episode {episode.episode_index}: duration={duration:.2f}s, "
            f"expected_frames={expected_frames}, actual_frames={len(df)}"
        )

        if (
            not self.cfg.frame_alignment.interpolate_missing
            or len(df) == expected_frames
        ):
            return df

        buffer = TimeAlignedBuffer(
            target_fps=self.cfg.frame_alignment.fps,
            tolerance_s=self.cfg.frame_alignment.tolerance_s,
        )

        if "timestamp" not in df.columns and len(df) > 0:
            df["timestamp"] = np.linspace(0, duration, len(df))

        alignable_columns: List[str] = []
        for col in df.columns:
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
            if col.startswith("action_") or col.startswith("gripper_"):
                alignable_columns.append(col)
                buffer.add_stream(col)
                buffer.add_batch(col, df["timestamp"].tolist(), df[col].tolist())

        aligned_data = buffer.align_all(
            num_workers=self.cfg.frame_alignment.num_workers
        )
        if not aligned_data:
            logger.warning(
                f"Episode {episode.episode_index}: No data aligned, returning original"
            )
            return df

        new_df = pd.DataFrame()
        for stream_name, (timestamps, values) in aligned_data.items():
            new_df[stream_name] = values

        first_timestamps = list(aligned_data.values())[0][0]
        new_df["timestamp"] = first_timestamps
        new_df["frame_index"] = np.arange(len(first_timestamps))

        for col in ["episode_index", "task_index", "task_id", "skill_id"]:
            if col in df.columns:
                new_df[col] = df[col].iloc[0]

        logger.debug(
            f"Episode {episode.episode_index}: Aligned {len(alignable_columns)} columns and "
            f"copied metadata"
        )
        return new_df


class ActionFormatter:
    """Parse/convert actions and gripper values to final format."""

    def __init__(self, cfg: DataPreProcessorCfg):
        self.cfg = cfg

    def normalize_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        if "timestamp" in df.columns and isinstance(df["timestamp"].iloc[0], str):
            timestamps = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H-%M-%S.%f")
            start_time = timestamps.iloc[0]
            df["timestamp"] = ((timestamps - start_time).dt.total_seconds()).astype(
                np.float32
            )
            logger.info(f"Converted {len(df)} timestamp strings to relative seconds")

        for col in df.columns:
            if col.startswith("action_") and isinstance(df[col].iloc[0], str):
                df[col] = df[col].apply(self._parse_action_string)
                logger.info(f"Parsed {col}: xyz converted from meters to millimeters")
        return df

    def _parse_action_string(self, action_str: str) -> List[float]:
        if isinstance(action_str, str):
            action_str = action_str.strip("[]")
            values = [float(v.strip()) for v in action_str.split(",")]
            if len(values) == 7:
                xyz = [v * 1000.0 for v in values[:3]]
                quat = values[3:7]
                values = xyz + quat
            return values
        if isinstance(action_str, (list, np.ndarray)):
            return action_str if isinstance(action_str, list) else action_str.tolist()
        logger.warning(f"Unexpected action type: {type(action_str)}")
        return [0.0] * 7

    def convert_actions(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.cfg.action_conversion.enabled:
            return df

        if df.empty:
            return df

        for action_key in self.cfg.gripper_detection.action_keys_with_gripper:
            if action_key not in df.columns:
                logger.warning(
                    f"Action key {action_key} not found in dataframe, skipping"
                )
                continue
            gripper_action_col = f"gripper_action_{action_key.split('_')[-1]}"
            if gripper_action_col not in df.columns:
                logger.warning(
                    f"Gripper action column {gripper_action_col} not found, using default"
                )
                gripper_actions = [0.5] * len(df)
            else:
                gripper_actions = df[gripper_action_col].tolist()

            new_actions = self._convert_action_with_gripper(
                df[action_key], gripper_actions
            )
            df[action_key] = new_actions
            logger.info(f"Converted {action_key} from 7D to 10D with gripper data")

        for action_key in self.cfg.gripper_detection.action_keys_without_gripper:
            if action_key not in df.columns:
                logger.debug(
                    f"Action key {action_key} not found in dataframe, skipping"
                )
                continue
            new_actions = self._convert_action_without_gripper(df[action_key])
            df[action_key] = new_actions
            logger.info(f"Converted {action_key} from 7D to 9D (no gripper)")

        gripper_cols = [col for col in df.columns if col.startswith("gripper_")]
        if gripper_cols:
            df = df.drop(columns=gripper_cols)
            logger.debug(f"Removed temporary gripper columns: {gripper_cols}")
        return df

    def _convert_action_with_gripper(
        self, actions: pd.Series, gripper_actions: List[float]
    ) -> List[List[float]]:
        new_actions: List[List[float]] = []
        for idx, action in enumerate(actions):
            if isinstance(action, (list, tuple, np.ndarray)):
                action_arr = np.array(action)
                if len(action_arr) == 7:
                    xyz = action_arr[:3]
                    quat = action_arr[3:7]
                    pose_7d = np.concatenate([xyz, quat])
                    tf = Transform.from_rep(
                        pose_7d, from_rep=self.cfg.action_conversion.from_rep
                    )
                    pose_9d = tf.to_rep(to_rep=self.cfg.action_conversion.to_rep)
                    new_action = np.concatenate([pose_9d, [gripper_actions[idx]]])
                    new_actions.append(new_action.tolist())
                elif len(action_arr) == 10:
                    action_arr[-1] = gripper_actions[idx]
                    new_actions.append(action_arr.tolist())
                else:
                    logger.warning(f"Unexpected action dimension: {len(action_arr)}")
                    new_actions.append(action)
            else:
                new_actions.append(action)  # type: ignore[arg-type]
        return new_actions

    def _convert_action_without_gripper(self, actions: pd.Series) -> List[List[float]]:
        new_actions: List[List[float]] = []
        for action in actions:
            if isinstance(action, (list, tuple, np.ndarray)):
                action_arr = np.array(action)
                if len(action_arr) == 7:
                    xyz = action_arr[:3]
                    quat = action_arr[3:7]
                    pose_7d = np.concatenate([xyz, quat])
                    tf = Transform.from_rep(
                        pose_7d, from_rep=self.cfg.action_conversion.from_rep
                    )
                    pose_9d = tf.to_rep(to_rep=self.cfg.action_conversion.to_rep)
                    new_actions.append(pose_9d.tolist())
                elif len(action_arr) == 9:
                    new_actions.append(action_arr.tolist())
                else:
                    logger.warning(
                        f"Unexpected action dimension for no-gripper action: {len(action_arr)}"
                    )
                    new_actions.append(action)
            else:
                new_actions.append(action)  # type: ignore[arg-type]
        return new_actions


class EpisodeProcessor:
    """Process a single episode dataframe end-to-end."""

    def __init__(
        self,
        cfg: DataPreProcessorCfg,
        frame_aligner: FrameAligner | None,
        gripper_service: GripperDetectionService | None,
        action_formatter: ActionFormatter,
    ):
        self.cfg = cfg
        self.frame_aligner = frame_aligner
        self.gripper_service = gripper_service
        self.action_formatter = action_formatter

    def process_episode(
        self, df: pd.DataFrame, episode: EpisodeContext, start_global_index: int
    ) -> Tuple[pd.DataFrame, EpisodeSummary]:
        df = self.action_formatter.normalize_raw(df)
        df = self._add_metadata_columns(df, episode, start_global_index)

        if self.gripper_service and self.cfg.gripper_detection.enabled:
            df = self.gripper_service.attach(df, episode)

        original_frame_count = len(df)
        if self.frame_aligner:
            df = self.frame_aligner.align(df, episode)

        df = self._rebuild_indices(df, start_global_index, original_frame_count)
        df = self.action_formatter.convert_actions(df)

        summary = EpisodeSummary(
            episode_index=episode.episode_index,
            length=len(df),
            task_id=episode.task_id,
            task_index=episode.task_index,
            skill_id=episode.skill_id,
            frame_labels=episode.frame_labels,
            robot_type=episode.raw_metadata.get("robot_type", "")
            if episode.raw_metadata
            else "",
            quality=episode.raw_metadata.get("quality", "unknown")
            if episode.raw_metadata
            else "unknown",
            collector_name=episode.raw_metadata.get("collector_name", "")
            if episode.raw_metadata
            else "",
            collection_time=episode.raw_metadata.get("collection_time", "")
            if episode.raw_metadata
            else "",
        )
        return df, summary

    def _add_metadata_columns(
        self, df: pd.DataFrame, episode: EpisodeContext, start_global_index: int
    ) -> pd.DataFrame:
        df["episode_index"] = episode.episode_index
        num_frames = len(df)

        if "frame_index" not in df.columns:
            df["frame_index"] = np.arange(num_frames)

        df["index"] = np.arange(start_global_index, start_global_index + num_frames)
        df["task_id"] = episode.task_id
        df["task_index"] = episode.task_index
        df["skill_id"] = episode.skill_id
        return df

    def _rebuild_indices(
        self, df: pd.DataFrame, start_global_index: int, original_frame_count: int
    ) -> pd.DataFrame:
        if len(df) != original_frame_count:
            df["index"] = np.arange(start_global_index, start_global_index + len(df))
            df["frame_index"] = np.arange(len(df))
            logger.info(
                f"Frame count changed from {original_frame_count} to {len(df)}, recalculated indices"
            )
        elif "index" not in df.columns:
            df["index"] = np.arange(start_global_index, start_global_index + len(df))
        return df


class MetadataManager:
    """Collect and write aggregated metadata after processing."""

    def __init__(self, cfg: DataPreProcessorCfg, dataset: DatasetContext):
        self.cfg = cfg
        self.dataset = dataset
        self.episodes: List[EpisodeSummary] = []
        self.total_frames = 0

    def record(self, summary: EpisodeSummary) -> None:
        self.episodes.append(summary)
        self.total_frames += summary.length

    def write(self) -> None:
        if not self.cfg.metadata_generation.enabled:
            return
        self._write_episodes_jsonl()
        self._write_info_json()

    def _write_episodes_jsonl(self) -> None:
        episodes_path = self.dataset.data_path / "meta" / "episodes.jsonl"
        if self.cfg.metadata_generation.backup_old_episodes and episodes_path.exists():
            backup_path = self.dataset.data_path / "meta" / "episodes_bkp.jsonl"
            shutil.copy(episodes_path, backup_path)
            logger.info(f"Backed up episodes.jsonl to {backup_path}")

        with open(episodes_path, "w") as f:
            for episode in sorted(self.episodes, key=lambda e: e.episode_index):
                new_episode = {
                    "episode_index": episode.episode_index,
                    "tasks": [episode.task_id] if episode.task_id else [],
                    "length": episode.length,
                    "robot_type": episode.robot_type,
                    "quality": episode.quality,
                    "collector_name": episode.collector_name,
                    "collection_time": episode.collection_time,
                    "frame_labels": episode.frame_labels,
                }
                f.write(json.dumps(new_episode) + "\n")
        logger.info(f"Saved {len(self.episodes)} episodes to episodes.jsonl")

    def _write_info_json(self) -> None:
        info = self._generate_info_json()
        info_path = self.dataset.data_path / "meta" / "info.json"
        with open(info_path, "w") as f:
            json.dump(info, f, indent=4)
        logger.info(f"Saved info.json to {info_path}")

    def _generate_info_json(self) -> Dict[str, Any]:
        robot_type = self.episodes[0].robot_type if self.episodes else ""
        video_keys = self._infer_video_keys()
        features = self._infer_features()
        skills = self._collect_skill_stats()

        chunk_size = max(1, getattr(self.cfg.metadata_generation, "chunk_size", 1000))
        total_chunks = (len(self.episodes) + chunk_size - 1) // chunk_size

        return {
            "codebase_version": self.cfg.metadata_generation.codebase_version,
            "robot_type": robot_type,
            "total_episodes": len(self.episodes),
            "total_frames": self.total_frames,
            "total_tasks": len(self.dataset.tasks_metadata),
            "total_videos": len(self.episodes) * len(video_keys),
            "total_chunks": total_chunks,
            "chunks_size": chunk_size,
            "fps": self.cfg.frame_alignment.fps,
            "splits": {"train": f"0:{len(self.episodes)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "depth_path": None,
            "features": features,
            "skills": skills,
            "post_process": False,
            "pre_process": True,
        }

    def _infer_video_keys(self) -> List[str]:
        video_keys: List[str] = []
        video_dir = self.dataset.data_path / "videos"
        if not video_dir.exists():
            return video_keys
        chunk0 = video_dir / "chunk-000"
        if not chunk0.exists():
            return video_keys
        video_keys = [d.name for d in chunk0.iterdir() if d.is_dir()]
        return video_keys

    def _infer_features(self) -> Dict[str, Any]:
        features: Dict[str, Any] = {}
        if not self.dataset.parquet_files:
            return features
        df = pd.read_parquet(self.dataset.parquet_files[0])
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

        for video_key in self._infer_video_keys():
            features[video_key] = {
                "dtype": "video",
                "shape": [480, 640, 3],
                "names": ["height", "width", "channel"],
            }
        return features

    def _collect_skill_stats(self) -> Dict[str, Dict[str, int]]:
        skills: Dict[str, Dict[str, int]] = {}
        for episode in self.episodes:
            skill_sequence = episode.frame_labels.get("skill", {}).get(
                "skill_sequence", []
            )
            for skill_id in skill_sequence:
                if skill_id not in skills:
                    skills[skill_id] = {"episode_nums": 0, "num_of_frames": 0}
                skills[skill_id]["episode_nums"] += 1
                skills[skill_id]["num_of_frames"] += episode.length
        return skills


class DataPreProcessor:
    """Data preprocessor for UMI dataset using a staged, testable pipeline."""

    def __init__(self, cfg: DataPreProcessorCfg):
        self.cfg = cfg
        self.dataset_loader = DatasetLoader(cfg)

    def process(self, data_path: str) -> None:
        dataset = self.dataset_loader.load(data_path)
        chunk_size = max(1, getattr(self.cfg.metadata_generation, "chunk_size", 1000))
        gripper_service = (
            GripperDetectionService(self.cfg, data_path / "videos", chunk_size)
            if self.cfg.gripper_detection.enabled
            else None
        )
        frame_aligner = (
            FrameAligner(self.cfg) if self.cfg.frame_alignment.enabled else None
        )
        action_formatter = ActionFormatter(self.cfg)
        episode_processor = EpisodeProcessor(
            cfg=self.cfg,
            frame_aligner=frame_aligner,
            gripper_service=gripper_service,
            action_formatter=action_formatter,
        )
        metadata_manager = MetadataManager(self.cfg, dataset)

        next_global_index = 0
        for episode in tqdm(dataset.episodes, desc="Processing episodes"):
            logger.info(f"Processing episode {episode.episode_index}")
            df = pd.read_parquet(episode.parquet_path)
            df_processed, summary = episode_processor.process_episode(
                df, episode, start_global_index=next_global_index
            )
            df_processed.to_parquet(episode.parquet_path, index=False)
            metadata_manager.record(summary)
            next_global_index += summary.length
            logger.info(
                f"Saved processed episode {episode.episode_index} with {summary.length} frames"
            )

        metadata_manager.write()
        logger.info("Data preprocessing completed successfully")

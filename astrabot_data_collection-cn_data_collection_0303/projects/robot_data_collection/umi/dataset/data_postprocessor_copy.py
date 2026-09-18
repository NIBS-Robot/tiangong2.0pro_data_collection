from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from robot_common.constants import (
    ACTION_PREFIX,
    LEFT_SUFFIX,
    OBS_STATE_GRIPPER,
    RIGHT_SUFFIX,
)
from robot_common.utils.transform_util import Rotation, Transform
from robot_data_collection.umi.dataset.configs.data_postprocessor_cfg import (
    DataPostProcessorCfg,
)


@dataclass
class DatasetContext:
    data_path: Path
    info_path: Path
    parquet_files: List[Path]
    info_json: Dict[str, Any]
    detected_suffixes: List[str]
    episodes: List[Dict[str, Any]]
    episode_to_meta: Dict[int, Dict[str, Any]]


class InfoManager:
    """Helper to mutate and persist info.json with feature updates."""

    def __init__(self, dataset: DatasetContext):
        self.dataset = dataset

    def add_feature(
        self,
        feature_name: str,
        dtype: str = "float32",
        shape: List[int] | None = None,
        names=None,
        rep: str | None = None,
    ) -> None:
        shape = shape or [1]
        feature_info: Dict[str, Any] = {"dtype": dtype, "shape": shape, "names": names}
        if rep is not None:
            feature_info["rep"] = rep
        self.dataset.info_json["features"][feature_name] = feature_info
        logger.info(f"Added feature '{feature_name}' to info.json (rep={rep})")

    def mark_post_processed(self) -> None:
        self.dataset.info_json["post_process"] = True

    def save(self) -> None:
        with open(self.dataset.info_path, "w") as f:
            json.dump(self.dataset.info_json, f, indent=4)
        logger.info("Updated info.json")


class DatasetLoader:
    """Load dataset, metadata, and detect available action suffixes."""

    def __init__(self, cfg: DataPostProcessorCfg):
        self.cfg = cfg

    def load(self, data_path: str) -> DatasetContext:
        path = Path(data_path)
        info_path = path / "meta" / "info.json"
        parquet_files = sorted(list(path.rglob("*.parquet")))
        self._validate_dataset(path, info_path, parquet_files)

        with open(info_path, "r") as f:
            info_json = json.load(f)
        if info_json.get("post_process", False) and not self.cfg.force_reprocess:
            raise AssertionError(
                "Data was already processed. Use force_reprocess=True to override."
            )
        if "features" not in info_json:
            info_json["features"] = {}

        detected_suffixes = self._detect_action_suffixes(parquet_files)
        episodes, episode_to_meta = self._load_episodes_jsonl(path)

        logger.info(
            f"Dataset loaded: {len(parquet_files)} parquet files, suffixes={detected_suffixes}"
        )
        return DatasetContext(
            data_path=path,
            info_path=info_path,
            parquet_files=parquet_files,
            info_json=info_json,
            detected_suffixes=detected_suffixes,
            episodes=episodes,
            episode_to_meta=episode_to_meta,
        )

    def _validate_dataset(
        self, data_path: Path, info_path: Path, parquet_files: List[Path]
    ) -> None:
        if not data_path.exists():
            raise AssertionError(f"Data path {data_path} does not exist")
        if not parquet_files:
            raise AssertionError(f"No parquet files found at {data_path}")
        if not info_path.exists():
            raise AssertionError(f"No info.json found at {info_path}")

    def _detect_action_suffixes(self, parquet_files: List[Path]) -> List[str]:
        sample_df = pd.read_parquet(parquet_files[0])
        detected = []
        for suffix in [LEFT_SUFFIX, RIGHT_SUFFIX]:
            if f"{ACTION_PREFIX}_{suffix}" in sample_df.columns:
                detected.append(suffix)
        if not detected:
            raise AssertionError("No action suffixes found in data")
        logger.info(
            f"Detected action suffixes: {[f'{ACTION_PREFIX}_{s}' for s in detected]}"
        )
        return detected

    def _load_episodes_jsonl(
        self, data_path: Path
    ) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]]]:
        episodes_jsonl_path = data_path / "meta" / "episodes.jsonl"
        if not episodes_jsonl_path.exists():
            logger.warning(f"episodes.jsonl not found at {episodes_jsonl_path}")
            return [], {}

        episodes: List[Dict[str, Any]] = []
        with open(episodes_jsonl_path, "r") as f:
            for line in f:
                episodes.append(json.loads(line))

        episode_to_meta: Dict[int, Dict[str, Any]] = {}
        for episode in episodes:
            episode_idx = episode.get("episode_index")
            if episode_idx is not None:
                episode_to_meta[episode_idx] = episode
        return episodes, episode_to_meta


class OffsetApplier:
    """Apply spatial offsets to action columns."""

    def process(
        self, parquet_files: List[Path], suffix: str, offset: Tuple[float, float, float]
    ) -> None:
        action_col = f"{ACTION_PREFIX}_{suffix}"
        if all(abs(o) < 1e-6 for o in offset):
            logger.info(f"Skipping offset for {action_col} (offset is zero)")
            return

        tf_offset = Transform(
            rotation=Rotation.identity(), translation=np.array(offset)
        )
        for parquet_file in tqdm(
            parquet_files, desc=f"Applying offset to {action_col}"
        ):
            df = pd.read_parquet(parquet_file)
            if action_col not in df.columns or len(df) == 0:
                continue

            def apply_offset(action):
                if isinstance(action, (list, tuple, np.ndarray)):
                    arr = np.array(action)
                    tf = Transform.from_rep(arr[:-1], from_rep="rotation_6d")
                    new_tf = tf * tf_offset
                    new_arr = np.concatenate(
                        [new_tf.to_rep(to_rep="rotation_6d"), [arr[-1]]]
                    )
                    return new_arr.tolist()
                return action

            df[action_col] = df[action_col].apply(apply_offset)
            df.to_parquet(parquet_file, index=False)

        logger.info(
            f"Offset transformation completed for {action_col} with offset {offset}"
        )


class AbsoluteActionProcessor:
    """Handle absolute action/state processing."""

    def process(
        self, parquet_files: List[Path], suffix: str, cfg, info_manager: InfoManager
    ) -> None:
        action_col = f"{ACTION_PREFIX}_{suffix}"
        abs_state_col = cfg.abs_state_key.format(suffix=suffix)
        gripper_col = cfg.abs_gripper_width_key.format(suffix=suffix)

        for parquet_file in tqdm(
            parquet_files, desc=f"Processing absolute {action_col}"
        ):
            df = pd.read_parquet(parquet_file)
            if action_col not in df.columns or len(df) == 0:
                continue

            n = len(df)
            if cfg.separate_gripper:
                df[abs_state_col] = df[action_col].apply(
                    lambda x: np.array(x)[:9].tolist()
                )
                df[gripper_col] = df[action_col].apply(
                    lambda x: cfg.gripper.get_gripper_width(
                        float(np.array(x)[cfg.width_idx])
                    )
                )
            else:
                df[abs_state_col] = df[action_col].copy()

            if cfg.forward_frames > 0:
                shifted = df[action_col].shift(-cfg.forward_frames)
                if n > cfg.forward_frames:
                    shifted.iloc[-cfg.forward_frames :] = df[action_col].iloc[-1]
                else:
                    shifted.fillna(df[action_col].iloc[-1], inplace=True)
                df[action_col] = shifted

            df.to_parquet(parquet_file, index=False)

        if cfg.separate_gripper:
            info_manager.add_feature(abs_state_col, shape=[9], rep="rotation_6d")
            info_manager.add_feature(gripper_col, shape=[1], rep=None)
        else:
            info_manager.add_feature(abs_state_col, shape=[10], rep="rotation_6d")
        logger.info(f"Absolute action processing completed for {suffix}")


class RelativeActionProcessor:
    """Handle relative action/state processing."""

    def process(
        self, parquet_files: List[Path], suffix: str, cfg, info_manager: InfoManager
    ) -> None:
        action_col = f"{ACTION_PREFIX}_{suffix}"
        abs_state_col = cfg.abs_state_key.format(suffix=suffix)
        rel_state_col = cfg.rel_state_key.format(suffix=suffix)
        gripper_col = cfg.abs_gripper_width_key.format(suffix=suffix)

        for parquet_file in tqdm(
            parquet_files, desc=f"Processing relative {action_col}"
        ):
            df = pd.read_parquet(parquet_file)
            if action_col not in df.columns or len(df) == 0:
                continue

            n = len(df)
            actions = df[action_col].apply(
                lambda x: np.array(x)
                if isinstance(x, (list, tuple, np.ndarray))
                else None
            )
            if actions.isnull().any():
                logger.warning(
                    f"{parquet_file.name}: {action_col} contains non-array values, skipping file"
                )
                continue

            first_9 = actions.apply(lambda x: x[:9])
            gripper_actions = actions.apply(lambda x: float(x[cfg.width_idx]))
            gripper_widths = gripper_actions.apply(cfg.gripper.get_gripper_width)

            if cfg.separate_gripper:
                df[abs_state_col] = first_9.apply(lambda x: x.tolist())
                df[gripper_col] = gripper_widths.tolist()
            else:
                df[abs_state_col] = [
                    np.concatenate([f9, [gw]]).tolist()
                    for f9, gw in zip(first_9, gripper_widths)
                ]

            if n > 0:
                first_tf = Transform.from_rep(first_9.iloc[0], from_rep="rotation_6d")
                rel_transforms = first_9.apply(
                    lambda x: (
                        Transform.from_rep(x, from_rep="rotation_6d")
                        * first_tf.inverse()
                    )
                    .to_rep(to_rep="rotation_6d")
                    .tolist()
                )
                df[rel_state_col] = rel_transforms
            else:
                df[rel_state_col] = [[0.0] * 9] * n

            shifted_first_9 = first_9.shift(-cfg.forward_frames)
            shifted_gripper = gripper_actions.shift(-cfg.forward_frames)

            if n > cfg.forward_frames:
                shifted_first_9.iloc[-cfg.forward_frames :] = first_9.iloc[-1]
                shifted_gripper.iloc[-cfg.forward_frames :] = gripper_actions.iloc[-1]
            else:
                shifted_first_9.fillna(first_9.iloc[-1], inplace=True)
                shifted_gripper.fillna(gripper_actions.iloc[-1], inplace=True)

            df[action_col] = [
                np.concatenate([f9, [ga]]).tolist()
                for f9, ga in zip(shifted_first_9, shifted_gripper)
            ]

            df.to_parquet(parquet_file, index=False)

        if cfg.separate_gripper:
            info_manager.add_feature(abs_state_col, shape=[9], rep="rotation_6d")
            info_manager.add_feature(gripper_col, shape=[1], rep=None)
        else:
            info_manager.add_feature(abs_state_col, shape=[10], rep="rotation_6d")
        info_manager.add_feature(rel_state_col, shape=[9], rep="rotation_6d")
        logger.info(f"Relative action processing completed for {suffix}")


class GripperNormalizer:
    """Normalize gripper values in action and state columns."""

    def process(self, parquet_files: List[Path], cfg) -> None:
        state_min, state_max = cfg.gripper_state_range
        action_min, action_max = cfg.gripper_action_range

        logger.info(
            f"Normalizing action gripper from [{action_min}, {action_max}] to [0, 1]"
        )
        logger.info(
            f"Normalizing state gripper from [{state_min}, {state_max}] to [0, 1]"
        )

        for parquet_file in tqdm(
            parquet_files, desc="Processing gripper normalization"
        ):
            df = pd.read_parquet(parquet_file)
            if df.empty:
                continue

            action_cols = [col for col in df.columns if col.startswith(ACTION_PREFIX)]
            state_cols = [
                col for col in df.columns if col.startswith(OBS_STATE_GRIPPER)
            ]

            if not action_cols and not state_cols:
                continue

            for col in action_cols:

                def process_action(x):
                    if isinstance(x, (list, tuple, np.ndarray)):
                        arr = np.array(x)
                        width = float(arr[-1])
                        if cfg.if_binary_action:
                            arr[-1] = (
                                1.0 if width < cfg.gripper_action_threshold else 0.0
                            )
                        else:
                            arr[-1] = np.clip(
                                (width - action_min) / (action_max - action_min), 0, 1
                            )
                        return arr.tolist()
                    return x

                df[col] = df[col].apply(process_action)

            for col in state_cols:

                def process_state(x):
                    if isinstance(x, (int, float)):
                        width = float(x)
                        if cfg.if_binary_state:
                            return 1.0 if width > (state_min + state_max) / 2 else 0.0
                        return float(
                            np.clip((width - state_min) / (state_max - state_min), 0, 1)
                        )
                    if isinstance(x, (list, tuple, np.ndarray)):
                        arr = np.array(x)
                        width = float(arr[0] if arr.size == 1 else arr[-1])
                        normalized = (
                            1.0
                            if cfg.if_binary_state
                            and width > (state_min + state_max) / 2
                            else float(
                                np.clip(
                                    (width - state_min) / (state_max - state_min), 0, 1
                                )
                            )
                        )
                        if arr.size == 1:
                            return normalized
                        result = arr.copy()
                        result[-1] = normalized
                        return result.tolist()
                    return x

                df[col] = df[col].apply(process_state)

            df.to_parquet(parquet_file, index=False)

        logger.info("Gripper normalization completed")


class IKReachabilityChecker:
    """Check IK reachability and mark failing episodes."""

    def process(self, dataset: DatasetContext, cfg) -> None:
        if not dataset.episodes:
            logger.warning("Skipping IK reachability check (no episodes.jsonl found)")
            return

        failed_episodes: List[int] = []
        missing_episodes: List[int] = []

        for parquet_file in tqdm(
            dataset.parquet_files, desc="Checking IK reachability"
        ):
            episode_idx = self._extract_episode_index(parquet_file)
            if episode_idx not in dataset.episode_to_meta:
                missing_episodes.append(episode_idx)
                continue

            df = pd.read_parquet(parquet_file)
            if len(df) == 0:
                continue

            if self._check_episode_ik(df, cfg, dataset.detected_suffixes):
                failed_episodes.append(episode_idx)
                self._mark_episode_failed(
                    dataset.episode_to_meta[episode_idx], episode_idx
                )

        if missing_episodes:
            logger.warning(
                f"{len(missing_episodes)}/{len(dataset.parquet_files)} episodes not found in episodes.jsonl "
                f"(first few: {missing_episodes[:5]})"
            )

        if failed_episodes:
            self._save_episodes_jsonl(dataset)
            logger.info(
                f"IK reachability check completed. Failed episodes: {len(failed_episodes)}/{len(dataset.parquet_files)}"
            )
            logger.info(f"Failed episode indices: {failed_episodes}")
        else:
            logger.info("IK reachability check completed. All episodes passed.")

    def _check_episode_ik(
        self, df: pd.DataFrame, cfg, detected_suffixes: List[str]
    ) -> bool:
        for suffix in detected_suffixes:
            action_col = f"{ACTION_PREFIX}_{suffix}"
            if action_col not in df.columns:
                continue

            ik_solver = (
                cfg.left_ik_solver if suffix == LEFT_SUFFIX else cfg.right_ik_solver
            )
            pose_list = self._extract_pose_list(df, action_col)
            if not pose_list:
                continue

            try:
                _, converged_list = ik_solver.batch_ik(pose_list, cfg.solver_cfg)
                if not all(converged_list):
                    num_failed = sum(1 for c in converged_list if not c)
                    logger.warning(
                        f"{suffix}: {num_failed}/{len(converged_list)} poses failed IK"
                    )
                    return True
            except Exception as e:
                logger.error(f"{suffix}: IK solver error: {e}")
                return True
        return False

    def _extract_pose_list(self, df: pd.DataFrame, action_col: str) -> List[np.ndarray]:
        pose_list: List[np.ndarray] = []
        for action in df[action_col]:
            if isinstance(action, (list, tuple, np.ndarray)):
                arr = np.array(action)
                pose_list.append(arr[:-1])
        return pose_list

    def _mark_episode_failed(
        self, episode_meta: Dict[str, Any], episode_idx: int
    ) -> None:
        if "quality" in episode_meta:
            episode_meta["quality"] = "fail"

        if "frame_labels" in episode_meta and "skill" in episode_meta["frame_labels"]:
            skill_quality = episode_meta["frame_labels"]["skill"].get(
                "skill_quality", []
            )
            if skill_quality:
                episode_meta["frame_labels"]["skill"]["skill_quality"] = [
                    "fail" for _ in skill_quality
                ]
                logger.info(
                    f"Marked episode {episode_idx} as 'fail' due to IK reachability"
                )

    def _save_episodes_jsonl(self, dataset: DatasetContext) -> None:
        episodes_jsonl_path = dataset.data_path / "meta" / "episodes.jsonl"
        with open(episodes_jsonl_path, "w") as f:
            for episode in dataset.episodes:
                f.write(json.dumps(episode) + "\n")

    def _extract_episode_index(self, parquet_file: Path) -> int:
        stem = parquet_file.stem
        if "-" in stem:
            return int(stem.split("-")[-1])
        return int(stem.split("_")[-1])


class DataPostProcessor:
    """Data postprocessor for UMI dataset with staged helpers."""

    def __init__(self, cfg: DataPostProcessorCfg):
        self.cfg = cfg
        self.loader = DatasetLoader(cfg)
        self.offset_applier = OffsetApplier()
        self.abs_processor = AbsoluteActionProcessor()
        self.rel_processor = RelativeActionProcessor()
        self.gripper_normalizer = GripperNormalizer()
        self.ik_checker = IKReachabilityChecker()

    def process(self, data_path: str) -> None:
        dataset = self.loader.load(data_path)
        info_manager = InfoManager(dataset)

        if self.cfg.action_offset.enabled:
            for suffix in dataset.detected_suffixes:
                offset = (
                    self.cfg.action_offset.left_offset
                    if suffix == LEFT_SUFFIX
                    else self.cfg.action_offset.right_offset
                )
                self.offset_applier.process(dataset.parquet_files, suffix, offset)

        if self.cfg.action_relative_processing.enabled:
            for suffix in dataset.detected_suffixes:
                self.rel_processor.process(
                    dataset.parquet_files,
                    suffix,
                    self.cfg.action_relative_processing,
                    info_manager,
                )

        if self.cfg.action_absolute_processing.enabled:
            for suffix in dataset.detected_suffixes:
                self.abs_processor.process(
                    dataset.parquet_files,
                    suffix,
                    self.cfg.action_absolute_processing,
                    info_manager,
                )

        if self.cfg.gripper_normalization.enabled:
            self.gripper_normalizer.process(
                dataset.parquet_files, self.cfg.gripper_normalization
            )

        if self.cfg.ik_reachability.enabled:
            self.ik_checker.process(dataset, self.cfg.ik_reachability)

        info_manager.mark_post_processed()
        info_manager.save()
        logger.info("Data postprocessing completed successfully")

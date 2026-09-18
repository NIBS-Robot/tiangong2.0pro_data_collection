"""
Author: Si-Yuan Huang
Date: 2025-01-14 15:47:06
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2026-01-22 16:33:12
FilePath: /policy_learning/src/policy_learning/dataset/lerobot_dataset_training.py
Description:
1. Training dataset using single lerobot dataset or multiple lerobot datasets.
"""

import os
import torch
import random
import shutil
import logging
import datasets
import numpy as np

# from tqdm import tqdm
from pathlib import Path
from termcolor import colored
from datasets import load_dataset
from collections import defaultdict
from robot_common.constants import (
    ACTION,
    OBS_PREFIX,
    PROMPT_PREFIX,
    PAD_MASK_PREFIX,
    OBS_IMAGE_PREFIX,
)
from robot_common.data_types import (
    ImageStatsPreset,
)
from functools import cached_property
from robot_common.utils.pytorch_util import dict_apply
from robot_common.dataset.dataset_utils.utils import (
    STATS_PATH,
    DEFAULT_FEATURES,
    ACTION_STATS_PATH,
    EXTRA_STATS_PATH,
    DEFAULT_IMAGE_PATH,
    DATASET_TORCH_DTYPE_MAPPING,
    safe_hash,
    write_json,
    serialize_dict,
    get_delta_indices,
    prepare_timestamps,
    filter_frame_indices,
    check_timestamps_sync,
    hf_transform_to_torch,
    check_delta_timestamps,
    get_episode_global_index,
    check_stats_compatibility,
    check_version_compatibility,
    get_hf_features_from_features,
    load_image_stats_preset,
)
from robot_common.action_structs import PoseGripperAction
from robot_common.utils.transform_util import Transform
from typing import Callable, Dict, List, Any, Tuple, Set, Literal
from robot_common.dataset.base_dataset import BaseDataset
from robot_common.dataset.dataset_utils.video_utils import (
    get_frames_by_indices,
    encode_video_frames_cv2,
)
from robot_common.dataset.dataset_utils.video_cache import (
    VideoCache,
    VideoFileCache,
    VideoSharedCache,
)
from robot_common.dataset.dataset_utils.normalize_util import (
    array_to_stats,
    calculate_dataset_statistics,
)
from policy_learning.training.torchvision_util import ImageTransforms
from robot_common.dataset.lerobot_dataset_meta import LeRobotDatasetMetadata

from robot_common.robot_setups import RobotSetupConfig
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.training.train_utils import log_on_main_process

CODEBASE_VERSION = "v2.0"  # TODO: Define our own codebase version.
LEROBOT_HOME = Path(os.getenv("LEROBOT_HOME", "~/.cache/dataset")).expanduser()


def random_split(
    dataset_indices: List[int],
    train_ratio: float = 0.95,
    seed: int | None = None,
) -> tuple[List[int], List[int]]:
    if seed is None:
        rng = random
    else:
        rng = random.Random(seed)

    shuffled = list(dataset_indices)
    rng.shuffle(shuffled)

    split_idx = int(len(shuffled) * train_ratio)

    train_indices = sorted(shuffled[:split_idx])
    val_indices = sorted(shuffled[split_idx:])

    return train_indices, val_indices


class LeRobotSingleDataset(BaseDataset):
    def __init__(
        self,
        repo_id: str | None = None,
        *,
        root: str | Path | None = None,
        # Training time parameters.
        robot_setup_config: RobotSetupConfig | None = None,
        policy_config: PreTrainedConfig | None = None,
        # Dataset parameters.
        episodes: List[int] | str | None = None,
        image_augmentation: ImageTransforms | None = None,
        load_additional_info: bool = True,
        load_prompt: bool = True,
        load_task_status: bool = False,  # Load task progress and stage prediction labels.
        use_prompt_augmentation: bool | None = None,
        task_skill_prompt_ratio: float | None = None,
        use_stepwise_action_stats: bool = False,
        # Usually unchanged
        video_backend: str | None = "decord",
        cache_frame_size: tuple[int, int] | None = None,
        cache_video_workers: int | None = None,
        quality_filter: List[str] = ["smooth", "corrected"],
        quality_sample_ratio: List[float] | None = None,
        skill_id_filter: List[str] | None = None,
        normalize_images: bool = True,  # Whether to normalize the images from 0-255 to 0-1.
        image_to_tensor: bool = True,
        long_horizon_training: bool = True,  # Using the skill metadata for training.
        fill_missing_features: bool = True,  # TODO(policy): experimental design of handling missing videos / features.
        feature_key_remapping: Dict[str, str] | None = None,
        meta_dict: Dict[str, Any] | None = None,
        image_stats_preset: ImageStatsPreset | None = None,
        # Overrides the robot setup config and policy config,
        # if they are not provided.
        sample_rate: float | None = None,
        n_obs_steps: int | None = None,
        action_horizon: int | None = None,
        use_relative_action: bool | None = None,
        # use_relative_pose: bool | None = None,
        action_relative_to_pose: Dict[str, str] | None = None,
        ignore_feature_keys: List[str] | None = None,
        dataset_postprocess: Callable = lambda x: x,
        # For splitting the dataset into train and validation.
        getitem_mode: str | None = None,
        split: str | None = None,
        train_ratio: float | None = None,
        split_seed: int = 42,
    ):
        """Initialize the LeRobotSingleDataset.

        Args:
            repo_id (str | None, optional): The repository ID of the dataset. Defaults to None.
            root (str | Path | None, optional): The root directory of the dataset. Defaults to None.
            episodes (List[int] | str | None, optional): The episodes to load. Defaults to None.
            image_augmentation (ImageTransforms | None, optional): The image augmentation. Defaults to None.
            dataset_postprocess (Callable | None, optional): The dataset postprocess to apply. Defaults to None.
            n_obs_steps (int | None, optional): The number of observation steps. Defaults to 1.
            action_horizon (int | None, optional): The action horizon. Defaults to 1.
            sample_fps (float | None, optional): The sample FPS. Defaults to None.
            tolerance_s (float, optional): The tolerance for the timestamps. Defaults to 1e-4.
            use_relative_action (bool, optional): Whether to use relative action. Defaults to False.
            action_relative_to_pose (Dict[str, str] | None, optional): The action relative to pose. Defaults to None.
            load_additional_info (bool, optional): Whether to load additional info. Defaults to True.
            load_prompt (bool, optional): Whether to load the prompt. Defaults to True.
            video_backend (str | None, optional): The video backend. Defaults to "decord".
            cache_frame_size (tuple[int, int] | None, optional): The cache frame size. Only works with cache_video_frames. Defaults to None.
            cache_video_workers (int | None, optional): The cache video workers. Only works with cache_video_frames. Defaults to None.
            quality_filter (List[str], optional): The validity labels filter. Defaults to [ "success", "recovered", ].
            normalize_images (bool, optional): Whether to normalize the images. Defaults to True.
            image_to_tensor (bool, optional): Whether to convert the images to tensor. Defaults to True.
            long_horizon_training (bool, optional): Whether to use long horizon training. Defaults to True.
                TODO: This naming is misleading. When `long_horizon_training` is True, the episode will be segmented according to the skill breakpoints.
            fill_missing_features (bool, optional): Whether to fill missing features. Defaults to True.
            ignore_feature_keys (List[str] | None, optional): The feature keys to ignore. Defaults to None.
            feature_key_remapping (Dict[str, str] | None, optional): The feature key remapping. Defaults to None.
            meta_dict (Dict[str, Any] | None, optional): Optionally provide a meta dictionary for loading the metadata. Defaults to None.
        """
        super().__init__()
        self.repo_id = repo_id if repo_id is not None else "lerobot_dataset"
        self.getitem_mode = getitem_mode
        if isinstance(root, str):
            self.root = Path(root)
        else:
            self.root = root
        log_on_main_process(
            colored(f"Building dataset: {self.root}", "blue", attrs=["bold"])
        )
        assert self.root is not None or self.repo_id is not None, (
            "Either root or repo_id must be provided."
        )

        self.image_transforms = image_augmentation
        self.image_to_tensor = image_to_tensor
        # log_on_main_process(f"Image transforms: {self.image_transforms}")
        self.dataset_postprocess = (
            robot_setup_config.data_transform.dataset_postprocessor
            if robot_setup_config is not None
            else dataset_postprocess
        )

        if policy_config is not None:
            self.sample_rate = policy_config.freq
            self.n_obs_steps = policy_config.n_obs_steps
            self.action_horizon = policy_config.chunk_size
            self.use_relative_action = policy_config.use_relative_action
            
            self.use_stepwise_action_stats = use_stepwise_action_stats
            # if self.use_stepwise_action_stats:
            #     assert self.use_relative_action, (
            #         "use_stepwise_action_stats is only supported for relative action."
            #     )
            # self.use_relative_pose = policy_config.use_relative_pose
            # if self.n_obs_steps == 1 and self.use_relative_pose:
            #     raise ValueError(
            #         "Using relative pose for n_obs_steps == 1 is not possible."
            #         "Please set n_obs_steps > 1 or use relative action."
            #     )
        else:
            assert n_obs_steps is not None, (
                "n_obs_steps must be provided if policy_config is not provided."
            )
            assert action_horizon is not None, (
                "action_horizon must be provided if policy_config is not provided."
            )
            assert use_relative_action is not None, (
                "use_relative_action must be provided if policy_config is not provided."
            )
            # assert use_relative_pose is not None, (
            #     "use_relative_pose must be provided if policy_config is not provided."
            # )
            self.n_obs_steps = n_obs_steps
            self.action_horizon = action_horizon
            self.use_relative_action = use_relative_action
            self.use_stepwise_action_stats = use_stepwise_action_stats
            # if self.use_stepwise_action_stats:
            #     assert self.use_relative_action, (
            #         "use_stepwise_action_stats is only supported for relative action."
            #     )
            # self.use_relative_pose = use_relative_pose
            self.sample_rate = sample_rate if sample_rate is not None else self.fps

        self.load_prompt = load_prompt
        self.use_prompt_augmentation = (
            use_prompt_augmentation if use_prompt_augmentation is not None else False
        )
        self.load_additional_info = load_additional_info
        self.normalize_images = normalize_images
        self.image_stats_preset = image_stats_preset

        # Affects padding and prompt loading.
        self.task_skill_prompt_ratio = (
            0.0 if task_skill_prompt_ratio is None else task_skill_prompt_ratio
        )
        self.long_horizon_training = long_horizon_training
        if self.task_skill_prompt_ratio > 0:
            assert self.long_horizon_training, (
                "task_skill_prompt_ratio is only supported for long horizon training."
            )

        assert video_backend in [
            "decord",
            "cache_all",
            "cache_zarr",
            "opencv",
        ], (
            f"Invalid video backend: {video_backend}, should be one of ['decord', 'pyav', 'cache_all', 'cache_zarr', 'opencv']"
        )
        self.video_backend = video_backend
        self.cache_video_frames = video_backend in ["cache_all", "cache_zarr"]
        if self.cache_video_frames:
            self.cache_video_workers = cache_video_workers if cache_video_workers else 4
            self.cache_frame_size = cache_frame_size

        # Define keys to load from the dataset.
        self.meta = LeRobotDatasetMetadata(
            self.repo_id,
            self.root,
            local_files_only=True,
            load_skill_metadata=self.long_horizon_training,
            meta_dict=meta_dict,
        )

        self.load_task_status = load_task_status
        if self.load_task_status:
            # If load task progress, we will need the ordered skill id sequence.
            # assert self.long_horizon_training, (
            #     "load_task_status is only supported for long horizon training."
            # )
            assert task_skill_prompt_ratio is None or task_skill_prompt_ratio == 0.0, (
                "task_skill_prompt_ratio is not supported for load_task_status."
            )
            self.skill_ids_sequence = self.meta.skill_ids_sequence
            logging.info(
                f"[LeRobotSingleDataset] Loading task progress. "
                f"Dataset skill id sequence: {self.skill_ids_sequence}"
            )

        # Load dataset action and pose representations.
        if self.use_relative_action:
            if robot_setup_config is not None:
                # Get the repr information for all the repr related features.
                self.post_dataset_repr_mapping = {
                    key: (feature_meta.rep, feature_meta.rep_kwargs)
                    for key, feature_meta in robot_setup_config.post_dataset_features.items()
                    if feature_meta.rep is not None
                }
                self.dataset_repr_mapping = {
                    key: (feature_meta.rep, feature_meta.rep_kwargs)
                    for key, feature_meta in robot_setup_config.dataset_features.items()
                    if feature_meta.rep is not None
                }
                # if self.use_relative_action:
                # Get action relativity information if we are using relative action.
                self.action_relative_to_pose = (
                    robot_setup_config.robot.action_relative_to_pose
                    if action_relative_to_pose is None
                    else action_relative_to_pose
                )
            else:
                self.post_dataset_repr_mapping = {
                    key: (feature_meta.get("rep", None), feature_meta.get("rep_kwargs", None))
                    for key, feature_meta in self.meta.features.items()
                    if feature_meta.get("rep", None) is not None
                }
                self.dataset_repr_mapping = {
                    key: (feature_meta.get("rep", None), feature_meta.get("rep_kwargs", None))
                    for key, feature_meta in self.meta.features.items()
                    if feature_meta.get("rep", None) is not None
                }
                # if self.use_relative_action:
                assert action_relative_to_pose is not None, (
                    "action_relative_to_pose must be provided"
                    "if robot_setup_config is not provided"
                    "and use_relative_action is True."
                )
                self.action_relative_to_pose = action_relative_to_pose

        self.run_dataset_postprocess = True  # Controlled by MultiDataset.
        self.query_parquet_only = False  # load only low-dim features.
        self.fill_missing_features = fill_missing_features
        # self.positive_example_dis = positive_example_dis

        # Feature key remapping.
        # TODO(multi-dataset): Current implementation has some strong assumptions:
        # - Assumption: the data postprocess is the same for all datasets, operation is on the remapped keys.
        # - aciton relative to pose is shared across datasets, hence need to remap the keys if there is any conflict.
        self.feature_key_remapping = feature_key_remapping
        # Ignore feature key need to take into account the feature key remapping.
        # The ignore feature keys are the remapped keys.
        self.set_ignore_feature_keys(
            robot_setup_config.ignore_feature_keys
            if robot_setup_config is not None
            else ignore_feature_keys
        )

        # Prepare episodes to load.
        if isinstance(episodes, str):
            # Handle the string format, e.g., "-300:-1" or 0:100
            slice_elements = episodes.split(":")
            if len(slice_elements) == 2:
                start, end = slice_elements
                step = 1
            elif len(slice_elements) == 3:
                start, end, step = slice_elements
            else:
                raise ValueError(f"Invalid episode string: {episodes}")
            episode_indices = np.arange(self.meta.total_episodes)
            slices = slice(int(start), int(end), int(step))
            episodes = episode_indices[slices].tolist()

        if quality_filter is not None:
            # TODO(Siyuan): Put the episode level filter here.
            quality_labels = self.meta.get_quality_labels()
            filtered_episodes = []
            for label in quality_filter:
                filtered_episodes.extend(quality_labels[label])
            if episodes is None:
                episodes = filtered_episodes
            else:
                episodes = [
                    episode for episode in episodes if episode in filtered_episodes
                ]
            episodes.sort()

        self.episodes = episodes if episodes is not None else self.meta.episodes
        log_on_main_process(
            colored(
                f"[LeRobotSingleDataset] Loading episodes: {len(self.episodes)}/{self.meta.total_episodes}.",
                "green",
                attrs=["bold"],
            )
        )

        # Setup quality sampling weights
        self.quality_filter = quality_filter
        self.quality_sample_ratio = quality_sample_ratio
        if self.quality_sample_ratio is not None:
            assert len(self.quality_sample_ratio) == len(self.quality_filter), (
                f"quality_sample_ratio length ({len(self.quality_sample_ratio)}) "
                f"must match quality_filter length ({len(self.quality_filter)})"
            )
            quality_weights = np.array(self.quality_sample_ratio)
            # Identify primary quality (weight == 1.0)
            self.primary_quality_indices = quality_weights == 1.0
            if not any(self.primary_quality_indices):
                raise ValueError(
                    "[LeRobotSingleDataset] No primary quality found. "
                    "Please set quality_sample_ratio to 1.0 for at least one quality."
                )
            # Store raw weights - will be balanced by quality group lengths in _setup_quality_sampling
            self.quality_sample_prob = None  # Will be set in _setup_quality_sampling
            log_on_main_process(
                colored(
                    f"[LeRobotSingleDataset] Quality sampling enabled with weights: {dict(zip(quality_filter, self.quality_sample_ratio))}",
                    "cyan",
                    attrs=["bold"],
                )
            )
        else:
            self.primary_quality_indices = None
            self.quality_sample_prob = None

        self.delta_timestamps = prepare_timestamps(
            sample_rate=self.sample_rate,
            horizon=self.action_horizon,
            n_obs_steps=self.n_obs_steps,
        )

        check_delta_timestamps(self.delta_timestamps, self.fps, tolerance_s=0.1)  # NOTE: Relieved for 29 fps UMI Dataset.
        self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)
        # logging.info(f"delta_indices: {self.delta_indices}, delta_timestamps: {self.delta_timestamps}")

        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(
            self.meta.episodes, self.episodes
        )
        # filter the frame indices using the skill id and quality filters.
        self.frame_indices = filter_frame_indices(
            self.episode_data_index,
            self.episodes,
            self.meta.episodes,
            select_skill_ids=skill_id_filter,
            select_skill_quality=quality_filter,
        )
        if self.frame_indices is not None:
            log_on_main_process(
                colored(
                    f"[LeRobotSingleDataset] Loading frames: {len(self.frame_indices)}/{self.meta.total_frames}, "
                    f"based on `{skill_id_filter=}` and `{quality_filter=}`.",
                    "green",
                    attrs=["bold"],
                )
            )

        # Build frame-to-quality mapping for quality sampling
        if self.quality_sample_ratio is not None and self.frame_indices is not None:
            from robot_common.dataset.dataset_utils.utils import (
                build_quality_frame_groups,
            )

            self.quality_frame_groups = build_quality_frame_groups(
                self.episode_data_index,
                self.episodes,
                self.meta.episodes,
                self.quality_filter,
            )
            self._setup_quality_sampling()
        else:
            self.quality_frame_groups = None
            self.quality_group_lengths = None

        # Initialize epoch for deterministic sampling
        # TODO: This doesn't take into account resuming from a checkpoint.
        self.set_epoch(0)

        self.consolidated = self.meta.stats is not None
        if self.consolidated:
            # Check if the stats are compatible with the current codebase.
            if not check_stats_compatibility(self.meta):
                self._compute_stats()
        else:
            self.consolidate()

        # Action stats is related to the policy setup so should be computed here.
        # NOTE: We prepare the action stats with the full dataset, so we will not 
        self._prepare_dataset_stats()

        if split is not None:
            if self.frame_indices is None:
                self.frame_indices = list(range(len(self)))
            # NOTE: A temp solution for reproducible splitting.
            train_indices, val_indices = random_split(
                self.frame_indices,
                train_ratio=train_ratio,
                seed=split_seed,
            )
            if split == "train":
                self.frame_indices = train_indices
                log_on_main_process(
                    colored(
                        f"[LeRobotSingleDataset] Train split: Using {len(train_indices)} frames for training.",
                        "green",
                        attrs=["bold"],
                    )
                )
            else: # split == "validation":
                log_on_main_process(
                    colored(
                        f"[LeRobotSingleDataset] Validation split: Using {len(val_indices)} frames for validation.",
                        "green",
                        attrs=["bold"],
                    )
                )
                self.frame_indices = val_indices

        # check_version_compatibility(self.repo_id, self.meta._version, CODEBASE_VERSION)
        # check_timestamps_sync(
        #     self.hf_dataset, self.episode_data_index, self.fps, tolerance_s=1e-4
        # )

    def _remap_feature_key(self, original_key: str) -> str:
        """
        Remap the feature key to the new key.
        If the key is not in the remapping, return the original key.
        If the remapping is None, return the original key.
        If the key is not in the remapping, return the original key.
        """
        if self.feature_key_remapping is None:
            return original_key
        return self.feature_key_remapping.get(original_key, original_key)

    def _inverse_remap_feature_key(self, remapped_key: str) -> str:
        """
        Inverse the feature key remapping.
        """
        if self.feature_key_remapping is None:
            return remapped_key
        return {v: k for k, v in self.feature_key_remapping.items()}.get(
            remapped_key, remapped_key
        )

    def _remap_feature_dict(self, feature_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Remap the feature dict, either for feature dictionary or stats dictionary in the structure of:
        {
            "key_1": ...,
            "key_2": ...,
            ...
        }

        with the feature key remapping:
        {
            "key_1": "new_key_1",
            "key_2": "new_key_2",
            ...
        }
        the feature dict will be remapped to:
        {
            "new_key_1": ...,
            "new_key_2": ...,
            ...
        }
        """
        for original_key, remapped_key in self.feature_key_remapping.items():
            if original_key in feature_dict:
                feature_dict[remapped_key] = feature_dict.pop(original_key)
        return feature_dict

    def set_run_dataset_postprocess(self, enable: bool):
        """
        Set the dataset postprocess.
        """
        self.run_dataset_postprocess = enable

    def set_dataset_postprocess(
        self,
        dataset_postprocess: Callable | None = None,
    ):
        """
        Set the dataset postprocess.
        """
        self.dataset_postprocess = dataset_postprocess

    def set_ignore_feature_keys(self, ignore_feature_keys: List[str] | None):
        """
        Set the ignore feature keys.
        If the feature key remapping is not None, the ignore feature keys are the remapped keys.
        so we need to inverse the remapping to get the original keys and ignore them.
        """
        if ignore_feature_keys is not None:
            if self.feature_key_remapping is None:
                self.ignore_feature_keys = set(ignore_feature_keys)
            else:
                self.ignore_feature_keys = set(
                    [
                        self._inverse_remap_feature_key(key)
                        for key in ignore_feature_keys
                    ]
                )
        else:
            self.ignore_feature_keys = set()
        # Separate to ignore video_keys
        self.ignore_video_keys = set()  # Skip video query to save time
        self.ignore_lowdim_keys = set()
        for key in self.ignore_feature_keys:
            if key.startswith(OBS_IMAGE_PREFIX):
                if key in self.meta.video_keys:
                    self.ignore_video_keys.add(key)
                else:
                    logging.info(
                        f"[LeRobotSingleDataset] Ignore video key: {key} but it is not in the video keys of this dataset."
                    )
            else:
                if key in self.meta.state_keys or key in self.meta.action_keys:
                    self.ignore_lowdim_keys.add(key)
                else:
                    logging.info(
                        f"[LeRobotSingleDataset] Ignore state key: {key} but it is not in the state keys of this dataset."
                    )
        if len(self.ignore_video_keys) > 0:
            log_on_main_process(
                colored(
                    f"[LeRobotSingleDataset] Ignore video keys: {self.ignore_video_keys}",
                    "red",
                    attrs=["bold"],
                )
            )
        if len(self.ignore_lowdim_keys) > 0:
            log_on_main_process(
                colored(
                    f"[LeRobotSingleDataset] Ignore state keys: {self.ignore_lowdim_keys}",
                    "red",
                    attrs=["bold"],
                )
            )

    def set_epoch(self, epoch: int):
        """
        Set the epoch for the dataset.
        No actual use... just for compatibility with multi-dataset.
        """
        self.epoch = epoch

    def _setup_quality_sampling(self):
        """
        Setup data structures for efficient quality-based sampling.
        Automatically balances weights by quality group lengths.
        """
        self.quality_group_lengths = np.array(
            [len(self.quality_frame_groups[quality]) for quality in self.quality_filter]
        )

        # Log statistics
        for quality, length in zip(self.quality_filter, self.quality_group_lengths):
            log_on_main_process(
                colored(
                    f"[LeRobotSingleDataset] Quality '{quality}': {length} frames",
                    "cyan",
                )
            )

        # Balance weights by quality group lengths and normalize to probabilities
        # This ensures smaller quality groups aren't oversampled relative to larger ones
        if self.primary_quality_indices is not None:
            quality_weights = np.array(self.quality_sample_ratio)
            balanced_weights = quality_weights * self.quality_group_lengths
            self.quality_sample_prob = balanced_weights / balanced_weights.sum()

            log_on_main_process(
                colored(
                    f"[LeRobotSingleDataset] Balanced quality probabilities: {dict(zip(self.quality_filter, self.quality_sample_prob))}",
                    "cyan",
                )
            )

            # Calculate effective dataset length based on primary quality
            # This ensures primary quality is fully covered in one epoch
            self.quality_based_length = int(
                (self.quality_group_lengths / self.quality_sample_prob)[
                    self.primary_quality_indices
                ].max()
            )
            log_on_main_process(
                colored(
                    f"[LeRobotSingleDataset] Quality-based sampling: {self.quality_based_length} samples/epoch "
                    f"(total frames: {len(self.frame_indices)})",
                    "cyan",
                    attrs=["bold"],
                )
            )
        else:
            self.quality_based_length = len(self.frame_indices)

    def _sample_quality_frame(self, idx: int) -> int:
        """
        Sample a frame index based on quality sampling weights.
        Similar to multi-dataset's sample_step but for quality groups.

        Args:
            idx: Index in the quality-based sampling space (0 to quality_based_length-1)

        Returns:
            Actual frame index from the selected quality group
        """
        # Create deterministic seed from epoch, index, and a quality-specific seed
        seed = safe_hash((self.epoch, idx, "quality_sampling"))
        rng = np.random.default_rng(seed)

        # Sample quality group based on probabilities
        quality_idx = rng.choice(len(self.quality_filter), p=self.quality_sample_prob)
        quality_label = self.quality_filter[quality_idx]

        # Sample random frame from the chosen quality group
        frame_idx = rng.choice(len(self.quality_frame_groups[quality_label]))
        actual_frame_idx = self.quality_frame_groups[quality_label][frame_idx]

        return actual_frame_idx

    # Those properties are used to access the meta info from outside.
    # If we have the feature key remapping, all the info will be remapped to the new key.
    # While within this class itself, the meta will not be modified.
    @property
    def stats(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Within this class itself, the stats is stored in the meta.stats which should not be modified.
        This method is used to remap the stats key to the new key if the feature key remapping is not None.
        Stats Meta:
        {
            "key_1": {
                "min": torch.Tensor,
                "max": torch.Tensor,
                "mean": torch.Tensor,
                "std": torch.Tensor,
                "q01": torch.Tensor,
                "q99": torch.Tensor,
            }, ...
        }
        """
        inner_stats = self.meta.stats
        if self.image_stats_preset is not None:
            # TODO(Siyuan): Test this.
            log_on_main_process(
                colored(
                    f"Using image stats preset: {self.image_stats_preset}.",
                    "red",
                    attrs=["bold"],
                )
            )
            image_stats_preset = load_image_stats_preset(self.image_stats_preset)
            # for k in self.meta.features_keys:
            inner_stats = {
                k: v if k not in self.meta.visual_keys else {**v, **image_stats_preset}
                for k, v in inner_stats.items()
            }
        # print(inner_stats)
        if self.feature_key_remapping is None:
            return inner_stats
        else:
            return {self._remap_feature_key(k): v for k, v in inner_stats.items()}

    # @property
    # def info(self) -> Dict[str, Any]:
    #     return self.meta.info

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.meta.fps

    @property
    def num_frames(self) -> int:
        """Number of frames in selected episodes."""
        return (
            len(self.frame_indices)
            if self.frame_indices is not None
            else (
                len(self.hf_dataset)
                if self.hf_dataset is not None
                else self.meta.total_frames
            )
        )

    @property
    def num_episodes(self) -> int:
        """Number of episodes selected."""
        return (
            len(self.episodes)
            if self.episodes is not None
            else self.meta.total_episodes
        )

    @cached_property
    def features(self) -> Dict[str, Dict]:
        if self.feature_key_remapping is None:
            return self.meta.features
        else:
            return {
                self._remap_feature_key(k): v for k, v in self.meta.features.items()
            }

    @property
    def hf_features(self) -> datasets.Features:
        """Features of the hf_dataset."""
        if self.hf_dataset is not None:
            return self.hf_dataset.features
        else:
            return get_hf_features_from_features(self.meta.features)

    def cache_video(self):
        """
        Maybe caching the video frames to speed up sampling if cache_video_frames is True.
        """
        if not self.cache_video_frames:
            return
        if len(self.meta.video_keys) > 0:
            self.video_cache = None
            if self.video_backend == "cache_current":
                # TODO: Untested.
                log_on_main_process("Use dynamic cache for video frames.")
                self.video_cache = VideoSharedCache(size=tuple(self.cache_frame_size))
            elif self.video_backend == "cache_all":
                self.video_cache = VideoCache(
                    size=tuple(self.cache_frame_size),
                    num_workers=self.cache_video_workers,
                )
                episodes_to_cache = (
                    self.episodes
                    if self.episodes is not None
                    else range(self.meta.total_episodes)
                )
                log_on_main_process("Caching video frames to memory.")
                self.video_cache.load(
                    episodes_to_cache, self.meta, self.meta.video_keys
                )
            elif self.video_backend == "cache_zarr":
                self.video_cache = VideoFileCache(
                    size=tuple(self.cache_frame_size),
                    num_workers=self.cache_video_workers,
                    cache_dir=self.root / "video_cache",
                )
                episodes_to_cache = (
                    self.episodes
                    if self.episodes is not None
                    else range(self.meta.total_episodes)
                )
                log_on_main_process(
                    "Caching video to zarr.DirectoryStore at {self.root / 'video_cache'}."
                )
                self.video_cache.load(
                    episodes_to_cache, self.meta, self.meta.video_keys
                )
            else:
                log_on_main_process("Using online query for video frames.")

    def load_hf_dataset(self) -> datasets.Dataset:
        """
        hf_dataset contains all the observations, states, actions, rewards, etc.

        this can filter only the episode level labels.
        """
        root_path = str(self.root)

        if self.episodes is None:
            # Load the entire dataset.
            path = f"{root_path}/data"
            hf_dataset = load_dataset("parquet", data_dir=path, split="train")
        else:
            # Load the selected episodes - used to exclude discarded episodes.
            files = [
                f"{root_path}/{self.meta.get_data_file_path(ep_idx)}"
                for ep_idx in self.episodes
            ]
            hf_dataset = load_dataset("parquet", data_files=files, split="train")
        hf_dataset.set_transform(hf_transform_to_torch)
        return hf_dataset

    def update_delta_timestamps(
        self, delta_timestamps: Dict[str, List[float]] | None = None
    ):
        # TODO: Not updated to new format.
        self.delta_timestamps = delta_timestamps
        check_delta_timestamps(self.delta_timestamps, self.fps, tolerance_s=1e-4)
        self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)

    def get_episode_frame(self, episode: int, frame: int, keys: str = None):
        """
        Get frame using local index within the episode. Currently returns low-dim only.
        This function is currently used by mimic dataset to get the initial states.
        """
        # index of the episode in self.episodes
        ep_index_loaded = (
            self.episodes.index(episode) if self.episodes is not None else episode
        )

        ep_start = self.episode_data_index["from"][ep_index_loaded]
        ep_end = self.episode_data_index["to"][ep_index_loaded]

        global_frame_index = ep_start + frame
        assert global_frame_index < ep_end, (
            f"invalid frame index {frame} for episode {episode} of length {ep_start - ep_end}."
        )

    def _get_global_hf_query_indices(
        self,
        idx: int,
        ep_idx_loaded: int,
        ep_idx: int,
        segment_by_skill: bool,
    ) -> tuple[Dict[str, List[int | bool]], Dict[str, List[bool]]]:
        """
        Get the query indices and padding in global frame index in the loaded dataset order.
        For long horizon training, this method uses breakpoints provided by get_episode_global_index_long_horizon
        to identify sub-task boundaries.

        Returns:
            query_indices (Dict[str, List[int | bool]]): {"observation": [...], "action": [...]}
            padding (Dict[str, List[bool]]): {"observation": [...], "action": [...]}
        """
        ep_start = self.episode_data_index["from"][ep_idx_loaded]
        ep_end = self.episode_data_index["to"][ep_idx_loaded]
        skill_breakpoints = None

        # When using long horizon training, get the sub-task segment boundaries
        if segment_by_skill:
            # Get skill_breakpoints for this episode - safely access with default None
            skill_breakpoints = self.meta.episodes[ep_idx]["frame_labels"]["skill"][
                "breakpoints"
            ]
            assert skill_breakpoints is not None, (
                f"No breakpoints found for episode {ep_idx}"
            )
            if len(skill_breakpoints) == 0:
                global_segment_start = ep_start.item()
                global_segment_end = ep_end.item()
            else:
                local_idx = idx - ep_start.item()
                insert_pos = np.searchsorted(skill_breakpoints, local_idx, side="right")
                if insert_pos == 0:
                    segment_start = 0
                    segment_end = skill_breakpoints[0]
                elif insert_pos == len(skill_breakpoints):
                    segment_start = skill_breakpoints[-1]
                    segment_end = ep_end.item() - ep_start.item()
                else:
                    segment_start = skill_breakpoints[insert_pos - 1]
                    segment_end = skill_breakpoints[insert_pos]

                # Calculate segment boundaries
                # This is the global skill segment boundary.
                global_segment_start = ep_start.item() + segment_start
                global_segment_end = ep_start.item() + segment_end
        else:
            # This is the global episode segment boundary.
            global_segment_start = ep_start.item()
            global_segment_end = ep_end.item()

        # NOTE: If long horizon training is used, the task progress is calculated skill segment boundary.
        # Otherwise, it is calculated based on the episode segment boundary (whole task level).
        task_progress = (idx - global_segment_start) / (global_segment_end - global_segment_start - 1)

        # The only change - use scalar values for calculation
        query_indices = {
            key: [
                max(
                    global_segment_start,
                    min(global_segment_end - 1, idx + delta),
                )
                for delta in delta_idx
            ]
            for key, delta_idx in self.delta_indices.items()
        }

        # NOTE(stage_prediction): This only check if the action is right padded.
        # As if the action chunk is right padded, then the next action chunk to predict during inference will be the next skill
        is_action_padded = idx + self.action_horizon - self.n_obs_steps >= global_segment_end

        padding = None
        if self.load_additional_info:
            # currently only returns `action_is_pad` and `observation_is_pad`.
            # More fine-grained padding will be returned in the multi-dataset class.
            padding = {  # Pad values outside of current episode range
                f"{key}_is_pad": torch.BoolTensor(
                    [
                        (idx + delta < global_segment_start)
                        | (idx + delta >= global_segment_end)
                        for delta in delta_idx
                    ]
                )
                for key, delta_idx in self.delta_indices.items()
            }
        return query_indices, padding, is_action_padded, task_progress

    def _get_video_query_indices(
        self,
        idx: int,
        ep_idx_loaded: int,
    ) -> List[int]:
        """
        Get the query indices within the current episode.

        Returns:
            query_video_indices (List[int]): [...], the indices of the video frames to query.
        """
        ep_start = self.episode_data_index["from"][ep_idx_loaded]
        if self.delta_indices is None:
            return [idx - ep_start.item()]  # Local frame index in the current episode.
        ep_end = self.episode_data_index["to"][ep_idx_loaded]
        local_delta_indices = [
            max(ep_start.item(), min(ep_end.item() - 1, idx + delta)) - ep_start.item()
            for delta in self.delta_indices[OBS_PREFIX]
        ]
        return local_delta_indices

    def _get_video_query_timestamps(
        self,
        current_ts: float,
        query_indices: Dict[str, List[int]] | None = None,
    ) -> List[float]:
        """
        Get the query timestamps for the video keys.

        Returns:
            query_timestamps (List[float]): [...], the timestamps of the video frames to query.
        """
        if query_indices is not None:
            timestamps = self.hf_dataset.select(query_indices[OBS_PREFIX])["timestamp"]
            query_timestamps = torch.stack(timestamps).tolist()
        else:
            query_timestamps = [current_ts]
        return query_timestamps

    def _query_hf_dataset(self, query_indices: Dict[str, List[int]]) -> Dict:
        """
        Query all the keys in the hf dataset except for video keys.
        We simplified the query by assuming all observation keys share the same query_indices (same num of obs steps),
        while the action key has its own query_indices.

        Args:
            query_indices (Dict[str, List[int]]): {"observation": [...], "action": [...]}

        Returns:
            Dict: {"feature_key": torch.Tensor, ..., "action": torch.Tensor}
        """
        query_result = {}

        observation_query = self.hf_dataset.select(query_indices[OBS_PREFIX])
        for key in self.meta.state_keys + self.meta.image_keys:
            key_query_result = torch.stack(observation_query[key])
            if key_query_result.ndim == 1:
                key_query_result = key_query_result.unsqueeze(-1)
            query_result[key] = key_query_result

        action_query = self.hf_dataset.select(query_indices[ACTION])
        for key in self.meta.action_keys:
            key_query_result = torch.stack(action_query[key])
            if key_query_result.ndim == 1:
                key_query_result = key_query_result.unsqueeze(-1)
            query_result[key] = key_query_result
        return query_result

    def _pad_missing_frames(
        self, video_key: str, num_frames: int, to_tensor: bool = True
    ) -> torch.Tensor | np.ndarray:
        video_shape = self.meta.features[video_key]["shape"]  # (H, W, C)
        if to_tensor:
            frames = torch.zeros(
                num_frames,
                video_shape[2],
                video_shape[0],
                video_shape[1],
                dtype=torch.float32
                if self.normalize_images
                else torch.uint8,
            )  # (T, C, H, W)
        else:
            frames = np.zeros(
                num_frames,
                video_shape[0],
                video_shape[1],
                video_shape[2],
                dtype=(np.float32 if self.normalize_images else np.uint8),
            )  # (T, C, H, W)
        return frames

    def _get_video_frames(
        self,
        ep_idx: int,
        query_indices: List[int],
        to_tensor: bool = True,
        # ignore_video_keys: List[str] = [],
    ) -> Dict:
        """
        Get video frames from the video cache.

        Returns:
            Dict: {video_key: frames as tensor shaped (T, C, H, W)}
        """
        item = {}
        for video_key in self.meta.video_keys:
            if video_key in self.ignore_video_keys:
                # log_on_main_process(f"[LeRobotSingleDataset] Ignoring video key: {video_key}")
                continue
            video_path = self.root / self.meta.get_video_file_path(ep_idx, video_key)
            if video_path.exists():
                try:
                    frames = get_frames_by_indices(
                        video_path.as_posix(),
                        query_indices,
                        self.video_backend,
                        to_tensor=to_tensor,
                    )
                except Exception as e:
                    logging.warning(
                        f"Error getting frames for {video_key} @ episode {ep_idx} querying {query_indices}: {e}, filling with zeros."
                    )
                    if self.fill_missing_features:
                        frames = self._pad_missing_frames(
                            video_key, len(query_indices), to_tensor
                        )
                    else:
                        raise e
            else:
                if self.fill_missing_features:
                    # TODO: deprecate this. we have a better way to handle this.
                    frames = self._pad_missing_frames(
                        video_key, len(query_indices), to_tensor
                    )
                else:
                    raise FileNotFoundError(f"Video file not found: {video_path}")
            item[video_key] = frames
        return item

    def _add_padding_keys(self, item: Dict, padding: Dict[str, List[bool]]) -> Dict:
        for key, val in padding.items():
            item[key] = torch.BoolTensor(val)
        return item

    def _get_hf_dataset(
        self, idx, ep_index_loaded, ep_idx, segment_by_skill
    ) -> tuple[Dict, Dict]:
        """Get items from the hf dataset, including all the keys except the video keys.

        Args:
            idx (int): Global frame index in the dataset.
            ep_index_in_dataset (int): this is the #th episode loaded in the dataset,
                not the actual episode index.
            ep_idx (int): Actual episode index.
        Returns:
            tuple[Dict, Dict]: query_result, padding
        """
        query_indices, padding, is_action_padded, task_progress = self._get_global_hf_query_indices(
            idx, ep_index_loaded, ep_idx, segment_by_skill
        )
        query_result = self._query_hf_dataset(query_indices)
        return query_result, padding, query_indices, is_action_padded, task_progress

    def _get_cached_video_frames(
        self, ep_idx: int, query_video_indices: List[int]
    ) -> Dict:
        """Get video frames from the cache.

        Args:
            idx (int): Global frame index in the dataset.
            ep_idx (int): Actual episode index.
            ep_index_in_dataset (int): this is the #th episode loaded in the dataset,
                not the actual episode index.
        Returns:
            Dict: dicted of queriedvideo frames.
        """
        if self.video_backend == "cache_all" or self.video_backend == "cache_zarr":
            # query constructed cache with all video frames.
            video_frames = self.video_cache.query(ep_idx, query_video_indices)
        elif self.video_backend == "cache_current":
            # Blocking query - will update the cache dynamically so blocking may be needed.
            video_frames = self.video_cache.block_query(
                ep_idx, self.meta, query_video_indices
            )
        else:
            raise NotImplementedError(
                "Only 'all' and 'current' are supported for video caching."
            )
        return video_frames

    def __getitem_skill__(self, idx) -> Dict[str, Any]:
        """
        Get item for planning. Returns video frames and skill sequence from episode metadata.

        Args:
            idx: Global frame index in the dataset

        Returns:
            Dict containing:
                - Video frames for each video key
                - Skill sequence for the current episode
                - Current episode index
        """
        hf_dataset_item = self.hf_dataset[idx]  # does not include video frames.
        item = {}

        # Get episode info for accessing metadata
        ep_idx = hf_dataset_item["episode_index"].item()
        ep_index_loaded = (
            self.episodes.index(ep_idx) if self.episodes is not None else ep_idx
        )

        # Get skill sequence from episode metadata using the same pattern as breakpoints
        try:
            skill_sequence = self.meta.episodes[ep_idx]["frame_labels"]["skill"][
                "skill_sequence"
            ]
            item["skill_sequence"] = skill_sequence
        except KeyError:
            # Fallback to empty list if skill sequence is not found
            logging.warning(f"No skill sequence found for episode {ep_idx}")
            item["skill_sequence"] = []

        # Add episode index for reference
        item["current_skill"] = self.hf_dataset[idx]["skill_id"]
        # Get video frames if they exist
        if len(self.meta.video_keys) > 0:
            query_video_indices = self._get_video_query_indices(idx, ep_index_loaded)
            if self.cache_video_frames:
                video_frames = self._get_cached_video_frames(
                    ep_idx, query_video_indices
                )
            else:
                video_frames = self._get_video_frames(
                    ep_idx, query_video_indices, to_tensor=self.image_to_tensor
                )

            # Apply normalization if needed
            if self.normalize_images:
                video_frames = dict_apply(
                    video_frames, lambda x: x.type(torch.float32) / 255.0
                )
                item.update(video_frames)
            # Add video frames to the returned dictionary
            item.update(video_frames)

        return item

    def __getitem_condition_check__(self, idx) -> Dict[str, Any]:
        """
        Get item for condition check. Returns only video frames and skill conditions.

        Args:
            idx: Global frame index in the dataset
            timelength: The length of the time sequence to sample, (Unit: second)
            sample_rate: The sample rate of the time sequence, (Unit: frame/second)
        Returns:
            Dict containing:
                - Video frames for each video key
                - Initial condition for current skill
                - Terminal condition for current skill
        """
        hf_dataset_item = self.hf_dataset[idx]
        item = {}
        metadata = {}
        item["frame_index"] = idx

        # Get the current skill ID from the frame data
        skill_id = hf_dataset_item["skill_id"]

        # Get skill metadata to access conditions
        skill_metadata = self.meta.get_skill_metadata(skill_id)

        # Add initial and terminal conditions
        metadata["initial_condition"] = skill_metadata.get_initial_condition()
        metadata["terminal_condition"] = skill_metadata.get_terminal_conditions_set()
        metadata["objects_grounding"] = skill_metadata.get_objects_grounding()

        # Get episode info for video frame access
        ep_idx = hf_dataset_item["episode_index"].item()
        ep_index_loaded = (
            self.episodes.index(ep_idx) if self.episodes is not None else ep_idx
        )

        # Get video frames if they exist
        if len(self.meta.video_keys) > 0:
            query_video_indices = self._get_video_query_indices(idx, ep_index_loaded)
            if self.cache_video_frames:
                video_frames = self._get_cached_video_frames(
                    ep_idx, query_video_indices
                )
            else:
                # The missing video frames will be filled with zeros inside of `_get_video_frames`.
                video_frames = self._get_video_frames(
                    ep_idx, query_video_indices, to_tensor=self.image_to_tensor
                )
            if self.normalize_images:
                video_frames = dict_apply(
                    video_frames, lambda x: x.type(torch.float32) / 255.0
                )
            # if convert_to_pil:
            # TODO: Make this configurable. This is a temp hack.
            convert_to_pil = True
            if convert_to_pil:
                from PIL import Image

                for key in video_frames:
                    this_pil_frames = []
                    for step in range(video_frames[key].shape[0]):
                        this_pil_frame = Image.fromarray(
                            video_frames[key][step].permute(1, 2, 0).numpy()
                        )
                        # Test save the image for sanity check.
                        # this_pil_frame.save(f"outputs/test_{key}_{step}.png")
                        this_pil_frames.append(this_pil_frame)
                    video_frames[key] = (
                        this_pil_frames
                        if len(this_pil_frames) > 0
                        else this_pil_frames[0]
                    )

            item = {**item, **video_frames}
            # print(f"item: {item}")
        return item, metadata

    # def _get_task_progress(self, idx, ep_index_loaded):
    #     """
    #     TODO(termination_prediction): Revisit this.
    #     """
    #     ep_start = self.episode_data_index["from"][ep_index_loaded]
    #     ep_end = self.episode_data_index["to"][ep_index_loaded]
    #     frame_length = ep_end.item() - ep_start.item()

    #     cur_frame = self.hf_dataset[idx]
    #     cur_left_pos = cur_frame["observation_states_ee_pose_left"][0:3]
    #     cur_right_pos = cur_frame["observation_states_ee_pose_right"][0:3]
    #     end_frame = self.hf_dataset[ep_end.item() - 1]
    #     end_left_pos = end_frame["observation_states_ee_pose_left"][0:3]
    #     end_right_pos = end_frame["observation_states_ee_pose_right"][0:3]
    #     delta_dis = (
    #         np.linalg.norm(cur_right_pos - end_right_pos).item()
    #         + np.linalg.norm(cur_left_pos - end_left_pos).item()
    #     )
    #     # the last positive example frames delta_dis < self.positive_example_dis
    #     positive_example = (ep_end.item() - idx < frame_length // 2) and (
    #         delta_dis < self.positive_example_dis
    #     )
    #     return positive_example

    def __getitem__(self, idx) -> Dict[str, Any]:
        if self.getitem_mode == "condition_check":
            return self.__getitem_condition_check__(idx)
        # elif self.getitem_mode == "skill":
        #     return self.__getitem_skill__(idx)
        # else:
        #     raise ValueError(f"Invalid getitem mode: {self.getitem_mode}")

        # threadpool_limits(1)
        # Handle quality-based sampling if enabled
        if self.quality_sample_prob is not None:
            # Use quality sampling to get actual frame index
            idx = self._sample_quality_frame(idx)
        elif self.frame_indices is not None:
            # Use regular frame filtering
            idx = self.frame_indices[idx]  # Convert to valid frame index.

        item = {}
        metadata = {}
        hf_dataset_item = self.hf_dataset[idx]  # does not include video frames.
        if self.load_additional_info:
            for key in DEFAULT_FEATURES:
                metadata[key] = hf_dataset_item[key]

        if self.long_horizon_training and self.task_skill_prompt_ratio > 0:
            use_skill_segment = random.random() > self.task_skill_prompt_ratio
        else:
            use_skill_segment = self.long_horizon_training
        if self.load_prompt:
            item[PROMPT_PREFIX], use_skill_segment = self._get_prompt(
                item=hf_dataset_item,
                use_skill_prompt=use_skill_segment,
            )

        ep_idx = hf_dataset_item["episode_index"].item()  # The real episode index.
        ep_index_loaded = (
            self.episodes.index(ep_idx) if self.episodes is not None else ep_idx
        )

        # Whether to use skill segment or training as an entire task.
        # - If training as an entire task, use the task description and not segment the task.
        # - If using skill segment, use the skill description and segment the task by skill breakpoints.

        # 1. Get low dim features
        if self.delta_indices is not None:
            # delta indices must be set if using multiple steps of observations.
            query_result, padding, _, _, task_progress = self._get_hf_dataset(
                idx, ep_index_loaded, ep_idx, segment_by_skill=use_skill_segment
            )

            if self.use_relative_action:
                for action_key, parent_pose_key in self.action_relative_to_pose.items():
                    # TODO: added for umi action relative to itself. test if this is correct.
                    parent_pose_is_action = parent_pose_key.startswith(ACTION)
                    query_result[action_key] = self._get_relative_action(
                        parent_pose=query_result[parent_pose_key][
                            self.n_obs_steps - 1
                        ],  # The last observation step.
                        action=query_result[action_key],
                        # TODO: Use the dataset_feature from the robot setup config instead of the meta.features.
                        # action_rep=self.meta.features[action_key]["rep"],
                        # pose_rep=self.meta.features[parent_pose_key]["rep"],
                        action_rep=self.dataset_repr_mapping[action_key][0],
                        action_rep_kwargs=self.dataset_repr_mapping[action_key][1],
                        pose_rep=self.dataset_repr_mapping[parent_pose_key][0],
                        pose_rep_kwargs=self.dataset_repr_mapping[parent_pose_key][1],
                        parent_pose_is_action=parent_pose_is_action,
                    )
            # if self.use_relative_pose:
            #     # This must be done after the action is converted to relative ones.
            #     for pose_key in self.meta.pose_keys:
            #         query_result[pose_key] = self._get_relative_pose(
            #             parent_pose=query_result[pose_key][self.n_obs_steps - 1],
            #             pose=query_result[pose_key],
            #             pose_rep=self.meta.features[pose_key]["rep"],
            #         )

            if self.load_additional_info:
                # item = {**item, **padding}
                metadata = {**metadata, **padding}
            for key, val in query_result.items():
                item[key] = val

            if self.load_task_status:
                # NOTE: This naming is confusing cuz this progress could either be task level or skill level.
                # But for now we will use it for both.
                # Whether it is task level or skill level is determined by the long_horizon_training flag.
                item["skill_progress"] = torch.tensor([task_progress], dtype=torch.float32)

                # NOTE: The following code is for skill stage index. Not used for now.
                # this_skill_id = hf_dataset_item["skill_id"]
                # this_stage_idx = self.skill_ids_sequence.index(this_skill_id)
                # if is_action_padded and this_stage_idx < len(self.skill_ids_sequence) - 1:
                #     next_skill_id = this_stage_idx + 1
                # else:
                #     next_skill_id = this_stage_idx
                # item["skill_stage"] = this_stage_idx
                # item["skill_stage_next_chunk"] = next_skill_id

        if self.query_parquet_only:
            # Filter out unused fields that might cause variable length issues
            # filtered_item = {}
            # for key, value in item.items():
            #     # TODO: Remove the state field in simulator.
            #     # if key != "states":  # Exclude states field as it's not used in training
            #     filtered_item[key] = value
            # return filtered_item
            try:
                return (
                    self.dataset_postprocess(item, idx=idx) if self.run_dataset_postprocess else item
                )
            except Exception as e:
                print(f"Error applying dataset postprocess on index {idx}: {e}")
                raise e
        # 2. Get video frames
        if len(self.meta.video_keys) > 0:
            query_video_indices = self._get_video_query_indices(idx, ep_index_loaded)
            if self.cache_video_frames:
                video_frames = self._get_cached_video_frames(
                    ep_idx, query_video_indices
                )
            else:
                # The missing video frames will be filled with zeros inside of `_get_video_frames`.
                video_frames = self._get_video_frames(
                    ep_idx, query_video_indices, to_tensor=self.image_to_tensor
                )
            if self.normalize_images:
                video_frames = dict_apply(
                    video_frames, lambda x: x.type(torch.float32) / 255.0
                )
            item = {**item, **video_frames}
            if self.image_transforms:
                # Image augmentation is done here.
                for cam in self.meta.visual_keys:
                    if cam in self.ignore_video_keys:
                        continue
                    item[cam] = self.image_transforms(item[cam])
        # 3. Get prompt from skill or task metadata.

        if self.run_dataset_postprocess:
            # - As a part of the data processing pipeline in the robot setup config.
            # - This can be overriden by policy config.
            # - run_dataset_postprocess is controlled by multi-dataset config.
            # - If the dataset is a multi-dataset, the postprocess will be applied outside of this class.
            try:
                item = self.dataset_postprocess(item)
            except Exception as e:
                print(f"Error applying dataset postprocess on index {idx}: {e}")
                raise e

        if self.ignore_feature_keys:
            # video keys are ignored in _get_video_frames__
            # TODO: There is issue in multi-dataset one.
            for key in self.ignore_lowdim_keys:
                if key in item:
                    del item[key]

        if self.feature_key_remapping is not None:
            # Remap the feature keys to the remapped keys.
            item = self._remap_feature_dict(item)
            # TODO: Remap metadata, if applicable.
            # Now we do not have padding masks here so no need to remap metadata.
            # metadata = self._remap_metadata(metadata)

        # if self.positive_example_dis > 0.0:
        #     # For termination state prediction.
        #     positive_example = self._add_progress_label(idx, ep_index_loaded)
        #     # TODO: Put this in metadata instead of item.
        #     metadata["progress_label"] = (
        #         torch.tensor([1.0], dtype=torch.float32)
        #         if positive_example
        #         else torch.tensor([0.0], dtype=torch.float32)
        #     )
        return item, None if len(metadata) == 0 else metadata

    def _get_prompt(
        self,
        item: Dict[str, torch.Tensor],
        use_skill_prompt: bool,
    ) -> tuple[str, bool]:
        has_skill_label = item["skill_id"] is not None and item["skill_id"] != "none"

        if has_skill_label and use_skill_prompt:
            # for long horizon tasks, we use the skill description.
            prompt = self.meta.get_skill_description(
                item["skill_id"], use_augmentation=self.use_prompt_augmentation
            )
            is_skill_prompt = True
        else:
            # TODO: Currently no augmentation for task description.
            prompt = self.meta.get_task_from_episode_metadata(
                item["episode_index"].item()
            )
            is_skill_prompt = False
            if ":" in prompt and has_skill_label:
                # There is no valid labelling for the task, falling back to skill description.
                prompt = self.meta.get_skill_description(
                    item["skill_id"], use_augmentation=self.use_prompt_augmentation
                )
                is_skill_prompt = True

        # logging.info(f"@=> selected prompt: {prompt}, use_skill_prompt: {use_skill_prompt}")
        return prompt, is_skill_prompt

    def _get_relative_action(
        self,
        parent_pose: torch.Tensor,
        action: torch.Tensor,
        action_rep: str,
        action_rep_kwargs: Dict[str, Any] | None,
        pose_rep: str,
        pose_rep_kwargs: Dict[str, Any] | None,
        parent_pose_is_action: bool = False,
    ) -> torch.Tensor:
        """
        Convert pose gripper action to relative action.

        TODO: Now not supporting actions with kwargs - a big problem here.
        TODO: We have a strong assumption here that the last dimension of
            the parent pose is the gripper pose if it is an action.
        """
        action_rep_kwargs = action_rep_kwargs or {}
        pose_rep_kwargs = pose_rep_kwargs or {}
        action_cls = PoseGripperAction.from_rep(action, from_rep=action_rep, **action_rep_kwargs)
        if not parent_pose_is_action:
            pose_tf = Transform.from_rep(parent_pose, from_rep=pose_rep, **pose_rep_kwargs)
        else:
            pose_tf = Transform.from_rep(parent_pose[..., :-1], from_rep=pose_rep, **pose_rep_kwargs)
        action_cls.to_relative(pose_tf)
        return torch.from_numpy(
            action_cls
            .to_rep(action_rep, **action_rep_kwargs)
            .astype(np.float32)
        )

    # def _get_relative_pose(
    #     self,
    #     parent_pose: torch.Tensor,
    #     pose: torch.Tensor,
    #     pose_rep: str,
    # ) -> torch.Tensor:
    #     """
    #     Convert pose to relative representation.

    #     TODO: This is for UMI stuff. deprecate this if not needed.
    #     """
    #     pose_tf = Transform.from_rep(pose, from_rep=pose_rep)
    #     return pose_tf.to_relative(parent_pose).to_rep(pose_rep).astype(np.float32)

    # def _get_self_dataloader(
    #     self,
    #     batch_size: int = 64,
    #     shuffle: bool = False,
    #     num_workers: int = 8
    # ):

    def _prepare_dataset_stats(self):
        """
        Prepare stats for action.
        Action stats may be related to number of observation steps and action horizon if using relative action.

        Args:
            sample_fps: The sample fps of the dataset.
            action_horizon: The action horizon of the dataset.
            n_obs_steps: The number of observation steps of the dataset.
        """

        # Figure out if:
        # 1. Using relative action - need to compute the relative action stats.
        # 2. Dataset postprocessor includes processing of low-dim data - need to compute the processed data stats.
        
        from robot_common.data_transform.utils import keys_affected_after_transform
        use_relative_action = self.use_relative_action
        keys_to_update = keys_affected_after_transform(self.dataset_postprocess)
        # TODO: This poses a problem - if the target key in the data transform differs from the key in the dataset,
        # it cannot be properly excluded.
        keys_to_update = [
            key for key in keys_to_update if key not in self.ignore_feature_keys
        ]

        if self.use_relative_action or len(keys_to_update) > 0:
            log_on_main_process(
                colored(
                    "[LeRobotSingleDataset] Updating stats for:",
                    "green",
                    attrs=["bold"],
                )
            )
            if use_relative_action:
                log_on_main_process(
                    colored(
                        "Relative action.",
                        "green",
                        attrs=["bold"],
                    )
                )
            if len(keys_to_update) > 0:
                log_on_main_process(
                    colored(
                        f"Keys changed after dataset postprocessor: {keys_to_update}.",
                        "green",
                        attrs=["bold"],
                    )
                )
            updated_stats = self._compute_processed_data_stats(
                use_relative_action=self.use_relative_action,
                use_stepwise_action_stats=self.use_stepwise_action_stats,
                keys_to_update=keys_to_update,
            )
            for key in updated_stats:
                self.meta.stats[key] = updated_stats[key]
        else:
            log_on_main_process(
                colored(
                    "[LeRobotSingleDataset] Using absolute action.",
                    "green",
                    attrs=["bold"],
                )
            )

    @torch.no_grad()
    def _compute_processed_data_stats(
        self,
        use_relative_action: bool,
        use_stepwise_action_stats: bool,
        keys_to_update: List[str],
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare relative action stats, and substitute the existing stats if exists.
        """
        assert self.delta_timestamps is not None, (
            "Delta indices must be set to prepare relative action stats."
        )

        updated_stats = {}
        missing_action_stats_keys = []
        missing_extra_stats_keys = []

        if len(keys_to_update) > 0:
            from hashlib import sha256
            import draccus
            with draccus.config_type("json"):
                # print(draccus.dump(config.dataset_postprocessor))
                dataset_postprocess_hash = sha256(
                    draccus.dump(self.dataset_postprocess).encode()
                ).hexdigest()
                # logging.info(
                #     f"Looking for dataset postprocess hash: {dataset_postprocess_hash}"
                # )
            if self.meta.extra_stats is not None:
                # print(f"Looking for hash: {dataset_postprocess_hash}")
                # print(f"Extra stats keys: {list(self.meta.extra_stats.keys())}")

                if dataset_postprocess_hash in self.meta.extra_stats:
                    # Structure:
                    # {
                    #     hash: {
                    #         "n_obs_steps": int,
                    #         "action_horizon": int,
                    #         "sample_fps": int,
                    
                    #         stats: {...}
                    #     }
                    # }
                    this_extra_stats = self.meta.extra_stats[dataset_postprocess_hash]
                    for key in keys_to_update:
                        if key not in this_extra_stats:
                            # logging.warning(f"No extra stats found for key: {key}")
                            missing_extra_stats_keys.append(key)
                        else:
                            if key.startswith("action") and self.use_stepwise_action_stats:
                                updated_stats[key] = dict_apply(
                                    this_extra_stats[key]["stats_stepwise"], lambda x: torch.tensor(x)
                                )
                            else:
                                updated_stats[key] = dict_apply(
                                    this_extra_stats[key]["stats"], lambda x: torch.tensor(x)
                                )
                            # updated_stats[key] = dict_apply(
                            #     this_extra_stats[key],
                            #     lambda x: torch.tensor(x)
                            # )
                else:
                    # logging.warning(f"No extra stats found for dataset postprocess hash: {dataset_postprocess_hash}")
                    missing_extra_stats_keys.extend(keys_to_update)
            else:
                # logging.warning(f"No extra stats file found.")
                missing_extra_stats_keys.extend(keys_to_update)

        if use_relative_action:
            # Get the existing action stats from meta.
            for action_key, parent_pose_key in self.action_relative_to_pose.items():
                if (
                    self.meta.action_stats is not None
                    and action_key in self.meta.action_stats
                ):
                    # There is an cached action stat for this action key.
                    # Check if it is compatible with the current action stats.
                    # logging.info(f"Found action stat for action key: {action_key}, looking for compatible stats...")
                    action_rep = self.post_dataset_repr_mapping[action_key][0]
                    for action_stat_dict in self.meta.action_stats[action_key]:
                        if (
                            action_stat_dict["rep"] == action_rep
                            and action_stat_dict["relative_to"] == parent_pose_key
                            and action_stat_dict["sample_fps"] == self.sample_rate
                            and action_stat_dict["action_horizon"] == self.action_horizon
                            and action_stat_dict["n_obs_steps"] == self.n_obs_steps
                        ):
                            # logging.info(f"Found action stat dict for action key: {action_key}, looking for stats...")
                            if self.use_stepwise_action_stats:
                                if "stats_stepwise" in action_stat_dict:
                                    logging.info(f"Found stepwise action stat dict for action key: {action_key}")
                                    updated_stats[action_key] = dict_apply(
                                        action_stat_dict["stats_stepwise"], lambda x: torch.tensor(x)
                                    )
                                    break
                            else:
                                if "stats" in action_stat_dict:
                                    # logging.info(f"Found action stat dict for action key: {action_key}")
                                    updated_stats[action_key] = dict_apply(
                                        action_stat_dict["stats"], lambda x: torch.tensor(x)
                                    )
                                    break

            # Get the missing action stats keys.
            # TODO: This need to be change. Previously not compatible with action_head.
            # Maybe, we can only check the action keys that
            # appears in the action_relative_to_pose, not all the action keys.
            missing_action_stats_keys = [
                action_key
                for action_key in self.meta.action_keys
                if action_key not in updated_stats
                and action_key not in self.ignore_feature_keys
            ]

        # if use_relative_pose:
        #     # Get the existing pose stats from meta.
        #     # HACK: we store pose rel stats in action stats.
        #     for pose_key in self.meta.pose_keys:
        #         if (
        #             self.meta.action_stats is not None
        #             and pose_key in self.meta.action_stats
        #         ):
        #             pose_rep = self.post_dataset_repr_mapping[pose_key]
        #             for action_stat_dict in self.meta.action_stats[pose_key]:
        #                 if (
        #                     action_stat_dict["rep"] == pose_rep
        #                     and action_stat_dict["sample_fps"] == sample_fps
        #                     and action_stat_dict["n_obs_steps"] == n_obs_steps
        #                 ):
        #                     relative_stats[pose_key] = dict_apply(
        #                         action_stat_dict["stats"], lambda x: torch.tensor(x)
        #                     )
        #                     break
        #     missing_pose_stats_keys = [
        #         pose_key
        #         for pose_key in self.meta.pose_keys
        #         if pose_key not in relative_stats
        #     ]
        if len(missing_action_stats_keys) == 0 and len(missing_extra_stats_keys) == 0:
            return updated_stats

        log_on_main_process(
            colored(
                f"[LeRobotSingleDataset] Preparing rel stats @ {self.sample_rate=} {self.n_obs_steps=} {self.action_horizon=} "
                f"for action: {missing_action_stats_keys}; "
                f"and extra stats: {missing_extra_stats_keys} that are processed by the dataset postprocessor.",
                "yellow",
                attrs=["bold"],
            )
        )

        if torch.distributed.is_initialized():
            # In the distributed scenario, take advantage of the distributed samplers
            from torch.utils.data.distributed import DistributedSampler
            sampler = DistributedSampler(
                self,
                shuffle=False,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
            )
        else:
            sampler = None

        this_dataloader = torch.utils.data.DataLoader(
            self,
            batch_size=128,
            shuffle=False,
            num_workers=32,
            sampler=sampler,
            drop_last=False,
        )

        data_aggregared_dict = defaultdict(list)
        action_aggregared_dict = defaultdict(list)

        # Disable video frame loading.
        self.query_parquet_only = True
        original_task_skill_prompt_ratio = self.task_skill_prompt_ratio
        original_run_dataset_postprocess = self.run_dataset_postprocess
        self.run_dataset_postprocess = len(missing_extra_stats_keys) > 0
        self.task_skill_prompt_ratio = 0.0

        from tqdm import tqdm
        for batch in tqdm(
            this_dataloader,
            total=len(this_dataloader),
            desc="Computing data stats after dataset processing...",
        ):
            for key in missing_action_stats_keys:
                action_aggregared_dict[key].append(batch[key])  # (B, T, *feature_dims)
            for key in missing_extra_stats_keys:
                if not key.startswith("action"):
                    unbatched_data = batch[key].flatten(start_dim=0, end_dim=1) # (B*T, *feature_dims)
                    data_aggregared_dict[key].append(unbatched_data)  # (B*T, *feature_dims)
                else:
                    action_aggregared_dict[key].append(batch[key])  # (B, T, *feature_dims)

        self.query_parquet_only = False
        self.task_skill_prompt_ratio = original_task_skill_prompt_ratio
        self.run_dataset_postprocess = original_run_dataset_postprocess
        # logging.info(
        #     f"Restoring task skill prompt ratio to {original_task_skill_prompt_ratio}."
        # )
        
        # logging.warning(f"data_aggregared_dict_length: {len(next(iter(data_aggregared_dict.values())))}")
        def aggregate_objects(obj_dict: dict[str, list]) -> dict[str, list]:
            if torch.distributed.is_initialized():
                # Aggregate the data_aggregared_dict from all processes to every process.
                world_size = torch.distributed.get_world_size()
                gathered_dicts = [None for _ in range(world_size)]
                torch.distributed.all_gather_object(
                    gathered_dicts,
                    obj_dict
                )
                aggregated = defaultdict(list)
                for proc_dict in gathered_dicts:
                    # if proc_dict is None:
                    #     continue
                    for key, tensor_list in proc_dict.items():
                        aggregated[key].extend(tensor_list)
                return aggregated
            else:
                return obj_dict

        data_aggregared_dict = aggregate_objects(data_aggregared_dict)
        action_aggregared_dict = aggregate_objects(action_aggregared_dict)

        def _process_action_stats(actions):
            # (n_frame*T, action_dim) in relative frame.
            # logging.info(f"action_aggregared_dict[{key}]:")
            rel_batch_concat = torch.cat(actions, dim=0)  # (total_batches, T, action_dim)
            # logging.info(f"rel_batch_concat shape: {rel_batch_concat.shape}")
            # Generate stats.
            stats_stepwise = array_to_stats(rel_batch_concat)
            # logging.info(f"stats_stepwise shape: {next(iter(stats_stepwise.values())).shape}")
            rel_batch_step_concat = rel_batch_concat.flatten(start_dim=0, end_dim=1)  # (total_batches*T, action_dim)
            # logging.info(f"rel_batch_step_concat shape: {rel_batch_step_concat.shape}")
            stats = array_to_stats(rel_batch_step_concat)

            return stats, stats_stepwise

        for key in missing_action_stats_keys:
            
            stats, stats_stepwise = _process_action_stats(action_aggregared_dict[key])
            # logging.info(f"stats shape: {next(iter(stats.values())).shape}")
            if use_stepwise_action_stats:
                updated_stats[key] = stats_stepwise
            else:
                updated_stats[key] = stats

            this_repr = self.post_dataset_repr_mapping[key][0]
            this_stats_meta = {
                "rep": this_repr,
                "relative_to": self.action_relative_to_pose[key],
                "sample_fps": int(self.sample_rate),
                "action_horizon": int(self.action_horizon),
                "n_obs_steps": int(self.n_obs_steps),
                "stats": serialize_dict(stats),
                "stats_stepwise": serialize_dict(stats_stepwise),
            }

            if self.meta.action_stats is None:
                self.meta.action_stats = {}
            if key not in self.meta.action_stats:
                self.meta.action_stats[key] = []
            self.meta.action_stats[key].append(this_stats_meta)

        for key in missing_extra_stats_keys:
            if not key.startswith("action"):
                all_data_concat = torch.cat(data_aggregared_dict[key], dim=0)
                stats = array_to_stats(all_data_concat)
                stats_stepwise = None
                updated_stats[key] = stats
            else:
                stats, stats_stepwise = _process_action_stats(action_aggregared_dict[key])
                if use_stepwise_action_stats:
                    updated_stats[key] = stats_stepwise
                else:
                    updated_stats[key] = stats
            if self.meta.extra_stats is None:
                self.meta.extra_stats = {}
            if dataset_postprocess_hash not in self.meta.extra_stats:
                self.meta.extra_stats[dataset_postprocess_hash] = {}
            self.meta.extra_stats[dataset_postprocess_hash][key] = {}
            self.meta.extra_stats[dataset_postprocess_hash][key]["stats"] = serialize_dict(stats)
            if stats_stepwise is not None:
                self.meta.extra_stats[dataset_postprocess_hash][key]["stats_stepwise"] = serialize_dict(stats_stepwise)

        if (
            (torch.distributed.is_initialized() and torch.distributed.get_rank() == 0)
            or not torch.distributed.is_initialized()
        ):
            # Only update the stats file on the main process if in distributed scenario.
            if len(missing_action_stats_keys) > 0:
                write_json(self.meta.action_stats, self.root / ACTION_STATS_PATH)
                logging.info(f"Action stats updated and saved to {ACTION_STATS_PATH}.")
            if len(missing_extra_stats_keys) > 0:
                write_json(self.meta.extra_stats, self.root / EXTRA_STATS_PATH)
                logging.info(f"Extra stats updated and saved to {EXTRA_STATS_PATH}.")
        return updated_stats

    def __len__(self):
        # If quality sampling is enabled, return quality-based length
        # Otherwise return normal number of frames
        if self.quality_sample_prob is not None:
            return self.quality_based_length
        return self.num_frames

    def __repr__(self):
        feature_keys = list(self.features)
        return (
            f"{self.__class__.__name__}({{\n"
            f"    Repository ID: '{self.repo_id}',\n"
            f"    Number of selected episodes: '{self.num_episodes}',\n"
            f"    Number of selected samples: '{self.num_frames}',\n"
            f"    Features: '{feature_keys}',\n"
            "})',\n"
        )

    def _get_image_file_path(
        self, episode_index: int, image_key: str, frame_index: int
    ) -> Path:
        # FOR DATA COLLECTION.
        fpath = DEFAULT_IMAGE_PATH.format(
            image_key=image_key, episode_index=episode_index, frame_index=frame_index
        )
        return self.root / fpath

    def encode_videos(self) -> None:
        """
        Use ffmpeg to convert frames stored as png into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """
        for ep_idx in range(self.meta.total_episodes):
            self.encode_episode_videos(ep_idx)

    def encode_episode_videos(self, episode_index: int) -> Dict:
        """
        Use ffmpeg to convert frames stored as png into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """
        video_paths = {}
        for key in self.meta.video_keys:
            video_path = self.root / self.meta.get_video_file_path(episode_index, key)
            video_paths[key] = str(video_path)
            if video_path.is_file():
                # Skip if video is already encoded. Could be the case when resuming data recording.
                continue
            img_dir = self._get_image_file_path(
                episode_index=episode_index, image_key=key, frame_index=0
            ).parent
            encode_video_frames_cv2(img_dir, video_path, self.fps, overwrite=True)
        return video_paths

    def consolidate(
        self, run_compute_stats: bool = True, keep_image_files: bool = False
    ) -> None:
        """
        Consolidate the dataset by loading the hf_dataset, checking the timestamps,
        encoding videos, and removing image files if requested.
        """
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(
            self.meta.episodes, self.episodes
        )
        # check_timestamps_sync(
        #     self.hf_dataset, self.episode_data_index, self.fps, tolerance_s=1e-4
        # )

        if len(self.meta.video_keys) > 0:
            self.encode_videos()
            self.meta.write_video_info()

            if not keep_image_files:
                # This is moved here as video must be used and
                # exist before removing the image files.
                img_dir = self.root / "images"
                if img_dir.is_dir():
                    shutil.rmtree(self.root / "images")

        video_files = list((self.root / "videos").rglob("*.mp4"))
        assert len(video_files) >= self.meta.total_episodes * len(
            self.meta.video_keys
        ), (
            f"Expected {self.meta.total_episodes * len(self.meta.video_keys)} video files, but got {len(video_files)}"
        )

        parquet_files = list((self.root / "data").rglob("*.parquet"))
        assert len(parquet_files) >= self.meta.total_episodes, (
            f"Expected {self.meta.total_episodes} parquet files, but got {len(parquet_files)}"
        )

        if run_compute_stats:
            self._compute_stats(parquet_files)
            self.consolidated = True
        else:
            logging.warning(
                "Skipping computation of the dataset statistics, dataset is not fully consolidated."
            )

    def _compute_stats(self, parquet_files: List[Path] | None = None):
        if parquet_files is None:
            parquet_files = list(self.root.rglob("*.parquet"))
        self.meta.stats = calculate_dataset_statistics(
            parquet_files, self.meta.video_keys
        )
        serialized_stats = serialize_dict(self.meta.stats)
        write_json(serialized_stats, self.root / STATS_PATH)


class LeRobotMultiDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        datasets: List[LeRobotSingleDataset],
        load_padding_mask: bool | None = None,
        select_stats_from_datasets: List[int] | None = None,
        uncommon_feature_handling: Literal["fill", "discard", "disable"] = "fill",
        percentile_mixing_method: Literal["min_max", "weighted_average"] = "min_max",
        dataset_sampling_weights: List[float] | None = None,
        balance_dataset_weights: bool = False,
        ignore_feature_keys: List[str] | None = None,
        seed: int = 42,
    ):
        """
        Multi-dataset class for training.
        NOTE: Use config.build to create the dataset instance.

        Args:
            datasets: List of LeRobotSingleDataset instances.
            load_padding_mask: Override the default behavior of automatically determining if to load padding mask.
            select_stats_from_datasets: Which datasets contribute to stats.
            uncommon_feature_handling: How to handle the uncommon features.
            percentile_mixing_method: How to mix the stats of the datasets.
            dataset_sampling_weights: Sampling weights for the datasets.
                The length should match the number of datasets. There must be at least one dataset with weight 1.0.
                If None, all datasets will be sampled with equal weights.
            balance_dataset_weights: Whether to balance the dataset weights.
            ignore_feature_keys: List of feature keys to ignore.
            seed: Random seed for the dataset when weights are used.
        """
        super().__init__()
        assert uncommon_feature_handling in [
            "fill",
            "discard",
            "disable",
        ], f"Invalid uncommon feature handling method: {uncommon_feature_handling}."
        self.uncommon_feature_handling = uncommon_feature_handling
        self.select_stats_from_datasets = select_stats_from_datasets
        # Make the datasets.

        self.seed = seed
        self._stats: Dict[str, Dict[str, torch.Tensor]] = {}  # Store merged stats.
        self.ignore_feature_keys = (
            set(ignore_feature_keys) if ignore_feature_keys is not None else set()
        )

        self.datasets = datasets
        for dataset in self.datasets:
            # We run the postprocessing in the __getitem__ method of the multi-dataset.
            dataset.set_run_dataset_postprocess(False)

        self._check_dataset_feature_alignment()

        # Sample a certain percentage of the each of the datasets during training.
        self.dataset_lengths = np.array([len(dataset) for dataset in self.datasets])
        self.dataset_lengths_accumulated = np.cumsum(self.dataset_lengths)

        self.balance_dataset_weights = balance_dataset_weights

        if dataset_sampling_weights is not None:
            dataset_sampling_weights = np.array(dataset_sampling_weights)
            self.primary_dataset_indices = dataset_sampling_weights == 1.0
            if not any(self.primary_dataset_indices):
                raise ValueError(
                    "[LerobotMultiDataset] No primary dataset found. "
                    "Please set the dataset sampling weights to 1.0 for at least one dataset."
                )
            if self.balance_dataset_weights:
                dataset_sampling_weights *= self.dataset_lengths
            self.dataset_sampling_prob = (
                dataset_sampling_weights / dataset_sampling_weights.sum()
            )  # Normalized weights.
            log_on_main_process(
                f"[LerobotMultiDataset] Primary dataset indices: {self.primary_dataset_indices}"
            )
            log_on_main_process(
                f"[LerobotMultiDataset] Dataset sampling weights: {self.dataset_sampling_prob}"
            )
        else:
            self.primary_dataset_indices = None
            self.dataset_sampling_prob = None

        # Prepare the preset padding dict.
        # Determine if to load padding mask.
        if load_padding_mask is None:
            # If we will pad the missing features, we need to load the padding mask.
            uncommon_features_to_load = (
                self.uncommon_features - self.ignore_feature_keys
            )
            self.load_padding_mask = (
                self.uncommon_feature_handling == "fill"
                and len(uncommon_features_to_load) > 0
            )
            logging.info(
                f"[LerobotMultiDataset] Loading padding mask set to: {self.load_padding_mask}."
            )
        else:
            # Override the default behavior.
            self.load_padding_mask = load_padding_mask

        if self.load_padding_mask:
            if self.uncommon_feature_handling == "fill":
                features_to_load = self.all_features - self.ignore_feature_keys
            elif self.uncommon_feature_handling == "discard":
                features_to_load = (
                    self.all_features
                    - self.uncommon_features
                    - self.ignore_feature_keys
                )
            else:
                raise ValueError(
                    f"Invalid uncommon feature handling method: {self.uncommon_feature_handling}."
                )
            # TODO: Currently we only take image features into account, we should also take the other features into account.
            # Need to note that the padding mask is not the same as the is_pad.
            # is_pad consists of higher level indicator for `observation` and `action` as a whole, if they are padded in the step dim.
            # The padding mask is used to mask out the padded missing keys. If the key is padded, the padding mask will be True.
            self.preset_padding_dict = {
                f"{PAD_MASK_PREFIX}_{key}": torch.zeros(
                    dataset.n_obs_steps, dtype=torch.bool
                )
                for key in features_to_load
                if key.startswith(
                    OBS_IMAGE_PREFIX
                )  # TODO: Currently we only take image features into account
            }
            # log_on_main_process(f"[LerobotMultiDataset] Features to load: {features_to_load}")
            # log_on_main_process(
            #     f"[LerobotMultiDataset] Preset padding dict: {self.preset_padding_dict}"
            # )

        # update the the dataset metadata, including:
        # - Merge dataset stats.
        # - TODO: How to handle the action stats? We may use per dataset action stats
        #    (actually if its relative action there will be no need for per dataset action stats.)
        # -
        self._merge_metadata(percentile_mixing_method=percentile_mixing_method)
        self.set_epoch(0)

    @property
    def stats(self) -> Dict[str, Dict[str, torch.Tensor]]:
        return self._stats

    def _check_dataset_feature_alignment(self):
        """
        Check the feature alignment of the datasets.

        We assert that the shapes should must be the same for all the datasets that share the same feature.
        We also check for missing keys.
        """

        self.all_features: Set[str] = set()
        for dataset in self.datasets:
            # Aggregate all the feature keys to determine the missing keys.
            self.all_features.update(dataset.features.keys())

        # Collect shapes and dtypes
        feature_shapes = defaultdict(dict)
        feature_dtypes = defaultdict(dict)
        for dataset_index, dataset in enumerate(self.datasets):
            for feat, meta in dataset.features.items():
                feature_shapes[feat][dataset_index] = meta.get("shape")
                feature_dtypes[feat][dataset_index] = meta.get("dtype")

        # Check for shape mismatches
        shape_mismatches = {}
        for feat, dataset_shapes in feature_shapes.items():
            shapes = set(dataset_shapes.values())
            if len(shapes) > 1:
                shape_mismatches[feat] = dataset_shapes

        # TODO: In the future, do some shape filling.
        assert len(shape_mismatches) == 0, (
            f"Shape mismatch found in datasets: {shape_mismatches}."
        )

        # Missing key report with shape and dtypes.
        self.dataset_missing_features: Dict[int, Dict[str, Dict[str, Any]]] = {}

        self.uncommon_features: Set[str] = set()
        for dataset_index, dataset in enumerate(self.datasets):
            # TODO: This implementation is assuming that the action features are the same across datasets.
            # TODO: In the future there should be some action remapping shape remapping.
            present_keys = set(dataset.features.keys())
            missing = self.all_features - present_keys
            missing_info = {}

            for key in missing:
                ref_shape = next(iter(feature_shapes[key].values()))
                ref_dtype = next(iter(feature_dtypes[key].values()))
                # convert to filling shape and dtype.
                # 1. obs_steps
                # Get the first dataset's obs_steps. All datasets should have the same obs_steps.
                fill_dtype = (
                    DATASET_TORCH_DTYPE_MAPPING[ref_dtype]
                    if isinstance(ref_dtype, str)
                    else ref_dtype
                )

                # TODO: Hardcoded for images now.
                if len(ref_shape) == 3 and ref_shape[-1] == 3:
                    # convert to channel first.
                    ref_shape = (ref_shape[2], ref_shape[0], ref_shape[1])
                    fill_dtype = (
                        torch.float32
                    )  # We just fill the image with float32 - expected postprocessing.

                n_obs_steps = self.datasets[dataset_index].n_obs_steps
                ref_shape = (n_obs_steps, *ref_shape)

                missing_info[key] = {
                    "shape": ref_shape,
                    "dtype": fill_dtype,
                }
            if len(missing_info) > 0:
                self.dataset_missing_features[dataset_index] = missing_info
                self.uncommon_features.update(missing_info.keys())

        if len(self.dataset_missing_features) > 0:
            logging.warning(
                colored(
                    f"[LerobotMultiDataset] Missing keys found in datasets: {self.dataset_missing_features}.",
                    "red",
                    attrs=["bold"],
                )
            )
            if self.uncommon_feature_handling == "fill":
                log_on_main_process(
                    colored(
                        "[LerobotMultiDataset] Will fill null values for the missing keys.",
                        "green",
                        attrs=["bold"],
                    )
                )
            elif self.uncommon_feature_handling == "discard":
                log_on_main_process(
                    colored(
                        "[LerobotMultiDataset] Will discard keys that are not shared across datasets.",
                        "green",
                        attrs=["bold"],
                    )
                )
            else:
                # TODO: Action feature is very likely to be unshared.
                logging.warning(
                    colored(
                        "[LerobotMultiDataset] No handling of uncommon features - may cause issues.",
                        "red",
                        attrs=["bold"],
                    )
                )

    def _merge_metadata(self, percentile_mixing_method: str = "min_max"):
        # Stage 1: Merge the stats:
        # - Create a aggregated state dicts:
        stats_aggregated = defaultdict(list)

        for dataset_index, dataset in enumerate(self.datasets):
            for key, value in dataset.stats.items():
                if (
                    self.uncommon_feature_handling == "discard"
                    and key in self.uncommon_features
                ):
                    # If we ignore the uncommon features, we will not aggregate them.
                    # logging.debug(f"[LerobotMultiDataset] Discarding uncommon feature: {key} when computing stats.")
                    continue
                if key in self.ignore_feature_keys:
                    # Not aggregating keys declared in the ignore_feature_keys.
                    continue
                stats_aggregated[key].append(value)
            # Handle missing features for this dataset if we are filling them.
            if (
                self.uncommon_feature_handling == "fill"
                and dataset_index in self.dataset_missing_features
            ):
                # logging.debug(
                #     f"[LerobotMultiDataset] Filling {self.dataset_missing_features[dataset_index]} for dataset {dataset_index} when computing stats."
                # )
                for key in self.dataset_missing_features[dataset_index].keys():
                    if key in self.ignore_feature_keys:
                        # Not aggregating keys declared in the ignore_feature_keys.
                        continue
                    stats_aggregated[key].append(None)
        # log_on_main_process(f"[LerobotMultiDataset] Stats aggregated: {stats_aggregated}")
        for key, values in stats_aggregated.items():
            # log_on_main_process(f"[LerobotMultiDataset] Aggregating stats for key: {key}, values: {values}")
            assert len(values) == len(self.datasets), (
                f"Number of datasets ({len(self.datasets)}) does not match the number of values ({len(values)}) for key: {key}."
            )
            self._stats[key] = self._aggregate_single_feature_stats(
                values,
                self.dataset_sampling_prob,
                percentile_mixing_method=percentile_mixing_method,
                select_stats_from_datasets=self.select_stats_from_datasets,
            )
        # log_on_main_process(f"[LerobotMultiDataset] Merged stats: {self._stats}")
        return

    def cache_video(self):
        """
        Maybe caching the video frames to speed up sampling if cache_video_frames is True.
        """
        for dataset in self.datasets:
            dataset.cache_video()

    def __len__(self):
        if self.dataset_sampling_prob is not None:
            # Sample a dataset index based on the sampling weights.
            return int(
                (self.dataset_lengths / self.dataset_sampling_prob)[
                    self.primary_dataset_indices
                ].max()
            )
        else:
            return self.num_frames

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    @property
    def num_datasets(self) -> int:
        return len(self.datasets)

    @cached_property
    def num_frames(self) -> int:
        return sum(d.num_frames for d in self.datasets)

    @cached_property
    def num_episodes(self) -> int:
        return sum(d.num_episodes for d in self.datasets)

    # @cached_property
    # def image_features(self) -> List[str]:
    #     return [key for key in self.all_features if key.startswith("observation_images")]

    def sample_step(
        self,
        index: int,
    ) -> Tuple[int, int]:
        """
        If the sampling weights are provided, we will:
        - Sample dataset based on the sampling weights.
        - Sample a step from the dataset.
        """
        seed = safe_hash((self.epoch, index, self.seed))  # During training.
        rng = np.random.default_rng(seed)

        # Sample dataset
        dataset_index = rng.choice(len(self.datasets), p=self.dataset_sampling_prob)

        # Sample trajectory
        step_index = rng.choice(self.dataset_lengths[dataset_index])
        return dataset_index, step_index

    def _feature_conflict_handling(
        self, item: Dict[str, Any], metadata: Dict[str, Any], dataset_idx: int
    ) -> Dict[str, Any]:
        """
        TODO: Currently this method is only handling key level conflict, not shape conflict.
        """
        if self.uncommon_feature_handling is None:
            return item

        match self.uncommon_feature_handling:
            case "fill":
                if dataset_idx in self.dataset_missing_features:
                    for key, value in self.dataset_missing_features[
                        dataset_idx
                    ].items():
                        if key in self.ignore_feature_keys:
                            # Not filling keys declared in the ignore_feature_keys.
                            continue
                        item[key] = torch.zeros(value["shape"], dtype=value["dtype"])
                        if self.load_padding_mask:
                            # Indicates that this key is padded with invalid values.
                            metadata[f"{PAD_MASK_PREFIX}_{key}"] = torch.ones(
                                value["shape"][0], dtype=torch.bool
                            )  # (n_obs_steps, )
            case "discard":
                for key in self.uncommon_features:
                    if key in item:
                        del item[key]
                        # log_on_main_process(f"[LerobotMultiDataset] Discarded uncommon feature: {key}.")
            case _:
                raise ValueError(
                    f"Invalid uncommon feature handling method: {self.uncommon_feature_handling}."
                )
        return item, metadata

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.dataset_sampling_prob is None:
            # Sample a dataset index based on the sampling weights.
            # Search the accumulated dataset lengths to find the dataset index.
            dataset_idx = np.searchsorted(self.dataset_lengths_accumulated, idx + 1)
            index_offset = (
                0
                if dataset_idx == 0
                else self.dataset_lengths_accumulated[dataset_idx - 1]
            )
            step_idx = idx - index_offset
        else:
            dataset_idx, step_idx = self.sample_step(idx)

        metadata = {}
        item, dataset_metadata = self.datasets[int(dataset_idx)][int(step_idx)]
        if dataset_metadata is not None:
            metadata = {
                **metadata,
                **dataset_metadata,
            }
        if self.load_padding_mask:
            # item = {
            #     **item,
            #     **self.preset_padding_dict,
            # }
            metadata = {
                **metadata,
                **self.preset_padding_dict,
            }
        item, metadata = self._feature_conflict_handling(item, metadata, dataset_idx)

        # As the filled missing features are not post-processed, we need to do it here.
        this_dataset_postprocess = self.datasets[dataset_idx].dataset_postprocess
        if this_dataset_postprocess is not None:
            item = this_dataset_postprocess(item)
        # if self.ignore_feature_keys:
        #     for key in self.ignore_feature_keys:
        #         if key in item:
        #             del item[key]
        #             logging.debug(f"[LerobotMultiDataset] Ignored feature: {key}.")
        return item, None if len(metadata) == 0 else metadata

    def __repr__(self):
        return f"""{self.__class__.__name__}(
            datasets={self.datasets},
            num_datasets={self.num_datasets},
            num_frames={self.num_frames},
            num_episodes={self.num_episodes},
        )"""

    @staticmethod
    def _aggregate_single_feature_stats(
        feature_stats_per_dataset: List[Dict[str, torch.Tensor]],
        dataset_sampling_weights: List[float] | None = None,
        percentile_mixing_method: str = "min_max",
        select_stats_from_datasets: List[int] | None = None,
    ) -> Dict[str, torch.Tensor]:
        # Number of dimensions (assuming consistent across tasks)
        # print(feature_stats_per_dataset)
        for i in range(len(feature_stats_per_dataset)):
            if feature_stats_per_dataset[i] is not None:
                # This is the first non-None feature stats.
                feature_shape = feature_stats_per_dataset[i]["mean"].shape
                break

        # Initialize accumulators for means and variances
        weighted_means = torch.zeros(feature_shape)
        weighted_squares = torch.zeros(feature_shape)

        # Collect min, max, q01, q99 from all tasks
        min_list = []
        max_list = []
        q01_list = []
        q99_list = []

        # fill none with 0
        dataset_sampling_weights = (
            dataset_sampling_weights
            if dataset_sampling_weights is not None
            else torch.ones(len(feature_stats_per_dataset))
        )

        # Rule out the datasets that contributes nothing to this features.
        if select_stats_from_datasets is not None:
            this_feature_dataset_weights = torch.tensor(
                [
                    (
                        dataset_sampling_weights[dataset_index]
                        if stat is not None
                        and dataset_index in select_stats_from_datasets
                        else 0
                    )
                    for dataset_index, stat in enumerate(feature_stats_per_dataset)
                ]
            )
        else:
            this_feature_dataset_weights = torch.tensor(
                [
                    dataset_sampling_weights[dataset_index] if stat is not None else 0
                    for dataset_index, stat in enumerate(feature_stats_per_dataset)
                ]
            )
        # Rule out the datasets that contributes nothing to this features.
        # Renormalize the weights to sum to 1.
        this_feature_dataset_weights /= this_feature_dataset_weights.sum()

        for dataset_index, stats in enumerate(feature_stats_per_dataset):
            # logging.debug(
            #     f"[LerobotMultiDataset] Aggregating stats from dataset {dataset_index} "
            #     f"with weight {this_feature_dataset_weights[dataset_index]}."
            # )
            w_i = this_feature_dataset_weights[dataset_index]
            if w_i == 0:
                # stats is none.
                continue

            means = stats["mean"]
            stds = stats["std"]

            # Update weighted sums for mean and variance
            weighted_means += w_i * means
            weighted_squares += w_i * (stds**2 + means**2)

            # Collect min, max, q01, q99
            min_list.append(stats["min"])
            max_list.append(stats["max"])
            q01_list.append(stats["q01"])
            q99_list.append(stats["q99"])

        # Compute overall mean
        overall_mean = weighted_means

        # Compute overall variance and std deviation
        overall_variance = weighted_squares - weighted_means**2
        overall_std = torch.sqrt(overall_variance)

        # Compute overall min and max per dimension
        overall_min = torch.min(torch.stack(min_list), dim=0).values
        overall_max = torch.max(torch.stack(max_list), dim=0).values

        # Compute overall q01 and q99 per dimension
        # Use weighted average of per-task quantiles
        q01_array = torch.stack(q01_list)
        q99_array = torch.stack(q99_list)
        if percentile_mixing_method == "weighted_average":
            weighted_q01 = this_feature_dataset_weights @ q01_array
            weighted_q99 = this_feature_dataset_weights @ q99_array
        elif percentile_mixing_method == "min_max":
            weighted_q01 = torch.min(q01_array, dim=0).values
            weighted_q99 = torch.max(q99_array, dim=0).values
        else:
            raise ValueError(
                f"Invalid percentile mixing method: {percentile_mixing_method}"
            )

        # Store the overall statistics for the modality
        return {
            "min": overall_min,
            "max": overall_max,
            "mean": overall_mean,
            "std": overall_std,
            "q01": weighted_q01,
            "q99": weighted_q99,
        }


if __name__ == "__main__":
    #  Test aggregating statistics.
    stats = [
        {
            "mean": [1, 2, 3],
            "std": [1, 2, 3],
            "min": [1, 2, 3],
            "max": [1, 2, 3],
            "q01": [1, 2, 3],
            "q99": [1, 2, 3],
        },
        # {"mean": [4, 5, 6], "std": [4, 5, 6], "min": [4, 5, 6], "max": [4, 5, 6], "q01": [4, 5, 6], "q99": [4, 5, 6]},
    ]
    stats = LeRobotMultiDataset._aggregate_single_feature_stats(stats)
    print(stats)

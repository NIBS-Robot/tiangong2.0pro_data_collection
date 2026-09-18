"""
Author: Si-Yuan Huang
Date: 2025-03-31 09:39:29
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2026-01-15 05:23:14
FilePath: /policy_learning/external/robot_common/dataset/dataset_configs.py
Description:
- Trian dataset config.
- Record dataset config for data collection - TODO.
"""

import abc
import draccus
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any
from robot_common.data_types import ImageStatsPreset
from robot_common.robot_setups import RobotSetupConfig
from policy_learning.training.torchvision_util import ImageAugmentationMixtureConfig
# from policy_learning.policy.common.pretrained_policy import PreTrainedConfig
# from fsspec.spec import AbstractFileSystem


@dataclass
class BaseDatasetConfig(draccus.ChoiceRegistry, abc.ABC):
    """
    Base class for dataset configs.
    """

    @abc.abstractmethod
    def build(self, **kwargs):
        pass


# @dataclass
# class RecordLeRobotDatasetConfig:
#     repo_id: str = "base_dataset"
#     root: Optional[str] = None
#     episodes: list[int] | None = None
#     fps: int = 30
#     use_videos: bool = True
#     local_files_only: bool = True
#     use_imagenet_stats: bool = False
#     tolerance_s: float = 1e-3
#     video_backend: str = "pyav"
#     debug_sampling: bool = True
#     # As per lerobot's suggestion to use 4 threads per camera.
#     image_writer_threads_per_camera: int = 4


@BaseDatasetConfig.register_subclass("lerobot")
@dataclass
class TrainLeRobotDatasetConfig(BaseDatasetConfig):
    repo_id: str = "lerobot_dataset"
    root: Optional[str] = None
    episodes: Optional[List[int] | str] = None
    quality_filter: List[str] = field(
        default_factory=lambda: ["smooth", "corrected"],
    )
    quality_sample_ratio: Optional[List[float]] = None
    skill_id_filter: List[str] | None = None
    # Image augmentation config.
    image_transforms: ImageAugmentationMixtureConfig = field(
        default_factory=ImageAugmentationMixtureConfig
    )
    # === Caching video frames to speed up sampling. ===
    video_backend: str = "decord"  # [decord, cache_all, cache_zarr]
    cache_frame_size: Optional[Tuple[int, int]] = None  # TODO: Make it a ratio.
    cache_video_workers: int = 16
    normalize_images: bool = True
    # === Loading behavior. ===
    load_additional_info: bool = False
    load_prompt: bool = False
    load_task_status: bool = False
    use_prompt_augmentation: bool | None = None
    use_stepwise_action_stats: bool = False

    task_skill_prompt_ratio: float | None = None
    feature_key_remapping: Dict[str, str] | None = None
    image_stats_preset: ImageStatsPreset | None = None
    # === Do not change. ===
    local_files_only: bool = True
    download_videos: bool = False
    use_imagenet_stats: bool = False  # TODO(Deprecated): Remove this.

    def build(
        self,
        # dataset_postprocess: Callable | None = None,
        robot_setup_config: RobotSetupConfig,
        policy_config,
        long_horizon_training: bool = False,
        # ignore_feature_keys: List[str] | None = None,
        meta_dict: Dict[str, Any] | None = None,
        episodes: List[int] | None = None,
    ):
        from policy_learning.dataset.lerobot_dataset_training import (
            LeRobotSingleDataset,
        )
        from policy_learning.training.torchvision_util import ImageTransforms

        image_augmentation = ImageTransforms(self.image_transforms)
        # TODO: Use one config to build the dataset.
        return LeRobotSingleDataset(
            repo_id=self.repo_id,
            root=self.root,
            robot_setup_config=robot_setup_config,
            policy_config=policy_config,
            episodes=self.episodes if self.episodes is not None else episodes,
            image_augmentation=image_augmentation,
            load_additional_info=self.load_additional_info,
            load_prompt=self.load_prompt,
            load_task_status=self.load_task_status,
            use_prompt_augmentation=self.use_prompt_augmentation,
            task_skill_prompt_ratio=self.task_skill_prompt_ratio,
            use_stepwise_action_stats=self.use_stepwise_action_stats,
            video_backend=self.video_backend,
            cache_frame_size=self.cache_frame_size,
            cache_video_workers=self.cache_video_workers,
            quality_filter=self.quality_filter,
            quality_sample_ratio=self.quality_sample_ratio,
            skill_id_filter=self.skill_id_filter,
            normalize_images=self.normalize_images,
            long_horizon_training=long_horizon_training,
            feature_key_remapping=self.feature_key_remapping,
            meta_dict=meta_dict,
            image_stats_preset=self.image_stats_preset,
        )


@BaseDatasetConfig.register_subclass("lerobot_multi")
@dataclass
class TrainLeRobotMultiDatasetConfig(BaseDatasetConfig):
    datasets: List[TrainLeRobotDatasetConfig]

    # Single dataset settings that will be shared across all datasets.
    load_additional_info: bool = False
    """Load metadata from the dataset. Override the single dataset setting."""
    load_prompt: bool | None = None
    """Load prompt from the dataset. Override the single dataset setting."""
    load_task_status: bool = False
    """Load task status from the dataset."""

    use_prompt_augmentation: bool = False
    """Use prompt augmentation."""

    task_skill_prompt_ratio: float | None = None
    """
    The ratio of using task description over skill description.
    Override the single dataset setting if unset in single dataset config.
    """

    use_stepwise_action_stats: bool = False
    """Use stepwise action stats."""

    image_transforms: ImageAugmentationMixtureConfig = field(
        default_factory=ImageAugmentationMixtureConfig
    )
    video_backend: str | None = "decord"
    cache_frame_size: tuple[int, int] | None = None
    cache_video_workers: int | None = None
    normalize_images: bool = True  # Whether to normalize the images from 0-255 to 0-1.

    # Multi-dataset settings.
    load_padding_mask: bool | None = (
        None  # If set to None, will be determined by the dataset.
    )
    select_stats_from_datasets: List[int] | None = None
    uncommon_feature_handling: str = "fill"
    percentile_mixing_method: str = "min_max"
    dataset_sampling_weights: List[float] | None = None
    balance_dataset_weights: bool = False
    image_stats_preset: ImageStatsPreset | None = None
    seed: int = 42

    # TODO(deprecated): Left here for backward compatibility.
    quality_filter: List[str] = field(default_factory=lambda: ["smooth", "corrected"])
    skill_id_filter: List[str] | None = None

    def __post_init__(self):
        # Override the configs.
        assert len(self.datasets) > 0, "At least one dataset is required."
        if self.dataset_sampling_weights is not None:
            assert len(self.datasets) == len(self.dataset_sampling_weights), (
                "The number of datasets and sampling weights must match."
            )
        for dataset_config in self.datasets:
            # Override the configs, so that we don't need to pass them to each dataset instance.
            dataset_config.load_additional_info = self.load_additional_info
            dataset_config.load_prompt = self.load_prompt
            dataset_config.load_task_status = self.load_task_status
            dataset_config.image_transforms = self.image_transforms
            dataset_config.video_backend = self.video_backend
            dataset_config.cache_frame_size = self.cache_frame_size
            dataset_config.cache_video_workers = self.cache_video_workers
            # dataset_config.quality_filter = self.quality_filter
            # dataset_config.skill_id_filter = self.skill_id_filter
            dataset_config.normalize_images = self.normalize_images
            dataset_config.image_stats_preset = self.image_stats_preset
            # Override the task_skill_prompt_ratio if dataset does not have it.
            dataset_config.task_skill_prompt_ratio = (
                self.task_skill_prompt_ratio
                if dataset_config.task_skill_prompt_ratio is None
                else dataset_config.task_skill_prompt_ratio
            )
            dataset_config.use_prompt_augmentation = (
                self.use_prompt_augmentation
                if dataset_config.use_prompt_augmentation is None
                else dataset_config.use_prompt_augmentation
            )
            dataset_config.use_stepwise_action_stats = self.use_stepwise_action_stats

    def build(
        self,
        robot_setup_config: RobotSetupConfig,
        policy_config,
        long_horizon_training: bool = False,
        **kwargs,
    ):
        from policy_learning.dataset.lerobot_dataset_training import LeRobotMultiDataset

        # TODO: We have a strong assumption here that the dataset postprocess is the same for all datasets,
        # The postprocessing is applied in the LeRobotMultiDataset class, after doing the potential remapping and feature filling / discarding.
        # TODO: We should support different postprocess for different datasets.
        datasets_instances = []
        for dataset_config in self.datasets:
            # log_on_main_process(
            #     colored(f"Building dataset: {dataset_config.root}", "blue", attrs=["bold"])
            # )
            dataset_instance = dataset_config.build(
                robot_setup_config=robot_setup_config,
                policy_config=policy_config,
                long_horizon_training=long_horizon_training,
            )
            datasets_instances.append(dataset_instance)
        return LeRobotMultiDataset(
            datasets=datasets_instances,
            load_padding_mask=self.load_padding_mask,
            select_stats_from_datasets=self.select_stats_from_datasets,
            uncommon_feature_handling=self.uncommon_feature_handling,
            percentile_mixing_method=self.percentile_mixing_method,
            dataset_sampling_weights=self.dataset_sampling_weights,
            balance_dataset_weights=self.balance_dataset_weights,
            ignore_feature_keys=robot_setup_config.ignore_feature_keys,
            seed=self.seed,
        )


# @BaseDatasetConfig.register_subclass("train_mimic")
# @dataclass(frozen=True)
# class TrainMimicDatasetConfig(BaseDatasetConfig):
#     """
#     Configuration for RoboMimic/MimicGen datasets.
#     """

# # Dataset paths and splits
# data_path: str = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
# video_path: str = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
# splits: Dict[str, str] = field(default_factory=lambda: {"train": "0:10"})

# # Video configuration
# fps: int = 20
# video_backend: str = "decord"
# cache_frame_size: Optional[tuple[int, int]] = None
# cache_video_workers: int = 4

# # Image augmentation
# image_transforms: ImageAugmentationMixtureConfig = field(
#     default_factory=ImageAugmentationMixtureConfig
# )

# # Feature configuration
# features: Dict[str, Dict] = field(default_factory=dict)

# def build(
#     self,
#     dataset_postprocess: Callable | None = None,
#     n_obs_steps: int | None = None,
#     action_horizon: int | None = None,
#     sample_fps: float | None = None,
#     use_relative_action: bool | None = None,
#     pi0: bool = False,
#     action_relative_to_pose: Dict[str, str] | None = None,
# ):
#     from robot_learning.dataset.mimic_dataset import MimicDataset
#     from policy_learning.training.torchvision_util import ImageTransforms

#     image_augmentation = ImageTransforms(self.image_transforms)

#     return MimicDataset(
#         repo_id=self.repo_id,
#         root=self.root,
#         data_path=self.data_path,
#         video_path=self.video_path,
#         splits=self.splits,
#         fps=self.fps,
#         image_augmentation=image_augmentation,
#         dataset_postprocess=dataset_postprocess,
#         n_obs_steps=n_obs_steps,
#         action_horizon=action_horizon,
#         sample_fps=sample_fps,
#         use_relative_action=use_relative_action,
#         pi0=pi0,
#         action_relative_to_pose=action_relative_to_pose,
#         video_backend=self.video_backend,
#         cache_frame_size=self.cache_frame_size,
#         cache_video_workers=self.cache_video_workers,
#         features=self.features
#     )

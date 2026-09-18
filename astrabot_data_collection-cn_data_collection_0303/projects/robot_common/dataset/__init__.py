"""Robot dataset utilities and schemas."""

from robot_common.dataset.lerobot_dataset_meta import (
    LeRobotDatasetMetadata,
    CODEBASE_VERSION,
)

# Import schemas for easy access
from robot_common.dataset.dataset_schemas import (
    # Main schemas
    DatasetInfo,
    EpisodeMetadata,
    TaskMetadata,
    FeatureInfo,
    SkillMetadata,
    EnvironmentMetadata,
    # Component schemas
    FrameLabels,
    SkillFrameLabels,
    StartEndRange,
    FeatureStats,
    # Container schemas
    DatasetMetadataFiles,
    DatasetStats,
    ActionStats,
    PromptAugmentations,
    # Validation utilities
    validate_dataset_metadata,
    load_and_validate_info,
    load_and_validate_episodes,
    load_and_validate_tasks,
    load_and_validate_skill,
)

__all__ = [
    # Dataset metadata
    "LeRobotDatasetMetadata",
    "CODEBASE_VERSION",
    # Pydantic schemas
    "DatasetInfo",
    "EpisodeMetadata",
    "TaskMetadata",
    "FeatureInfo",
    "SkillMetadata",
    "EnvironmentMetadata",
    "FrameLabels",
    "SkillFrameLabels",
    "StartEndRange",
    "FeatureStats",
    "DatasetMetadataFiles",
    "DatasetStats",
    "ActionStats",
    "PromptAugmentations",
    # Validation utilities
    "validate_dataset_metadata",
    "load_and_validate_info",
    "load_and_validate_episodes",
    "load_and_validate_tasks",
    "load_and_validate_skill",
]

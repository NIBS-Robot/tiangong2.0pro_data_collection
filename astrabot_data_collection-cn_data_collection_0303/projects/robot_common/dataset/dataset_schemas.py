"""
Pydantic schemas for LeRobot dataset metadata files.

This module defines the data models for all JSON/JSONL files in the dataset:
- meta/info.json: Dataset configuration and features
- meta/episodes.jsonl: Per-episode metadata
- meta/tasks.jsonl: Task definitions
- meta/stats.json: Dataset statistics for normalization
- meta/action_stats.json: Action-specific statistics
- meta/env_meta.jsonl: Simulation environment metadata
- meta/prompt_augmentations.json: Prompt augmentation data
- meta/skills/*.yaml: Skill metadata (separate from JSON)

Author: Generated from dataset code analysis
Date: 2025-10-29
"""

from typing import Dict, List, Any, Optional, Union
from pydantic import BaseModel, Field, field_validator, model_validator
from pathlib import Path


# ============================================================================
# Feature Definitions (used in info.json)
# ============================================================================


class FeatureInfo(BaseModel):
    """Feature metadata for a single data modality.

    Defines the dtype, shape, and names for observations, actions, etc.
    """

    dtype: str = Field(
        ...,
        description="Data type: 'float32', 'int64', 'video', 'image', 'depth', 'string', etc.",
    )
    shape: List[int] = Field(
        ...,
        description="Shape of the feature array, e.g., [7] for joint angles, [480, 640, 3] for images",
    )
    names: Optional[Union[List[str], Dict[str, Any]]] = Field(
        None, description="Optional names for each dimension of the feature"
    )
    rep: Optional[str] = Field(
        None,
        description="Representation type for poses/rotations, e.g., 'rotation_6d', 'quaternion'",
    )
    info: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional info like video encoding details (codec, pix_fmt, etc.)",
    )

    class Config:
        extra = "allow"  # Allow additional fields for extensibility


# ============================================================================
# info.json Schema
# ============================================================================


class DatasetInfo(BaseModel):
    """Schema for meta/info.json - main dataset configuration file.

    Contains dataset metadata, features, paths, and statistics.
    Created by: LeRobotDatasetMetadata.create() and updated by save_episode()
    Read by: load_info() in dataset_utils/utils.py
    """

    codebase_version: str = Field(
        ...,
        description="Version of the codebase used to create this dataset, e.g., 'v2.0'",
    )
    robot_type: str = Field(
        ..., description="Robot type identifier, e.g., 'xarm_dual', 'ur5e_robotiq'"
    )
    total_episodes: int = Field(
        0, ge=0, description="Total number of episodes in the dataset"
    )
    total_frames: int = Field(
        0, ge=0, description="Total number of frames across all episodes"
    )
    total_tasks: int = Field(
        0, ge=0, description="Total number of unique tasks in the dataset"
    )
    total_videos: int = Field(
        0,
        ge=0,
        description="Total number of video files (total_episodes * num_video_keys)",
    )
    total_chunks: int = Field(
        0,
        ge=0,
        description="Total number of episode chunks (for organizing large datasets)",
    )
    chunks_size: int = Field(
        1000, gt=0, description="Maximum number of episodes per chunk, default 1000"
    )
    fps: int = Field(
        ..., gt=0, description="Frames per second used during data collection"
    )
    splits: Dict[str, str] = Field(
        default_factory=dict,
        description="Dataset splits, e.g., {'train': '0:100', 'test': '100:120'}",
    )
    data_path: str = Field(
        ...,
        description="Format string for parquet data files, e.g., 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'",
    )
    video_path: Optional[str] = Field(
        None,
        description="Format string for video files, e.g., 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'",
    )
    depth_path: Optional[str] = Field(
        None,
        description="Format string for depth files (for datasets with depth sensors)",
    )
    features: Dict[str, FeatureInfo] = Field(
        ...,
        description="Dictionary mapping feature names to their metadata (observations, actions, etc.)",
    )
    skills: Optional[Dict[str, Dict[str, int]]] = Field(
        None,
        description="Skill statistics: maps skill instruction to {'episode_nums': int, 'num_of_frames': int}",
    )

    class Config:
        extra = "allow"  # Allow additional fields


# ============================================================================
# episodes.jsonl Schema
# ============================================================================


class SkillFrameLabels(BaseModel):
    """Skill-related frame labels within an episode."""

    skill_sequence: List[str] = Field(
        default_factory=list,
        description="Ordered list of skill IDs executed in this episode",
    )
    skill_quality: List[str] = Field(
        default_factory=list,
        description="Quality label for each skill: 'smooth', 'corrected', 'failed', etc.",
    )
    breakpoints: List[int] = Field(
        default_factory=list,
        description="Frame indices where skills transition (length = len(skill_sequence) - 1)",
    )

    @model_validator(mode="after")
    def validate_consistency(self) -> "SkillFrameLabels":
        """Validate that breakpoints match skill_sequence and skill_quality."""
        if self.skill_sequence and self.skill_quality:
            expected_breakpoints = len(self.skill_sequence) - 1
            if len(self.breakpoints) != expected_breakpoints:
                # Allow empty breakpoints for single skill
                if not (len(self.skill_sequence) == 1 and len(self.breakpoints) == 0):
                    raise ValueError(
                        f"Expected {expected_breakpoints} breakpoints for {len(self.skill_sequence)} skills, "
                        f"got {len(self.breakpoints)}"
                    )
        return self


class FrameLabels(BaseModel):
    """Container for all frame-level labels in an episode."""

    skill: Optional[SkillFrameLabels] = Field(
        None, description="Skill-related frame labels"
    )

    class Config:
        extra = "allow"  # Allow additional label types


class StartEndRange(BaseModel):
    """Valid frame range for an episode (optional trimming)."""

    start_frame: int = Field(..., ge=0, description="Starting frame index (inclusive)")
    end_frame: int = Field(..., ge=0, description="Ending frame index (exclusive)")

    @model_validator(mode="after")
    def validate_range(self) -> "StartEndRange":
        """Validate that end_frame > start_frame."""
        if self.end_frame <= self.start_frame:
            raise ValueError(
                f"end_frame ({self.end_frame}) must be > start_frame ({self.start_frame})"
            )
        return self


class EpisodeMetadata(BaseModel):
    """Schema for each line in meta/episodes.jsonl.

    Contains metadata for a single episode including task, length, quality, and frame labels.
    Created by: LeRobotDatasetMetadata.save_episode()
    Read by: load_episodes() in dataset_utils/utils.py
    """

    episode_index: int = Field(..., ge=0, description="Unique index for this episode")
    tasks: List[str] = Field(
        ..., min_length=1, description="List of task descriptions (usually length 1)"
    )
    length: int = Field(..., gt=0, description="Number of frames in this episode")
    robot_type: Optional[str] = Field(
        None, description="Robot type for this episode (should match info.json)"
    )
    quality: Optional[str] = Field(
        None,
        description="Episode quality label: 'smooth', 'corrected', 'failed', 'unlabelled', etc.",
    )
    collector_name: Optional[str] = Field(
        None, description="Name of the person who collected this episode"
    )
    collection_time: Optional[str] = Field(
        None,
        description="Timestamp when episode was collected, e.g., '2025-07-23 18:54:26'",
    )
    frame_labels: Optional[FrameLabels] = Field(
        None, description="Frame-level labels (skills, etc.)"
    )
    env_index: Optional[int] = Field(
        None,
        ge=0,
        description="Index into env_meta.jsonl (for simulation datasets only)",
    )
    start_end: Optional[StartEndRange] = Field(
        None, description="Valid frame range if episode needs trimming"
    )

    class Config:
        extra = "allow"  # Allow additional metadata fields


# ============================================================================
# tasks.jsonl Schema
# ============================================================================


class TaskMetadata(BaseModel):
    """Schema for each line in meta/tasks.jsonl.

    Maps task indices to task descriptions.
    Created by: LeRobotDatasetMetadata.save_episode() when new task encountered
    Read by: load_tasks() in dataset_utils/utils.py
    """

    task_index: int = Field(..., ge=0, description="Unique index for this task")
    task: str = Field(
        ..., description="Natural language task description, e.g., 'xarm_dual:packing'"
    )


# ============================================================================
# stats.json Schema
# ============================================================================


class FeatureStats(BaseModel):
    """Statistics for a single feature (for normalization)."""

    mean: Union[float, List[float]] = Field(
        ..., description="Mean value(s) for normalization"
    )
    std: Union[float, List[float]] = Field(
        ..., description="Standard deviation value(s) for normalization"
    )
    min: Optional[Union[float, List[float]]] = Field(
        None, description="Minimum value(s)"
    )
    max: Optional[Union[float, List[float]]] = Field(
        None, description="Maximum value(s)"
    )
    q01: Optional[Union[float, List[float]]] = Field(
        None, description="1st percentile (for robust normalization)"
    )
    q99: Optional[Union[float, List[float]]] = Field(
        None, description="99th percentile (for robust normalization)"
    )

    class Config:
        extra = "allow"  # Allow additional statistics


class DatasetStats(BaseModel):
    """Schema for meta/stats.json.

    Contains statistics for normalization of observations and actions.
    Created by: Dataset processing (not in save_episode)
    Read by: load_stats() in dataset_utils/utils.py

    Note: Structure is nested, e.g., {'observation_states_joint_angle_left': {'mean': [...], 'std': [...]}}
    """

    class Config:
        extra = "allow"  # Stats structure is flexible, feature keys at top level


# ============================================================================
# action_stats.json Schema
# ============================================================================


class ActionStats(BaseModel):
    """Schema for meta/action_stats.json.

    Action-specific statistics (structure TBD based on usage).
    Read by: load_action_stats() in dataset_utils/utils.py
    """

    class Config:
        extra = "allow"  # Allow flexible structure


# ============================================================================
# env_meta.jsonl Schema (Simulation only)
# ============================================================================


class EnvironmentMetadata(BaseModel):
    """Schema for each line in meta/env_meta.jsonl.

    Contains simulation environment configuration for reproducibility.
    Only present in simulation datasets.
    Created by: LeRobotDatasetMetadata.save_episode() for simulation episodes
    Read by: load_env_meta() in dataset_utils/utils.py
    """

    env_index: int = Field(
        ..., ge=0, description="Unique index for this environment configuration"
    )
    env_args: Dict[str, Any] = Field(
        ...,
        description="Environment initialization arguments (structure depends on simulator)",
    )


# ============================================================================
# prompt_augmentations.json Schema
# ============================================================================


class PromptAugmentations(BaseModel):
    """Schema for meta/prompt_augmentations.json.

    Maps task indices to lists of augmented prompt variations.
    Used for training with diverse language descriptions.
    Read by: load_prompt_augmentations() in dataset_utils/utils.py
    """

    class Config:
        extra = "allow"  # Keys are task_index strings, values are lists of prompts
        # Example: {"0": ["Pick up the cube", "Grasp the cube", "Get the cube"]}


# ============================================================================
# Skill Metadata (YAML files in meta/skills/)
# ============================================================================


class SkillMetadata(BaseModel):
    """Schema for skill YAML files in meta/skills/{skill_id}.yaml.

    Corresponds to robot_common.skills.skill_metadata.SkillMetadata dataclass.
    Read by: load_skills_metadata() in dataset_utils/utils.py
    """

    skill_id: str = Field(
        ...,
        description="Unique skill identifier: '{robot_type}.{skill_name}' or '{robot_type}.{skill_name}_{hash}' for grounded",
    )
    robot_type: str = Field(..., description="Robot type this skill is for")
    skill_description: str = Field(
        ..., description="Human-readable description of what the skill does"
    )
    instruction: Union[str, List[str]] = Field(
        ...,
        description="Natural language instruction(s) for the skill, may contain variables like <object_name>",
    )
    initial_condition: str = Field(
        ..., description="Preconditions required before skill execution"
    )
    terminal_conditions_set: str = Field(
        ...,
        description="Success conditions after skill execution (OR-separated alternatives)",
    )
    arguments: Dict[str, Any] = Field(
        default_factory=dict,
        description="Skill-specific arguments, including 'objects_grounding' for grounded skills",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata like 'original_skill_id' for grounded skills",
    )
    prompt_augmentations: Optional[List[str]] = Field(
        None,
        description="Alternative phrasings of the instruction for training diversity",
    )
    grounded: bool = Field(
        False, description="Whether this skill has been grounded to specific objects"
    )

    @field_validator("skill_id")
    @classmethod
    def validate_skill_id_format(cls, v: str) -> str:
        """Validate skill_id contains robot_type separator."""
        if "." not in v and ":" not in v:
            raise ValueError(f"skill_id must contain '.' or ':' separator: {v}")
        return v


# ============================================================================
# Utility Models
# ============================================================================


class DatasetMetadataFiles(BaseModel):
    """Complete set of dataset metadata files.

    Utility model for validating a complete dataset metadata directory.
    """

    info: DatasetInfo
    episodes: List[EpisodeMetadata]
    tasks: Dict[int, str] = Field(
        default_factory=dict, description="Map of task_index to task description"
    )
    stats: Optional[Dict[str, Any]] = None
    action_stats: Optional[Dict[str, Any]] = None
    env_meta: Optional[Dict[int, Dict[str, Any]]] = None
    prompt_augmentations: Optional[Dict[str, List[str]]] = None
    skills: Optional[Dict[str, SkillMetadata]] = Field(
        default_factory=dict, description="Map of skill_id to SkillMetadata"
    )

    @model_validator(mode="after")
    def validate_consistency(self) -> "DatasetMetadataFiles":
        """Cross-validate metadata consistency."""
        # Check episode count matches
        if len(self.episodes) != self.info.total_episodes:
            raise ValueError(
                f"info.total_episodes ({self.info.total_episodes}) != "
                f"len(episodes) ({len(self.episodes)})"
            )

        # Check task count matches
        if len(self.tasks) != self.info.total_tasks:
            raise ValueError(
                f"info.total_tasks ({self.info.total_tasks}) != "
                f"len(tasks) ({len(self.tasks)})"
            )

        # Check frame count matches
        total_frames = sum(ep.length for ep in self.episodes)
        if total_frames != self.info.total_frames:
            raise ValueError(
                f"info.total_frames ({self.info.total_frames}) != "
                f"sum of episode lengths ({total_frames})"
            )

        return self


# ============================================================================
# Validation and Loading Utilities
# ============================================================================


def load_and_validate_info(info_path: Path) -> DatasetInfo:
    """Load and validate info.json file."""
    import json

    with open(info_path) as f:
        data = json.load(f)
    return DatasetInfo(**data)


def load_and_validate_episodes(episodes_path: Path) -> List[EpisodeMetadata]:
    """Load and validate episodes.jsonl file."""
    import jsonlines

    episodes = []
    with jsonlines.open(episodes_path) as reader:
        for line in reader:
            episodes.append(EpisodeMetadata(**line))
    return episodes


def load_and_validate_tasks(tasks_path: Path) -> Dict[int, str]:
    """Load and validate tasks.jsonl file."""
    import jsonlines

    tasks = {}
    with jsonlines.open(tasks_path) as reader:
        for line in reader:
            task_meta = TaskMetadata(**line)
            tasks[task_meta.task_index] = task_meta.task
    return tasks


def load_and_validate_skill(skill_path: Path) -> SkillMetadata:
    """Load and validate a skill YAML file."""
    import yaml

    with open(skill_path) as f:
        data = yaml.safe_load(f)
    return SkillMetadata(**data)


def validate_dataset_metadata(dataset_root: Path) -> DatasetMetadataFiles:
    """Load and validate all metadata files for a dataset.

    Args:
        dataset_root: Path to dataset root directory

    Returns:
        DatasetMetadataFiles with all loaded and validated metadata

    Raises:
        ValidationError if any schemas are invalid or inconsistent
    """
    meta_dir = dataset_root / "meta"

    # Load required files
    info = load_and_validate_info(meta_dir / "info.json")
    episodes = load_and_validate_episodes(meta_dir / "episodes.jsonl")
    tasks = load_and_validate_tasks(meta_dir / "tasks.jsonl")

    # Load optional files
    stats = None
    if (meta_dir / "stats.json").exists():
        import json

        with open(meta_dir / "stats.json") as f:
            stats = json.load(f)

    action_stats = None
    if (meta_dir / "action_stats.json").exists():
        import json

        with open(meta_dir / "action_stats.json") as f:
            action_stats = json.load(f)

    env_meta = None
    if (meta_dir / "env_meta.jsonl").exists():
        import jsonlines

        env_meta = {}
        with jsonlines.open(meta_dir / "env_meta.jsonl") as reader:
            for line in reader:
                env_data = EnvironmentMetadata(**line)
                env_meta[env_data.env_index] = env_data.env_args

    prompt_augmentations = None
    if (meta_dir / "prompt_augmentations.json").exists():
        import json

        with open(meta_dir / "prompt_augmentations.json") as f:
            prompt_augmentations = json.load(f)

    skills = {}
    skills_dir = meta_dir / "skills"
    if skills_dir.exists():
        for skill_file in skills_dir.glob("*.yaml"):
            skill = load_and_validate_skill(skill_file)
            skills[skill.skill_id] = skill

    # Validate all together
    return DatasetMetadataFiles(
        info=info,
        episodes=episodes,
        tasks=tasks,
        stats=stats,
        action_stats=action_stats,
        env_meta=env_meta,
        prompt_augmentations=prompt_augmentations,
        skills=skills,
    )

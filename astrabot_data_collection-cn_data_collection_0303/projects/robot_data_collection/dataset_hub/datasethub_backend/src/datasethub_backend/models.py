from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from datasethub_backend.data_types import DatasetEpisodeQuality


class StartEnd(BaseModel):
    start_frame: int
    end_frame: int


class FeatureMeta(BaseModel):
    dtype: str
    shape: list[int]
    names: list[str] | None = None


class InfoMeta(BaseModel):
    codebase_version: str
    robot_type: str
    total_episodes: int
    total_frames: int
    total_tasks: int
    total_videos: int
    data_path: str
    video_path: str
    features: dict[str, FeatureMeta]
    skills: Optional[dict[str, dict[str, int]]] = None


class SkillMeta(BaseModel):
    arguments: dict
    grounded: bool
    initial_condition: str
    instruction: str
    metadata: dict
    robot_type: str
    skill_description: str
    skill_id: str
    terminal_conditions_set: str


class DatasetInfo(BaseModel):
    info_meta: dict
    info_meta_obj: InfoMeta | None
    skill_meta: dict[str, SkillMeta]


class DatasetResponse(BaseModel):
    path: str
    exists: bool
    dataset_info: Optional[DatasetInfo] = None
    error: Optional[str] = None


class SkillInfo(BaseModel):
    skill_sequence: list[str]
    skill_quality: list[str]
    breakpoints: list[int]


class FrameLabel(BaseModel):
    skill: SkillInfo


class EpisodeInfoMeta(BaseModel):
    episode_index: int
    tasks: list[str]
    length: int
    collector_name: str
    quality: DatasetEpisodeQuality
    collection_time: str | None = None
    frame_labels: FrameLabel
    start_end: StartEnd | None = None
    segments: dict[str, list[tuple[int, int]]] = Field(
        default_factory=dict,
        description="Segments of the episode, keyed by categories, each containing a list of tuples of (start_frame, end_frame)",
    )
    reviewer: str | None = None
    reviewer_timestamp: str | None = None
    model_name: str | None = None


class EpisodeInfo(BaseModel):
    meta: dict
    meta_obj: EpisodeInfoMeta
    videos_path: dict[str, str]
    parquet_path: str


class EpisodeResponse(BaseModel):
    episode_id: str
    dataset_path: str
    exists: bool
    episode_info: Optional[EpisodeInfo] = None
    error: Optional[str] = None


class UpdateEpisodeRequest(BaseModel):
    quality: DatasetEpisodeQuality | None = Field(description="Quality of the episode")
    start_end: StartEnd | None = Field(
        description="Start and end frame of the episode", default=None
    )


class UpdateEpisodeResponse(BaseModel):
    episode_id: str
    dataset_path: str
    success: bool
    error: Optional[str] = None


class AllEpisodesResponse(BaseModel):
    """Response model for fetching all episode metadata"""

    dataset_path: str
    total_episodes: int
    episodes: List[EpisodeInfoMeta]
    error: Optional[str] = None


class BulkUpdateEpisodesRequest(BaseModel):
    """Request model for bulk updating episode metadata"""

    episodes: List[EpisodeInfoMeta]
    reviewer_email: str
    commit_message: Optional[str] = None  # Optional commit message for LakeFS
    branch: Optional[str] = "main"  # LakeFS branch to commit to


class BulkUpdateEpisodesResponse(BaseModel):
    """Response model for bulk update operation"""

    dataset_path: str
    updated_count: int
    updated_episodes: List[EpisodeInfoMeta]
    success: bool
    error: Optional[str] = None
    commit_id: Optional[str] = None  # LakeFS commit ID if committed


class FileObject(BaseModel):
    """Represents a file or directory object in S3 storage"""

    name: str
    path: str
    size: int
    created_at: datetime
    modified_at: datetime
    is_file: bool
    is_directory: bool
    is_dataset: Optional[bool] = None


class DirectoryListingResponse(BaseModel):
    """Response model for directory listing endpoint"""

    path: str
    recursive: bool
    total_objects: int
    objects: List[FileObject]


class InspectionComputeRequest(BaseModel):
    """Request model for starting inspection computation."""

    dataset_path: str
    inspection_type: str
    force_recompute: bool = False


class InspectionComputeResponse(BaseModel):
    """Response model for compute inspection endpoint."""

    status: str  # "started", "already_running", "cached"
    progress: Optional[float] = None
    message: Optional[str] = None
    started_at: Optional[str] = None


class InspectionStatusResponse(BaseModel):
    """Response model for inspection status."""

    status: str  # "idle", "running", "completed", "failed"
    progress: Optional[float] = None
    message: Optional[str] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    elapsed_seconds: Optional[float] = None


class InspectionResultResponse(BaseModel):
    """Response model for inspection result."""

    data: Dict[str, Any]
    metadata: Dict[str, Any]


class InspectionTypeInfo(BaseModel):
    """Information about an inspection type."""

    type: str
    name: str
    description: str


class InspectionListItem(BaseModel):
    """Item in inspection list response."""

    type: str
    name: str
    description: str
    status: str
    progress: Optional[float] = None
    last_computed: Optional[str] = None


class DatasetSummary(BaseModel):
    """Summary of a dataset."""

    name: str
    path: str = Field(description="Path to the dataset")
    total_episodes: int
    total_frames: int
    episode_review_percentage: float = Field(
        description="Percentage of episodes that have been reviewed"
    )
    episode_quality_distribution: Dict[DatasetEpisodeQuality, int] = Field(
        description="Distribution of episode qualities, values are counts"
    )


class SkillSummary(BaseModel):
    """Summary of a skill across all datasets."""

    episode_nums: int = Field(
        description="Total number of episodes containing this skill"
    )
    num_of_frames: int = Field(description="Total number of frames for this skill")


class DatasetSummaryMeta(BaseModel):
    """Metadata for a dataset summary."""

    datasets: list[DatasetSummary]
    repo_name: str = Field(description="Name of the repository")
    branch: str = Field(description="Name of the branch")
    commit: str = Field(
        description="Commit ID of when the dataset summary was calculated"
    )
    skills: dict[str, SkillSummary] = Field(
        default_factory=dict,
        description="Aggregated skill information across all datasets in the repository",
    )

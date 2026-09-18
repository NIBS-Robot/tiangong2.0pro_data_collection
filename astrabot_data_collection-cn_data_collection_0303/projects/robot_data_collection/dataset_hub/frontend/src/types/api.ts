export interface FileObject {
  name: string;
  path: string;
  size: number;
  created_at: string;
  modified_at: string;
  is_file: boolean;
  is_directory: boolean;
  is_dataset?: boolean;
}

export interface DirectoryListingResponse {
  path: string;
  recursive: boolean;
  total_objects: number;
  objects: FileObject[];
}

export interface ApiError {
  detail: string;
}

// Repository types
export interface RepoInfo {
  id: string;
}

export interface RepoListResponse {
  repos: RepoInfo[];
  total: number;
}

// Branch management types
export interface BranchCreateRequest {
  branch_name: string;
  source_branch?: string;
}

export interface BranchInfo {
  id: string;
  commit_id: string;
  creation_date?: string;
  source_branch?: string;
}

export interface BranchCreateResponse {
  success: boolean;
  branch?: BranchInfo;
  error?: string;
}

// Repo Inspection types
export interface RepoInspectionType {
  type: string;
  name: string;
  description: string;
}

export interface RepoComputeRequest {
  repo: string;
  branch: string;
  inspection_type: string;
  force_recompute?: boolean;
  dataset_filter?: string;
}

export interface RepoInspectionStatusResponse {
  status: string;
  progress?: number;
  message?: string;
  started_at?: string;
  completed_at?: string;
  elapsed_seconds?: number;
  total_datasets?: number;
  completed_datasets?: number;
  failed_datasets?: number;
}

export interface RepoInspectionResultResponse {
  data: DatasetSummaryMeta | Record<string, unknown>;
  metadata: {
    computed_at?: string;
    computation_time?: number;
    repo: string;
    branch: string;
    inspection_type: string;
  };
}

export interface RepoInspectionListItem {
  type: string;
  name: string;
  description: string;
  status: string;
  last_computed?: string;
}

// Dataset Summary types
export interface DatasetSummary {
  name: string;
  path: string;
  total_episodes: number;
  total_frames: number;
  episode_review_percentage: number;
  episode_quality_distribution: Record<string, number>;
}

export interface SkillSummary {
  episode_nums: number;
  num_of_frames: number;
}

export interface DatasetSummaryMeta {
  datasets: DatasetSummary[];
  repo_name: string;
  branch: string;
  commit: string;
  skills?: Record<string, SkillSummary>;
}

export interface BranchListResponse {
  branches: BranchInfo[];
  total: number;
}

// Commit history types
export interface CommitInfo {
  id: string;
  message: string;
  author: string;
  creation_date?: string;
  metadata: Record<string, string | number | boolean>;
}

export interface CommitHistoryResponse {
  commits: CommitInfo[];
  total: number;
  branch: string;
  dataset_path?: string;
}

export interface CommitDetailsResponse {
  id: string;
  message: string;
  author: string;
  creation_date?: string;
  metadata: Record<string, string | number | boolean>;
  parents: string[];
}

export interface DatasetInfoMeta {
  total_episodes?: number;
  created_at?: string;
  description?: string;
  [key: string]: unknown;
}

export interface FeatureMeta {
  dtype: string;
  shape: number[];
  names?: string[] | null;
}

export interface InfoMetaObj {
  codebase_version: string;
  robot_type: string;
  total_episodes: number;
  total_frames: number;
  total_tasks: number;
  total_videos: number;
  data_path: string;
  video_path: string;
  features: Record<string, FeatureMeta>;
}

export interface SkillMeta {
  arguments: Record<string, unknown>;
  grounded: boolean;
  initial_condition: string;
  instruction: string;
  metadata: Record<string, unknown>;
  robot_type: string;
  skill_description: string;
  skill_id: string;
  terminal_conditions_set: string;
}

export interface DatasetInfo {
  info_meta: DatasetInfoMeta;
  info_meta_obj: InfoMetaObj | null;
  skill_meta: Record<string, SkillMeta>;
}

export interface DatasetResponse {
  path: string;
  exists: boolean;
  dataset_info?: DatasetInfo;
  error?: string;
}

export type EpisodeQuality = "smooth" | "corrected" | "fail" | "N/A" | "abort";

export interface StartEnd {
  start_frame: number;
  end_frame: number;
}

export interface SkillInfo {
  skill_sequence: string[];
  skill_quality: string[];
  breakpoints: number[];
}

export interface FrameLabel {
  skill: SkillInfo;
}

export interface EpisodeInfoMeta {
  episode_index: number;
  tasks: string[];
  length: number;
  collector_name: string;
  quality: EpisodeQuality;
  collection_time: string;
  frame_labels: FrameLabel;
  start_end?: StartEnd | null;
  segments?: Record<string, Array<[number, number]>> | null;
  reviewer?: string | null;
  reviewer_timestamp?: string | null;
  model_name?: string | null;
}

export interface EpisodeInfo {
  meta: Record<string, unknown>;
  meta_obj: EpisodeInfoMeta;
  videos_path: Record<string, string>;
  parquet_path: string;
}

export interface EpisodeResponse {
  episode_id: string;
  dataset_path: string;
  exists: boolean;
  episode_info?: EpisodeInfo;
  error?: string;
}

export interface UpdateEpisodeRequest {
  quality?: EpisodeQuality;
  start_end?: StartEnd;
  segments?: Record<string, Array<[number, number]>> | null;
}

export interface UpdateEpisodeResponse {
  episode_id: string;
  dataset_path: string;
  success: boolean;
  error?: string;
}

export interface AllEpisodesResponse {
  dataset_path: string;
  total_episodes: number;
  episodes: EpisodeInfoMeta[];
  error?: string;
}

export interface BulkUpdateEpisodesRequest {
  episodes: EpisodeInfoMeta[];
  reviewer_email: string;
  commit_message?: string;  // Optional commit message for LakeFS
  branch?: string;  // LakeFS branch to commit to (defaults to "main")
}

export interface BulkUpdateEpisodesResponse {
  dataset_path: string;
  updated_count: number;
  updated_episodes: EpisodeInfoMeta[];
  success: boolean;
  error?: string;
  commit_id?: string;  // LakeFS commit ID if committed
}

// Authentication types
export interface User {
  id: string;
  email: string;
  username: string;
  full_name?: string;
  is_active: boolean;
  created_at: string;
}

export interface UserCreate {
  email: string;
  username: string;
  password: string;
  full_name?: string;
}

export interface UserLogin {
  email: string;
  password: string;
}

export interface Token {
  access_token: string;
  token_type: string;
}

export interface LoginResponse {
  user: User;
  token: Token;
}

export interface RegisterResponse {
  user: User;
  message: string;
}

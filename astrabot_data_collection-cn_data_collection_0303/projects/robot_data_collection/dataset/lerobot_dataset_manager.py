"""
Author: Si-Yuan Huang
Date: 2025-02-15 04:13:47
LastEditors: Zhexin Shen jefferyshen1015@gmail.com
LastEditTime: 2025-07-29 11::20
FilePath: /code/projects/robot_learning/robot_learning/dataset/lerobot_dataset_manager.py
Description:
1. A data management version for lerobot dataset - used for data collection and data management.
2. This class is not intended for training - training methods are removed.
"""

# from imp import source_from_cache  # Removed: imp module deprecated in Python 3.12
import multiprocessing
import logging
from typing import Dict, List
import os
import shutil
import json
import jsonlines
import tempfile
from pathlib import Path
import datasets
import numpy as np
import PIL.Image
import torch
from datasets import load_dataset
import warnings
import zarr
import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from botocore.config import Config
import mimetypes
from concurrent.futures import ThreadPoolExecutor, as_completed
from robot_common.dataset.base_dataset import BaseDataset
import lakefs
from robot_common.utils.lakefs_utils import (
    is_lakefs_path,
    sanitize_branch_name,
    get_or_create_branch,
    upload_episode_files,
    parse_lakefs_path,
)

# from robot_common.dataset.dataset_utils.normalize_util import (
#     calculate_dataset_statistics,
# )
from robot_common.dataset.dataset_utils.image_writer import (
    AsyncImageWriter,
    write_image,
)
from robot_common.dataset.dataset_utils.utils import (
    DEFAULT_CHUNK_SIZE,
    SKILLS_PATH,
    DEFAULT_IMAGE_PATH,
    STATS_PATH,
    check_timestamps_sync,
    check_version_compatibility,
    get_episode_global_index,
    get_hf_features_from_features,
    hf_transform_to_torch,
    serialize_dict,
    write_json,
    write_parquet,
)
from robot_common.dataset.dataset_utils.video_utils import (
    decode_video_frames_torchvision,
    encode_video_frames_cv2,
    encode_video_frames,
    encode_video_frames_imageio,
    decode_all_video_frames_torchvision,
)
from robot_common.dataset.lerobot_dataset_meta import LeRobotDatasetMetadata
import concurrent.futures
from tqdm import tqdm
import sys

CODEBASE_VERSION = "v2.0"
LEROBOT_HOME = Path(
    os.getenv("LEROBOT_HOME", "~/.cache/huggingface/lerobot")
).expanduser()


class LeRobotDatasetManager(BaseDataset):
    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        tolerance_s: float = 1e-4,
        debug_sampling: bool = True,
        video_backend: str | None = None,
        # load_labels: bool = None,
        # TODO: we don't need this lerobot stuff.
        local_files_only: bool = True,
        download_videos: bool = False,
        video_encode_method: str = "cv2",
        # TODO: support post-initialize skill sequence
        skill_sequence: List[str] | None = None,
        skill_library_path: str | None = None,
        dora_graph_path: str | None = None,
        live_upload: bool = False,
        task_id: str = "",
        # action_compose: list[str] | None = None
    ):
        super().__init__()
        self.repo_id = repo_id
        self.task_id = task_id
        self.episodes = None
        self.tolerance_s = tolerance_s
        self.video_backend = video_backend if video_backend else "pyav"
        self.local_files_only = local_files_only
        self.lakefs_info = None  # Will store LakeFS information if using LakeFS path
        if is_lakefs_path(root):
            self.bucket_name,_,_ = parse_lakefs_path(root)
        else:
            self.bucket_name = None
        # Store original root for LakeFS handling
        self.original_root = root
        
        # Temporarily set root for metadata initialization
        temp_root = Path(root) if root else LEROBOT_HOME / repo_id
        if is_lakefs_path(root):
            temp_root = root
        else:
            temp_root = Path(root) if root else LEROBOT_HOME / repo_id

        # => Added: debug_sampling to return more information in sampled dict.
        self.debug_sampling = debug_sampling

        # Used during data recording. Important to initialize it to enable
        # async image writing; otherwise huge lag will be introduced.
        self.image_writer = None
        self.episode_buffer = None
        
        # =====Load metadata=====
        self.meta = LeRobotDatasetMetadata(
            self.repo_id,
            temp_root,
            self.local_files_only,
            load_skill_metadata=False,  # No need to load the actual skill metadata for data collection.
            original_root=self.original_root,  # Pass original root for LakeFS handling
        )

        # Use the root from metadata (which may be a temporary directory for LakeFS)
        self.root = self.meta.root
        print(f"DBG: LeRobotDatasetManager using root: {self.root}")
        
        # Ensure the root directory exists (for local paths)
        if not is_lakefs_path(str(self.original_root)) and self.root:
            self.root.mkdir(exist_ok=True, parents=True)

        # Check frame count and image count.
        self.meta_info_sanity_check()

        # Inherit LakeFS info from metadata if available
        if hasattr(self.meta, 'lakefs_info') and self.meta.lakefs_info:
            self.lakefs_info = self.meta.lakefs_info

        if skill_sequence is not None and skill_library_path is not None:
            # If meta need to be updated, update it.
            self.meta.update_skills(skill_sequence, skill_library_path)
        # if load_labels is not None:
        #     task_status_labels = self.meta.get_task_labels()
        #     self.episodes = []
        #     for label in load_labels:
        #         self.episodes.extend(task_status_labels[label])
        #     self.episodes.sort()
        # Check version
        check_version_compatibility(self.repo_id, self.meta._version, CODEBASE_VERSION)

        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(
            self.meta.episodes, self.episodes
        )
        # Check timestamps
        if "lakefs" not in str(self.root):
            check_timestamps_sync(
                self.hf_dataset, self.episode_data_index, self.fps, self.tolerance_s
            )

        # Available stats implies all videos have been encoded and dataset is iterable
        self.consolidated = self.meta.stats is not None
        self.episode_video_encode_failure_list = []

        # A flag to skip video frame query to save time during stats computation.
        self.skip_video_frame_query = False
        self.video_encode_method = video_encode_method

        # whether to enable live upload to object storage
        self.live_upload: bool = live_upload
        if live_upload:
            self._setup_live_upload(create_branch= False)

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        root: str | Path,
        # robot=None,
        robot_type: str | None = None,
        features: dict | None = None,
        use_videos: bool = False,
        use_depth: bool = False,
        tolerance_s: float = 1e-4,
        image_writer_processes: int = 0,
        image_writer_threads: int = 0,
        video_backend: str | None = None,
        video_encode_method: str = "cv2",
        skill_sequence: List[str] | None = None,
        skill_library_path: str | None = None,
        dora_graph_path: str | None = None,
        live_upload: bool = True,
        task_id: str = "",
        bucket_name: str = "cn-dataset",
        # action_compose: list[str] | None = None
    ) -> "LeRobotDatasetManager":
        # Create empty instance.
        obj = cls.__new__(cls)
        # Initialize metadata.
        obj.meta = LeRobotDatasetMetadata.create(
            repo_id=repo_id,
            fps=fps,
            root=root,
            # robot=robot,
            robot_type=robot_type,
            features=features,
            use_videos=use_videos,
            use_depth=use_depth,
            skill_sequence=skill_sequence,
            skill_library_path=skill_library_path,
            dora_graph_path=dora_graph_path  
        )
        # Initialize instance variables.
        obj.task_id = task_id
        obj.repo_id = obj.meta.repo_id
        obj.repo_id.replace("dataset/", "") 
        obj.root = obj.meta.root
        obj.local_files_only = obj.meta.local_files_only
        obj.tolerance_s = tolerance_s
        obj.image_writer = None
        # Initialize image writer.
        if image_writer_processes or image_writer_threads:
            obj.start_image_writer(image_writer_processes, image_writer_threads)
        obj.episode_buffer = obj.create_episode_buffer()
        obj.consolidated = True
        obj.episodes = None
        obj.hf_dataset = None
        obj.episode_data_index = None
        obj.video_backend = video_backend if video_backend is not None else "pyav"
        obj.episode_video_encode_failure_list = []
        obj.skip_video_frame_query = False
        obj.video_encode_method = video_encode_method
        obj.lakefs_info = None
        obj.live_upload = live_upload
        obj.bucket_name = bucket_name
        print(f"DBG: Setting bucket_name to: {bucket_name}")
        # whether to enable live upload to object storage
        if live_upload:
            print(f"DBG: About to call _setup_live_upload with bucket_name: {obj.bucket_name}")
            obj._setup_live_upload()
        return obj


    def _setup_live_upload(self, create_branch: bool = True):
        """Setup live upload process."""
        self.live_upload = True
        print(f"DBG: _setup_live_upload called with bucket_name: {getattr(self, 'bucket_name', 'NOT_SET')}")
        
        # Sanitize repo_id to create a valid branch name
        branch_name = sanitize_branch_name(self.repo_id)
        
        # Use the centralized LakeFS utilities
        self.repository = get_or_create_branch(self.bucket_name, branch_name, "main",create_branch=create_branch)
        
        self.episode_waiting_queue: multiprocessing.Queue[int] = multiprocessing.Queue()
        self._live_upload_process = multiprocessing.Process(
            target=self._live_upload_process_main
        )
        self._live_upload_process.start()

    def meta_info_sanity_check(self):
        """
        Check the meta info of the dataset.
        Use epsiodes.jsonl as the standard.
        """
        # Check frame count and image count.
        # Count the number of episodes.
        # Num episodes
        num_episodes = len(self.meta.episodes)
        frame_count = 0
        for episode_meta in self.meta.episodes:
            frame_count += episode_meta["length"]

        if frame_count != self.meta.total_frames:
            print(
                f"Frame count {frame_count} does not match total frames {self.meta.total_frames} in the metadata, updating the metadata."
            )
            self.meta.info["total_frames"] = frame_count
        if num_episodes != self.meta.total_episodes:
            print(
                f"Number of episodes {num_episodes} does not match total episodes {self.meta.total_episodes} in the metadata, updating the metadata."
            )
            self.meta.info["total_episodes"] = num_episodes
        num_video_keys = len(self.meta.video_keys)
        num_videos = num_episodes * num_video_keys
        if num_videos != self.meta.info["total_videos"]:
            print(
                f"Number of videos {num_videos} does not match total videos {self.meta.info['total_videos']} in the metadata, updating the metadata."
            )
            self.meta.info["total_videos"] = num_videos

    def load_hf_dataset(self) -> datasets.Dataset:
        """hf_dataset contains all the observations, states, actions, rewards, etc."""
        if self.episodes is None:
            # Load the entire dataset.
            path = str(self.root / "data")
            hf_dataset = load_dataset("parquet", data_dir=path, split="train")
        else:
            # Load the selected episodes - used to exclude discarded episodes.
            files = [
                str(self.root / self.meta.get_data_file_path(ep_idx))
                for ep_idx in self.episodes
            ]
            hf_dataset = load_dataset("parquet", data_files=files, split="train")

        # TODO(aliberts): hf_dataset.set_format("torch")
        hf_dataset.set_transform(
            hf_transform_to_torch
        )  # This already adds ToTensor() to the images
        return hf_dataset

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.meta.fps

    @property
    def num_frames(self) -> int:
        """Number of frames in selected episodes."""
        return (
            len(self.hf_dataset)
            if self.hf_dataset is not None
            else self.meta.total_frames
        )

    @property
    def num_episodes(self) -> int:
        """Number of episodes selected."""
        return (
            len(self.episodes)
            if self.episodes is not None
            else self.meta.total_episodes
        )

    @property
    def features(self) -> Dict[str, dict]:
        return self.meta.features

    @property
    def hf_features(self) -> datasets.Features:
        """Features of the hf_dataset."""
        if self.hf_dataset is not None:
            return self.hf_dataset.features
        else:
            return get_hf_features_from_features(self.features)

    def _get_query_timestamps(
        self,
        current_ts: float,
        query_indices: Dict[str, List[int]] | None = None,
    ) -> Dict[str, List[float]]:
        # TODO: Remove this - for old way of querying video frames.
        query_timestamps = {}
        for key in self.meta.video_keys:
            if query_indices is not None and key in query_indices:
                timestamps = self.hf_dataset.select(query_indices[key])["timestamp"]
                # Convert to list before stacking
                if hasattr(timestamps, "tolist"):
                    timestamp_list = timestamps.tolist()
                else:
                    timestamp_list = list(timestamps)
                query_timestamps[key] = torch.stack(timestamp_list).tolist()
            else:
                query_timestamps[key] = [current_ts]

        return query_timestamps

    def _query_videos(
        self, query_timestamps: Dict[str, List[float]], ep_idx: int
    ) -> Dict:
        # TODO: Remove this - for old way of querying video frames.
        # This ep_idx is the actual episode index, not the index in the dataset.
        # As we are looking for actual video from episode.
        """Note: When using data workers (e.g. DataLoader with num_workers>0), do not call this function
        in the main process (e.g. by using a second Dataloader with num_workers=0). It will result in a
        Segmentation Fault. This probably happens because a memory reference to the video loader is created in
        the main process and a subprocess fails to access it.
        """
        item = {}
        # This is not efficient.
        for vid_key, query_ts in query_timestamps.items():
            video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)
            frames = decode_video_frames_torchvision(
                video_path, query_ts, self.tolerance_s, self.video_backend
            )
            item[vid_key] = frames.squeeze(0)
        return item

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx) -> Dict:
        # TODO: Legacy sampling code - query video frames using torchvision.io
        item = self.hf_dataset[idx]
        ep_idx = item["episode_index"].item()  # actual episode index
        query_indices = None
        if not self.skip_video_frame_query:
            if len(self.meta.video_keys) > 0:
                current_ts = item["timestamp"].item()  # timestamp from the dataset.
                query_timestamps = self._get_query_timestamps(current_ts, query_indices)
                video_frames = self._query_videos(query_timestamps, ep_idx)
                item = {**video_frames, **item}

        return item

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

    def create_episode_buffer(self, episode_index: int | None = None) -> Dict:
        """Create an episode buffer.

        Args:
            episode_index (int | None, optional): Index of the episode to create the buffer for. Defaults to None.
        """
        # FOR DATA COLLECTION.
        current_ep_idx = (
            self.meta.total_episodes if episode_index is None else episode_index
        )
        return {
            "size": 0,
            **{
                key: current_ep_idx if key == "episode_index" else []
                for key in self.features
            },
        }

    def _get_image_file_path(
        self, episode_index: int, image_key: str, frame_index: int
    ) -> Path:
        # FOR DATA COLLECTION.
        fpath = DEFAULT_IMAGE_PATH.format(
            image_key=image_key, episode_index=episode_index, frame_index=frame_index
        )
        return self.root / fpath

    def _save_image(
        self, image: torch.Tensor | np.ndarray | PIL.Image.Image, fpath: Path
    ) -> None:
        # FOR DATA COLLECTION.
        if self.image_writer is None:
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()
            write_image(image, fpath)
        else:
            self.image_writer.save_image(image=image, fpath=fpath)

    def _get_depth_file_path(
        self, episode_index: int, depth_key: str, frame_index: int
    ) -> Path:
        """Get the file path for depth data storage as zarr arrays."""
        # Store all frames of an episode in a single zarr file
        fpath = f"depth_data/{depth_key}/episode_{episode_index:06d}.zarr"
        return self.root / fpath

    def _save_depth(self, depth_data: torch.Tensor | np.ndarray, fpath: Path) -> None:
        """Save depth data as zarr array with compression."""
        if isinstance(depth_data, torch.Tensor):
            depth_data = depth_data.cpu().numpy()

        # Create zarr file if it doesn't exist, otherwise append
        if not fpath.exists():
            # Create new zarr array for the first frame
            # Use chunks for better compression and access patterns
            z = zarr.open(
                str(fpath),
                mode="w",
                shape=(1, *depth_data.shape),
                chunks=(1, *depth_data.shape),
                dtype=depth_data.dtype,
                compressor=zarr.Blosc(cname="zstd", clevel=3),
            )
            z[0] = depth_data
        else:
            # Append to existing zarr array
            z = zarr.open(str(fpath), mode="r+")
            # Resize to accommodate new frame
            current_frames = z.shape[0]
            z.resize(current_frames + 1, *z.shape[1:])
            z[current_frames] = depth_data

    def _load_depth(self, fpath: Path, frame_index: int = None) -> np.ndarray:
        """Load depth data from zarr array."""
        z = zarr.open(str(fpath), mode="r")
        if frame_index is not None:
            return z[frame_index]
        else:
            # Return all frames
            return z[:]

    def load_episode_depth(
        self, episode_index: int, frame_index: int, depth_key: str
    ) -> np.ndarray:
        """
        Load depth data for a specific episode, frame, and depth key.

        Args:
            episode_index (int): Episode index
            frame_index (int): Frame index within the episode
            depth_key (str): Depth key from features

        Returns:
            np.ndarray: Depth data as numpy array
        """
        depth_path = self._get_depth_file_path(
            episode_index, depth_key, 0
        )  # frame_index not used for zarr path
        if not depth_path.exists():
            raise FileNotFoundError(f"Depth zarr file not found: {depth_path}")
        return self._load_depth(depth_path, frame_index)

    def load_episode_all_depth(self, episode_index: int, depth_key: str) -> np.ndarray:
        """
        Load all depth data for an episode.

        Args:
            episode_index (int): Episode index
            depth_key (str): Depth key from features

        Returns:
            np.ndarray: All depth data for the episode with shape (num_frames, height, width)
        """
        depth_path = self._get_depth_file_path(
            episode_index, depth_key, 0
        )  # frame_index not used for zarr path
        if not depth_path.exists():
            raise FileNotFoundError(f"Depth zarr file not found: {depth_path}")
        return self._load_depth(depth_path)  # Load all frames

    def update_dataset_info(self) -> None:
        # TODO: after loading a dataset, check if the dataset is consistent with the mata info.
        loaded_frames = len(self.hf_dataset)
        if loaded_frames != self.meta.total_frames:
            raise ValueError(
                f"Loaded frames {loaded_frames} do not match the total frames {self.meta.total_frames} in the metadata."
            )
        print(loaded_frames, self.meta.total_frames)
        return

    def add_frame(self, frame: dict) -> None:
        """
        This function only adds the frame to the episode_buffer. Apart from images — which are written in a
        temporary directory — nothing is written to disk. To save those frames, the 'save_episode()' method
        then needs to be called.
        """
        if self.episode_buffer is None:
            self.episode_buffer = self.create_episode_buffer()

        frame_index = self.episode_buffer["size"]
        timestamp = (
            frame.pop("timestamp") if "timestamp" in frame else frame_index / self.fps
        )
        self.episode_buffer["frame_index"].append(frame_index)
        self.episode_buffer["timestamp"].append(timestamp)

        for key in frame:
            if key not in self.features and "index" not in key and "id" not in key:
                raise ValueError(key)

            if key not in self.features and ("index" in key or "id" in key):
                warnings.warn(f"Skipping {key} as it is not a feature.")
                continue

            if self.features[key]["dtype"] not in [
                "image",
                "video",
                "depth",
                "pointcloud",
            ]:  # TODO(depth): handle depth feature.
                # Low dimensional features are saved as numpy arrays in memory.
                item = (
                    frame[key].numpy()
                    if isinstance(frame[key], torch.Tensor)
                    else frame[key]
                )
                self.episode_buffer[key].append(item)
            elif self.features[key]["dtype"] in ["image", "video"]:
                # images and videos are saved as file paths in the episode buffer.
                img_path = self._get_image_file_path(
                    episode_index=self.episode_buffer["episode_index"],
                    image_key=key,
                    frame_index=frame_index,
                )
                if frame_index == 0:
                    img_path.parent.mkdir(parents=True, exist_ok=True)
                self._save_image(frame[key], img_path)
                self.episode_buffer[key].append(str(img_path))
        self.episode_buffer["size"] += 1

    def save_episode(
        self,
        task: str,
        encode_videos: bool = True,
        episode_data: dict | None = None,
        additional_metadata: dict = {},
        env_metadata: dict | None = None,
    ) -> bool:
        """
        This will save to disk the current episode in self.episode_buffer. Note that since it affects files on
        disk, it sets self.consolidated to False to ensure proper consolidation later on before uploading to
        the hub.

        Use 'encode_videos' if you want to encode videos during the saving of this episode. Otherwise,
        you can do it later with dataset.consolidate(). This is to give more flexibility on when to spend
        time for video encoding.

        Args:
            task (str): The task name.
            subtasks (list[str], optional): The subtask names. Defaults to None.
            encode_videos (bool, optional): Whether to encode videos. Defaults to True.
            episode_data (dict | None, optional): The episode data. Defaults to None.
            additional_metadata (dict, optional): The additional metadata that will be added to `epsiodes.jsonl`.
            env_metadata (dict | None, optional): The simulation environment metadata. Defaults to None.
        """
        if not episode_data:
            episode_buffer = self.episode_buffer
        # Get length and index of the episode for sanity check.
        episode_length = episode_buffer.pop("size")
        episode_index = episode_buffer["episode_index"]
        if (
            episode_index != self.meta.total_episodes
        ):  # checks if this is the ${totoal_episodes + 1} episode to be saved.
            # TODO(aliberts): Add option to use existing episode_index
            raise NotImplementedError(
                "You might have manually provided the episode_buffer with an episode_index that doesn't "
                "match the total number of episodes in the dataset. This is not supported for now."
            )
        # No frames in the episode buffer.
        if episode_length == 0:
            # We shouldn't raise an error here - common case when episode aborted.
            print(
                "[LeRobotDatasetManager] You must add one or several frames with `add_frame` before calling `add_episode`."
            )
            return False
        # Get the task index for the current episode.
        task_index = self.meta.get_task_index(task)
        env_index = self.meta.get_env_index(env_metadata)

        # Check if the episode buffer has all the features.
        if not set(episode_buffer.keys()) == set(self.features):
            raise ValueError(
                "[LeRobotDatasetManager] Episode buffer keys do not match the features."
            )

        # Add task index, env index, and other features.
        for key, ft in self.features.items():
            # print(key,ft)
            if key == "index":
                episode_buffer[key] = np.arange(
                    self.meta.total_frames, self.meta.total_frames + episode_length
                )
            elif key == "episode_index":
                episode_buffer[key] = np.full((episode_length,), episode_index)
            elif key == "task_index":
                episode_buffer[key] = np.full((episode_length,), task_index)
            elif key == "env_index":
                assert env_metadata is not None, "Env metadata is not provided."
                # logging.info(f"env_index filled in episode {episode_index}: {env_index}")
                episode_buffer[key] = np.full((episode_length,), env_index)
            elif ft["dtype"] in ["image", "video"]:
                continue
            elif ft["dtype"] in [
                "depth",
                "pointcloud",
            ]:  # TODO(depth): handle depth feature.
                # Convert list of depth file paths to numpy array
                episode_buffer[key] = np.array(episode_buffer[key], dtype=object)
            elif ft["dtype"] == "string":
                # Handle string features - convert list of strings to numpy array
                episode_buffer[key] = np.array(episode_buffer[key], dtype=object)
            elif len(ft["shape"]) == 1 and ft["shape"][0] == 1:
                episode_buffer[key] = np.array(episode_buffer[key], dtype=ft["dtype"])
            elif len(ft["shape"]) == 1 and ft["shape"][0] > 1:
                episode_buffer[key] = np.stack(episode_buffer[key])
            else:
                raise ValueError(
                    f"Unsupported feature type: {key} with shape {ft['shape']}"
                )
        # print(episode_buffer["skill_id"])
        # for key,ft in episode_buffer.items():
        #     print(key,episode_buffer[key].shape)
        self._wait_image_writer()
        # Save all the features to parquet file.
        self._save_episode_table(episode_buffer, episode_index)
        # Save the episode metadata to the dataset.
        self.meta.save_episode(
            episode_index,
            episode_length,
            task,
            task_index,
            additional_metadata=additional_metadata,
            env_index=env_index,
            env_metadata=env_metadata,
        )
        self.meta.save_info()
        # Encode the videos for the current episode.
        if encode_videos and len(self.meta.video_keys) > 0:
            # Normally not recommended to call this function here.
            video_paths = self.encode_episode_videos(
                episode_index, method=self.video_encode_method
            )
            for key in self.meta.video_keys:
                episode_buffer[key] = video_paths[key]
        del self.episode_buffer  # TODO: Is this needed to free up memory usage?
        # TODO: A better way is to free up the low-dim features in the dataset, not only the episode buffer.
        if not episode_data:  # Reset the buffer
            self.episode_buffer = self.create_episode_buffer()
        # Reset the consolidated flag - need to consolidate (includes stats computation and video encoding).
        self.consolidated = False

        if self.live_upload:
            self.consolidate(defer_encoding=True, keep_image_files=True)
            self.episode_waiting_queue.put(episode_index)
        return True

    def _live_upload_process_main(self) -> None:
        """
        This function is used to upload the episode to the object storage.
        """
        devnull = open(os.devnull,"w")
        while True:
            episode_index = self.episode_waiting_queue.get()

            # Check for sentinel value to stop the process
            if episode_index is None:
                logging.info("Live upload process received stop signal")
                break

            self._upload_episode(episode_index)

    def _upload_episode(self, episode_index: int) -> None:
        """
        This function is used to upload the episode to LakeFS object storage.
        """
        # encode videos and update meta
        self.encode_episode_videos(episode_index, method="imageio")
        #self.meta.write_video_info()
        # find all files related to the episode
        episode_str = f"{episode_index:06d}"
        files_to_upload = []
        for path in self.root.rglob(f"episode_{episode_str}*"):
            if path.is_file():
                files_to_upload.append(path)
        print(f"Files to upload: {files_to_upload}")
        # always sync meta folder
        # Add all files in meta folder
        folders_to_upload = [self.root / "meta"]

        # upload files to LakeFS
        if files_to_upload or folders_to_upload:
            try:
                # Determine LakeFS info for upload
                if self.lakefs_info:
                    # Use the original LakeFS path structure for resume
                    upload_lakefs_info = self.lakefs_info
                    logging.info(f"Using LakeFS resume path: {self.lakefs_info['remote_path']}")
                else:
                    # Construct default path structure
                    robot_name = self.meta.robot_type or "unknown_robot"
                    robot_task = self.task_id if self.task_id else "unknown_task"
                    dataset_root = self.root.name
                    dataset_path = f"{robot_name}/{robot_task}/{dataset_root}"
                    
                    # Create temporary lakefs_info for upload
                    upload_lakefs_info = {
                        'repository': self.bucket_name,  # Default repository
                        'branch': sanitize_branch_name(self.repo_id),
                        'remote_path': dataset_path,
                    }
                    logging.info(f"Using default LakeFS path: {dataset_path}")
                
                # Use centralized upload function
                uploaded_count = upload_episode_files(
                    files_to_upload, 
                    folders_to_upload, 
                    upload_lakefs_info, 
                    self.root
                )
                
                logging.info(f"Successfully uploaded {uploaded_count} files for episode {episode_index}")

            except Exception as e:
                logging.error(f"Error uploading episode {episode_index} files to LakeFS: {e}")
        else:
            logging.warning(f"No files found for episode {episode_index}")

    def _save_episode_table(self, episode_buffer: dict, episode_index: int) -> None:
        # Save all the features to parquet file.
        episode_dict = {key: episode_buffer[key] for key in self.hf_features}
        ep_dataset = datasets.Dataset.from_dict(
            episode_dict, features=self.hf_features, split="train"
        )
        ep_data_path = self.root / self.meta.get_data_file_path(ep_index=episode_index)
        ep_data_path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(ep_dataset, ep_data_path)

    def clear_episode_buffer(self) -> None:
        if self.episode_buffer is None:
            # Handle the case where no episode buffer is created.
            print("[LeRobotDataset] No episode buffer to created.")
            return
        episode_index = self.episode_buffer["episode_index"]
        if self.image_writer is not None:
            for cam_key in self.meta.visual_keys:
                img_dir = self._get_image_file_path(
                    episode_index=episode_index, image_key=cam_key, frame_index=0
                ).parent
                if img_dir.is_dir():
                    shutil.rmtree(img_dir)

        # Clean up depth data directories
        for key, ft in self.features.items():
            if ft["dtype"] in ["depth", "pointcloud"]:
                depth_path = self._get_depth_file_path(
                    episode_index=episode_index, depth_key=key, frame_index=0
                )
                if depth_path.exists():
                    if depth_path.is_dir():
                        shutil.rmtree(depth_path)  # Remove the zarr directory
                    else:
                        depth_path.unlink()  # Remove if it's a file
                # Also remove the parent directory if empty
                if depth_path.parent.exists() and not any(depth_path.parent.iterdir()):
                    depth_path.parent.rmdir()

        # Reset the buffer
        self.episode_buffer = self.create_episode_buffer()

    def start_image_writer(self, num_processes: int = 0, num_threads: int = 4) -> None:
        if isinstance(self.image_writer, AsyncImageWriter):
            logging.warning(
                "You are starting a new AsyncImageWriter that is replacing an already existing one in the dataset."
            )

        self.image_writer = AsyncImageWriter(
            num_processes=num_processes,
            num_threads=num_threads,
        )

    def stop_image_writer(self) -> None:
        """
        Whenever wrapping this dataset inside a parallelized DataLoader, this needs to be called first to
        remove the image_write in order for the LeRobotDataset object to be pickleable and parallelized.
        """
        if self.image_writer is not None:
            self.image_writer.stop()
            self.image_writer = None

    def _wait_image_writer(self) -> None:
        """Wait for asynchronous image writer to finish."""
        if self.image_writer is not None:
            self.image_writer.wait_until_done()

    def encode_videos(self, method="cv2") -> None:
        """
        Use ffmpeg to convert frames stored as jpg into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """
        for ep_idx in range(self.meta.total_episodes):
            self.encode_episode_videos(ep_idx, method=method)

    def encode_depth(
        self,
        frame_num_per_zarr: int = 100,
        target_size: tuple[int, int] = (84, 84),
        dtype: str = "float32",
    ):
        """
        Encode the depth images into zarr files.
        """
        # Check if depth images exist.
        depth_dir = self.root / "depth_raw"
        if not depth_dir.is_dir():
            pass
        for ep_idx in range(self.meta.total_episodes):
            self.encode_episode_depth(ep_idx, frame_num_per_zarr, target_size, dtype)

    def encode_episode_depth(
        self,
        episode_index: int,
        frame_num_per_zarr: int = 100,
        target_size: tuple[int, int] = (84, 84),
        dtype: str = "float32",
    ):
        """
        Encode the depth images into zarr files for a single episode.
        # TODO: Define the relative functions in a separate file,
        # probably named as depth_utils or pointcloud_utils.py just as video_utils.py.
        """

    def encode_episode_videos(self, episode_index: int, method="cv2") -> dict:
        """
        Use ffmpeg to convert frames stored as jpg into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """
        # import time # TODO: remove this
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
            if method == "cv2":
                episode_save_status = encode_video_frames_cv2(
                    img_dir, video_path, self.fps, overwrite=True
                )
            elif method == "ffmpeg":
                episode_save_status = encode_video_frames(
                    img_dir, video_path, self.fps, overwrite=True
                )
            elif method == "imageio":
                episode_save_status = encode_video_frames_imageio(
                    img_dir, video_path, self.fps, overwrite=True
                )
            else:
                raise ValueError(f"Invalid method: {method}")
            if not episode_save_status:
                self.episode_video_encode_failure_list.append(episode_index)
                print(
                    f"[LeRobotDataset] Episode {episode_index} video encoding failed."
                )
        return video_paths

    # def encode_depth(
    #     self,
    #     frame_num_per_zarr: int = 100
    # ):
    #     """
    #     TODO: implement depth storage.
    #     Consolidate the depth images into zarr files.
    #     """
    #     # Check if depth images exist.
    #     depth_dir = self.root / "depth_raw"
    #     if not depth_dir.is_dir():
    #         pass

    def consolidate(
        self,
        run_compute_stats: bool = False,
        keep_image_files: bool = False,
        defer_encoding: bool = False,
        **kwargs,
    ) -> None:
        """
        Consolidate the dataset by loading the hf_dataset,
        checking the timestamps, encoding videos,
        and removing image files if requested.
        """
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(
            self.meta.episodes, self.episodes
        )
        # TODO (C.C): what is this function doing...
        # check_timestamps_sync(
        #     self.hf_dataset, self.episode_data_index, self.fps, self.tolerance_s
        # )

        if len(self.meta.video_keys) > 0:
            # Convert images to videos if the type is video.
            if not defer_encoding:
                self.encode_videos(method=self.video_encode_method)
                self.meta.write_video_info()
            logging.info("[LeRobotDatasetManager] Videos encoded.")
            if not keep_image_files:
                # This is moved here as video must be used and
                # exist before removing the image files.
                img_dir = self.root / "images"
                if img_dir.is_dir():
                    shutil.rmtree(self.root / "images")
                logging.info(
                    "[LeRobotDatasetManager] Images removed after encoding videos."
                )
        # Check if number of video files are consistent with the meta.
        if not defer_encoding:
            video_files = list(self.root.rglob("*.mp4"))
            assert len(video_files) == self.meta.total_episodes * len(self.meta.video_keys)
        # Check if the number of parquet files are consistent with the meta.
        parquet_files = list(self.root.rglob("*.parquet"))
        #assert len(parquet_files) == self.meta.total_episodes
        # Run stats computation if requested.
        if run_compute_stats:
            self.stop_image_writer()
            # self.meta.stats = calculate_dataset_statistics(
            #     parquet_files, self.meta.video_keys
            # )
            serialized_stats = serialize_dict(self.meta.stats)
            write_json(serialized_stats, self.root / STATS_PATH)
            logging.info("[LeRobotDatasetManager] Stats computed and saved.")
            self.consolidated = True
        else:
            logging.warning(
                "Skipping computation of the dataset statistics, dataset is not fully consolidated."
            )

    def check_consistency(self):
        """
        1. total frame - info.json (update)
        2. episode info 'data/*', 'video/*':  (?) train: "0:244"
        3. video frame consistency with episode frame .mp4 frame == episodes.jsonl.
            If too many frames lost - label as abort. (delete episode).
        """
        # Check if total frames in meta.total_frames matches total_frames in info.json
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"Info file not found: {info_path}")
        with open(info_path, "r") as f:
            info = json.load(f)
        if self.meta.total_frames != info["total_frames"]:
            warnings.warn(
                f"Total frames in meta.total_frames ({self.meta.total_frames}) does not match total_frames in info.json ({info['total_frames']})."
            )
            ## TODO: update the info.json
        # Check if the episode info is consistent with the video files, data/*, video/*
        episode_path = self.root / "meta" / "episodes.jsonl"
        if not episode_path.is_file():
            raise FileNotFoundError(f"Episode file not found: {episode_path}")

        # Read episodes.jsonl line by line
        with jsonlines.open(episode_path) as reader:
            for episode in reader:
                print(f"Episode: {episode}")
                info_episode_frames = episode["length"]
                info_episode_index = episode["episode_index"]
                data_path = self.root / self.meta.get_data_file_path(
                    ep_index=info_episode_index
                )
                if not data_path.is_file():
                    raise FileNotFoundError(f"Data file not found: {data_path}")
                data_frames = datasets.Dataset.from_parquet(str(data_path))
                if len(data_frames) != info_episode_frames:
                    warnings.warn(
                        f"Episode {info_episode_index} has {len(data_frames)} frames, but episode info has {info_episode_frames} frames."
                    )
                for key in self.meta.video_keys:
                    video_path = self.root / self.meta.get_video_file_path(
                        ep_index=info_episode_index, vid_key=key
                    )
                    if not video_path.is_file():
                        raise FileNotFoundError(f"Video file not found: {video_path}")
                    # Get video frame count
                    video_frames = decode_all_video_frames_torchvision(
                        video_path
                    ).shape[0]
                    print(f"{key} Video frames: {video_frames}")
                    if video_frames != info_episode_frames:
                        warnings.warn(
                            f"Episode {info_episode_index} video {key} has {video_frames} frames, but episode info has {info_episode_frames} frames."
                        )

        return

    def check_video_frame_consistency(self, update_meta: bool = False):
        inconsistent_episodes = []
        for ep_idx in range(self.meta.total_episodes):
            for key in self.meta.video_keys:
                video_path = self.root / self.meta.get_video_file_path(ep_idx, key)
                if not video_path.is_file():
                    raise FileNotFoundError(f"Video file not found: {video_path}")
                this_episode_frames = ...
                this_video_frames = ...
                if len(this_episode_frames) != len(this_video_frames):
                    inconsistent_episodes.append(ep_idx)
        print(f"Inconsistent episodes: {inconsistent_episodes}")
        # TODO: label these episodes as invalid.
        if update_meta:
            from robot_common.dataset.lerobot_dataset_meta import EPISODES_PATH
            from robot_common.dataset.dataset_utils.utils import write_jsonlines

            for ep_idx in inconsistent_episodes:
                # Exclude these episodes from training.
                self.meta.episodes[ep_idx]["task_status"] = "invalid"
            write_jsonlines(self.meta.episodes, self.root / EPISODES_PATH)
        return inconsistent_episodes

    # =========Add dataset modification functions from here=========
    def add_field_to_hf_dataset(
        self,
        field_name: str,
        field_data: np.ndarray,
        field_meta: dict = None,
        save_parquet: bool = True,
    ):
        """
        TODO: This is not tested!
        Add a field the whole hf_dataset.
        """
        assert field_data.shape[0] == self.meta.total_frames, (
            "field_data must have the same number of rows as the total number of frames in the dataset"
        )
        # TODO: Test if this is correct.
        self.hf_dataset[field_name] = field_data
        if save_parquet:
            for ep_idx in range(self.meta.total_episodes):
                # TODO: Test if this is correct.
                self.add_field_to_episode_parquet(
                    episode_index=ep_idx,
                    field_name=field_name,
                    field_data=field_data,
                    field_meta=field_meta,
                )
        return

    def add_field_to_episode_parquet(
        self,
        episode_index: int,
        *,
        field_name: str,
        field_data: np.ndarray,
        # field_meta: dict = None
    ):
        """
        Add a field to the parquet file of a certian episode.
        If field does not exist in the meta, update also the meta.features.
        """
        ep_data_path = self.root / self.meta.get_data_file_path(ep_index=episode_index)
        if not ep_data_path.is_file():
            raise FileNotFoundError(f"Episode data file not found: {ep_data_path}")
        ep_dataset = datasets.Dataset.from_parquet(str(ep_data_path))
        ep_dict = ep_dataset.to_dict()
        print(ep_dict.keys())
        ep_dict[field_name] = field_data  # Now create the dataset
        new_ep_dataset = datasets.Dataset.from_dict(
            ep_dict, features=ep_dataset.features
        )
        write_parquet(new_ep_dataset, ep_data_path)
        # if field_name not in self.meta.features:
        #     assert field_meta is not None, \
        #         "field_meta must be provided if field_name is not in meta.features"
        #     self.meta.features[field_name] = field_meta
        #     self.meta.save_info()
        return

    def backup_dataset(self):
        """Create a backup of the dataset"""
        # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_root = self.root.parent / f"{self.root.name}_backup"
        backup_root.mkdir(exist_ok=True, parents=True)
        logging.info(f"Created backup at: {backup_root}")
        shutil.copytree(self.root, backup_root)
        return backup_root

    def create_dataset_f_index(self, index: List[int], saved: bool = False):
        """
        Create a new dataset from the current dataset with the given index.
        """
        # Clean up any existing subset directory first
        subset_path = self.root.parent / f"{self.root.name}_subset"
        if subset_path.exists():
            shutil.rmtree(subset_path)

        new_dataset = LeRobotDatasetManager.create(
            repo_id=self.meta.repo_id,
            fps=self.meta.fps,
            root=subset_path,  # Use the same path we just cleaned
            # robot=None,
            robot_type=self.meta.robot_type,
            features=self.meta.features,
            use_videos=True,
            tolerance_s=self.tolerance_s,
            video_backend=self.video_backend,
        )

        # Copy over the tasks from original dataset
        new_dataset.meta.tasks = self.meta.tasks.copy()
        new_dataset.meta.info["total_tasks"] = self.meta.info["total_tasks"]

        new_ep_idx = 0
        new_total_videos = 0
        new_total_frames = 0
        for edx in index:
            # Get source paths
            src_parquet = self.root / self.meta.get_data_file_path(edx)

            # Get destination paths (use current total episodes as offset)
            dst_parquet = new_dataset.root / new_dataset.meta.get_data_file_path(
                new_ep_idx
            )

            # Create destination directories if needed
            dst_parquet.parent.mkdir(parents=True, exist_ok=True)

            # Load and update parquet data
            ep_dataset = datasets.Dataset.from_parquet(str(src_parquet))
            ep_dict = ep_dataset.to_dict()

            # Update episode indices to continue from first dataset
            ep_dict["episode_index"] = np.full_like(
                ep_dict["episode_index"], new_ep_idx
            )

            # Save updated parquet file
            new_ep_dataset = datasets.Dataset.from_dict(ep_dict)
            write_parquet(new_ep_dataset, dst_parquet)
            new_total_frames += self.meta.episodes[edx]["length"]
            # Copy video files if they exist
            for vid_key in self.meta.video_keys:
                src_video = self.root / self.meta.get_video_file_path(edx, vid_key)
                dst_video = new_dataset.root / new_dataset.meta.get_video_file_path(
                    new_ep_idx, vid_key
                )
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_video, dst_video)
                new_total_videos += 1
            new_ep_idx += 1
        # original_total_episodes = self.meta.total_episodes
        new_dataset.meta.info["total_episodes"] = len(index)
        new_dataset.meta.info["total_frames"] = new_total_frames
        new_dataset.meta.info["total_videos"] = new_total_videos

        # Copy selected episodes with updated indices
        new_dataset.meta.episodes = []
        for new_idx, old_idx in enumerate(index):
            episode = self.meta.episodes[
                old_idx
            ].copy()  # Create a copy of the episode dict
            episode["episode_index"] = (
                new_idx  # Update the episode index to match new dataset
            )
            new_dataset.meta.episodes.append(episode)

        # Save updated metadata
        if saved:
            print("saving info")
            new_dataset.meta.save_info()
            new_dataset.meta.save_tasks()
            new_dataset.meta.save_episodes()

            # Reload dataset after saving
            new_dataset.hf_dataset = new_dataset.load_hf_dataset()
            new_dataset.episode_data_index = get_episode_global_index(
                new_dataset.meta.episodes, new_dataset.episodes
            )
            new_dataset.consolidated = False
        else:
            shutil.rmtree(new_dataset.root)
        return new_dataset

    def merge_lerobot_datasets(self, other_dataset: "LeRobotDatasetManager"):
        """
        Merge two datasets.
        """
        assert (
            self.meta.info["codebase_version"]
            == other_dataset.meta.info["codebase_version"]
        ), "Codebase version is not compatible."
        # assert self.meta.info["data_path"] == other_dataset.meta.info["data_path"], "Data path is not compatible."
        # assert self.meta.info["video_path"] == other_dataset.meta.info["video_path"], "Video path is not compatible."
        assert self.meta.info["robot_type"] == other_dataset.meta.info["robot_type"], (
            "Robot type is not compatible."
        )
        assert self.meta.info["fps"] == other_dataset.meta.info["fps"], (
            "FPS is not compatible."
        )
        # print(self.meta.info["features"])
        # print(other_dataset.meta.info["features"])
        # assert self.meta.info["features"] == other_dataset.meta.info["features"], "Features are not compatible."
        if self.meta.info["features"] != other_dataset.meta.info["features"]:
            # Check if other_dataset features are a subset of self.meta features
            other_features = set(other_dataset.meta.info["features"].keys())
            self_features = set(self.meta.info["features"].keys())

            if not other_features.issubset(self_features):
                missing_features = other_features - self_features
                raise ValueError(
                    f"Other dataset contains features not present in current dataset: {missing_features}"
                )

            # Calculate features present in current dataset but missing in other dataset
            missing_in_other = self_features - other_features
            if missing_in_other:
                logging.warning(
                    f"Features present in current dataset but missing in other dataset: {missing_in_other}"
                )

            # If we get here, other_dataset features are a subset, so we can proceed
            logging.warning(
                "Features are not identical but other dataset features are a subset of current dataset features. Proceeding with merge..."
            )

        path1 = other_dataset.root / "depth" / "chunk_000" / "observation_depth_head"
        move_depth_flag = next(path1.glob("*.svo2"), None) is not None
        # breakpoint()
        # Append all the frames other dataset to the current dataset.
        for edx in range(other_dataset.meta.total_episodes):
            # Get source paths
            src_parquet = other_dataset.root / other_dataset.meta.get_data_file_path(
                edx
            )

            # Get destination paths (use current total episodes as offset)
            new_ep_idx = self.meta.total_episodes + edx
            dst_parquet = self.root / self.meta.get_data_file_path(new_ep_idx)

            # Create destination directories if needed
            dst_parquet.parent.mkdir(parents=True, exist_ok=True)

            # Load and update parquet data
            ep_dataset = datasets.Dataset.from_parquet(str(src_parquet))
            ep_dict = ep_dataset.to_dict()

            # Update episode indices to continue from first dataset
            ep_dict["episode_index"] = np.full_like(
                ep_dict["episode_index"], new_ep_idx
            )

            # Save updated parquet file with original features to preserve dtypes
            new_ep_dataset = datasets.Dataset.from_dict(
                ep_dict, features=ep_dataset.features
            )
            write_parquet(new_ep_dataset, dst_parquet)

            # Copy video files if they exist
            for vid_key in self.meta.video_keys:
                if vid_key not in other_dataset.meta.video_keys:
                    continue
                src_video = other_dataset.root / other_dataset.meta.get_video_file_path(
                    edx, vid_key
                )
                dst_video = self.root / self.meta.get_video_file_path(
                    new_ep_idx, vid_key
                )
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_video, dst_video)

            # TODO: this is hardcode for now. need to update the depth path once added depth features in meta.
            # TODO(zhexin): add depth operation if exists.
            if move_depth_flag:
                chunk_index = edx // DEFAULT_CHUNK_SIZE
                source_depth_path = (
                    other_dataset.root
                    / "depth"
                    / f"chunk_{chunk_index:03d}"
                    / "observation_depth_head"
                    / f"episode_{edx:06d}.svo2"
                )
                dst_chunk_index = self.meta.get_episode_chunk(new_ep_idx)
                dst_depth_path = (
                    self.root
                    / "depth"
                    / f"chunk_{dst_chunk_index:03d}"
                    / "observation_depth_head"
                    / f"episode_{new_ep_idx:06d}.svo2"
                )
                dst_depth_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_depth_path, dst_depth_path)

        original_total_episodes = self.meta.total_episodes
        self.meta.info["total_episodes"] = (
            self.meta.total_episodes + other_dataset.meta.total_episodes
        )
        self.meta.info["total_frames"] = (
            self.meta.total_frames + other_dataset.meta.total_frames
        )
        self.meta.info["total_videos"] += other_dataset.meta.info["total_videos"]
        # self.meta.info["episodes"] = self.meta.episodes + other_dataset.meta.episodes
        # print(self.meta.total_frames)
        # self.meta.info["episodes"] = self.meta.episodes + other_dataset.meta.episodes
        other_episodes = other_dataset.meta.episodes.copy()
        for ep in other_episodes:
            ep["episode_index"] = original_total_episodes + ep["episode_index"]
            if missing_in_other:
                ep["missing_features"] = list(
                    missing_in_other
                )  # Convert set to list for JSON serialization

        self.meta.episodes = self.meta.episodes + other_episodes
        self.meta.tasks = self.meta.tasks | other_dataset.meta.tasks

        # Merge skills
        # 1. Update skill_ids set
        self.meta.skill_ids.update(other_dataset.meta.skill_ids)
        # 2. Copy skill YAML files from other dataset to this one
        skills_dir = self.root / SKILLS_PATH
        skills_dir.mkdir(exist_ok=True, parents=True)
        for skill_id in other_dataset.meta.skill_ids:
            src_skill = other_dataset.root / SKILLS_PATH / f"{skill_id}.yaml"
            dst_skill = skills_dir / f"{skill_id}.yaml"
            if not dst_skill.exists() and src_skill.exists():
                shutil.copy2(src_skill, dst_skill)

        # Save updated metadata
        self.meta.save_info()
        # print("Saving tasks")
        # print(self.meta.tasks)
        self.meta.save_tasks()
        self.meta.save_episodes()
        # Reload dataset
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(
            self.meta.episodes, self.episodes
        )

        # Reset consolidated flag since we need to recompute stats
        self.consolidated = False
        return

    def encode_videos_mt(self, method="cv2", max_workers=8) -> List[Dict[str, str]]:
        """
        Encode video in parallel using multithreading
        Args:
            method (str): Encoding method, "cv2" or "ffmpeg"
            max_workers (int): Maximum number of threads
        Returns:
            List[Dict[str, str]]: List of video paths for each episode
        """
        episode_indices = list(range(self.meta.total_episodes))
        pbar = tqdm(total=len(episode_indices), desc="Video encoding")
        video_paths_list = []

        def process_episode(ep_idx):
            try:
                result = self.encode_episode_videos(ep_idx, method)
                return ep_idx, result, None
            except Exception as e:
                return ep_idx, None, str(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_episode, ep_idx): ep_idx
                for ep_idx in episode_indices
            }
            for future in concurrent.futures.as_completed(futures):
                ep_idx, result, error = future.result()
                if error:
                    self.episode_video_encode_failure_list.append(ep_idx)
                    logging.warning(f"Episode {ep_idx} video encoding failed: {error}")
                else:
                    video_paths_list.append(result)
                pbar.update(1)
        pbar.close()
        if self.episode_video_encode_failure_list:
            logging.warning(
                f"Failed to encode videos for {len(self.episode_video_encode_failure_list)} episodes"
            )

        return video_paths_list

    def consolidate_mt(
        self,
        run_compute_stats=True,
        keep_image_files=False,
        ignore_video_stats=True,
        max_workers=8,
        batch_size=32,
        num_workers=8,
    ):
        """
        Consolidate the dataset using multithreading

        Args:
            run_compute_stats (bool): Whether to compute dataset statistics
            keep_image_files (bool): Whether to keep original image files
            ignore_video_stats (bool): Whether to ignore video statistics
            max_workers (int): Maximum number of threads
            batch_size (int): Batch size for computing statistics
            num_workers (int): Number of workers for DataLoader
        """
        logging.info("Start consolidating the dataset (multithreading version)")
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(
            self.meta.episodes, self.episodes
        )
        check_timestamps_sync(
            self.hf_dataset, self.episode_data_index, self.fps, self.tolerance_s
        )
        if len(self.meta.video_keys) > 0:
            logging.info(f"Using {max_workers} threads to encode videos...")
            self.encode_videos_mt(
                method=self.video_encode_method, max_workers=max_workers
            )
            self.meta.write_video_info()
            logging.info("[LeRobotDatasetManager] Video encoding completed")

            if not keep_image_files:
                img_dir = self.root / "images"
                if img_dir.is_dir():
                    logging.info("Deleting original image files...")
                    shutil.rmtree(self.root / "images")
        video_files = list(self.root.rglob("*.mp4"))
        if len(video_files) != self.meta.total_episodes * len(self.meta.video_keys):
            logging.warning(
                f"Video file number mismatch: found {len(video_files)}, expected {self.meta.total_episodes * len(self.meta.video_keys)}"
            )

        parquet_files = list(self.root.rglob("*.parquet"))
        if len(parquet_files) != self.meta.total_episodes:
            logging.warning(
                f"Parquet file number mismatch: found {len(parquet_files)}, expected {self.meta.total_episodes}"
            )

        if run_compute_stats:
            self.stop_image_writer()
            logging.info("Computing stats...")
            # self.meta.stats = calculate_dataset_statistics(
            #     parquet_files, self.meta.video_keys
            # )
            serialized_stats = serialize_dict(self.meta.stats)
            write_json(serialized_stats, self.root / STATS_PATH)
            self.consolidated = True
            logging.info("Statistics calculation completed and saved")
        else:
            logging.warning(
                "Skipping dataset statistics calculation, dataset is not fully consolidated"
            )

        logging.info("Dataset consolidation completed")

        return

    def merge_lerobot_datasets_mt(self, other_dataset, max_workers=8):
        """
        Merge datasets using multithreading

        Args:
            other_dataset: The dataset to merge
            max_workers (int): Maximum number of threads
        """
        assert (
            self.meta.info["codebase_version"]
            == other_dataset.meta.info["codebase_version"]
        ), "Codebase version is not compatible."
        assert self.meta.info["robot_type"] == other_dataset.meta.info["robot_type"], (
            "Robot type is not compatible."
        )
        assert self.meta.info["fps"] == other_dataset.meta.info["fps"], (
            "FPS is not compatible."
        )

        old_new_task_index_mapping = {}
        if self.meta.tasks and other_dataset.meta.tasks:
            other_task_keys = list(other_dataset.meta.tasks.keys())
            for other_task_key in other_task_keys:
                if other_task_key not in self.meta.tasks:
                    self.meta.tasks[other_task_key] = other_dataset.meta.tasks[
                        other_task_key
                    ]
                else:
                    if (
                        self.meta.tasks[other_task_key]
                        != other_dataset.meta.tasks[other_task_key]
                    ):
                        logging.warning(
                            f"Task table mismatch, key {other_task_key}: "
                            f"{self.meta.tasks[other_task_key]} != "
                            f"{other_dataset.meta.tasks[other_task_key]}"
                        )
                        logging.warning(
                            f"Merging the task {other_dataset.meta.tasks[other_task_key]} into the task table, index is {self.meta.info['total_tasks']}."
                        )
                        old_task = other_dataset.meta.tasks[other_task_key]
                        old_new_task_index_mapping[other_task_key] = self.meta.info[
                            "total_tasks"
                        ]
                        del other_dataset.meta.tasks[other_task_key]
                        new_task_index = self.meta.info["total_tasks"]
                        self.meta.tasks[new_task_index] = old_task
                        other_dataset.meta.tasks[new_task_index] = old_task
                        self.meta.info["total_tasks"] += 1

        logging.info(
            f"Using {max_workers} threads to merge {other_dataset.meta.total_episodes} episodes..."
        )
        original_total_episodes = self.meta.total_episodes
        episode_indices = list(range(other_dataset.meta.total_episodes))
        pbar = tqdm(total=len(episode_indices), desc="Merging dataset")

        def copy_episode_data(edx):
            try:
                new_ep_idx = original_total_episodes + edx
                src_parquet = (
                    other_dataset.root / other_dataset.meta.get_data_file_path(edx)
                )
                dst_parquet = self.root / self.meta.get_data_file_path(new_ep_idx)
                dst_parquet.parent.mkdir(parents=True, exist_ok=True)
                ep_dataset = datasets.Dataset.from_parquet(str(src_parquet))
                ep_dict = ep_dataset.to_dict()
                ep_dict["episode_index"] = np.full_like(
                    ep_dict["episode_index"], new_ep_idx
                )
                if old_new_task_index_mapping:
                    old_task_indices = ep_dict["task_index"]
                    new_task_indices = np.array(
                        [
                            old_new_task_index_mapping.get(idx, idx)
                            for idx in old_task_indices
                        ]
                    )
                    ep_dict["task_index"] = new_task_indices
                new_ep_dataset = datasets.Dataset.from_dict(
                    ep_dict, features=ep_dataset.features
                )
                write_parquet(new_ep_dataset, dst_parquet)
                for vid_key in self.meta.video_keys:
                    src_video = (
                        other_dataset.root
                        / other_dataset.meta.get_video_file_path(edx, vid_key)
                    )
                    dst_video = self.root / self.meta.get_video_file_path(
                        new_ep_idx, vid_key
                    )
                    dst_video.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_video, dst_video)

                return edx, None
            except Exception as e:
                return edx, str(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(copy_episode_data, edx): edx for edx in episode_indices
            }
            for future in concurrent.futures.as_completed(futures):
                edx, error = future.result()
                if error:
                    logging.error(f"Error processing episode {edx}: {error}")
                pbar.update(1)

        pbar.close()

        self.meta.info["total_episodes"] = (
            self.meta.total_episodes + other_dataset.meta.total_episodes
        )
        self.meta.info["total_frames"] = (
            self.meta.total_frames + other_dataset.meta.total_frames
        )
        self.meta.info["total_videos"] += other_dataset.meta.info["total_videos"]

        other_episodes = other_dataset.meta.episodes.copy()
        for ep in other_episodes:
            ep["episode_index"] = original_total_episodes + ep["episode_index"]

        self.meta.episodes = self.meta.episodes + other_episodes
        logging.info("Saving updated metadata...")
        self.meta.save_info()
        self.meta.save_tasks()
        self.meta.save_episodes()
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(
            self.meta.episodes, self.episodes
        )
        self.consolidated = False
        logging.info("Dataset merge completed")

        return


    def stop(self) -> None:
        """
        Stop the dataset manager and clean up resources.
        This method should be called when shutting down the dataset manager
        to ensure proper cleanup of background processes and resources.
        """
        # Stop the live upload process if it's running
        if (
            hasattr(self, "_live_upload_process")
            and self._live_upload_process.is_alive()
        ):
            logging.info("Stopping live upload process...")
            # Send a sentinel value to signal the process to stop
            try:
                self.episode_waiting_queue.put(
                    None
                )  # Sentinel value to stop the process
                self._live_upload_process.join()  # wait till all the upload is done

                if self._live_upload_process.is_alive():
                    logging.warning(
                        "Live upload process did not stop gracefully, terminating..."
                    )
                    self._live_upload_process.terminate()
                    self._live_upload_process.join(timeout=3.0)

                    if self._live_upload_process.is_alive():
                        logging.error(
                            "Live upload process could not be terminated, killing..."
                        )
                        self._live_upload_process.kill()
                        self._live_upload_process.join()

                logging.info("Live upload process stopped successfully")
            except Exception as e:
                logging.error(f"Error stopping live upload process: {e}")

        # Stop the image writer if it's running
        if self.image_writer is not None:
            logging.info("Stopping image writer...")
            self.stop_image_writer()

        # Close the episode waiting queue
        if hasattr(self, "episode_waiting_queue"):
            try:
                self.episode_waiting_queue.close()
                self.episode_waiting_queue.join_thread()
            except Exception as e:
                logging.error(f"Error closing episode waiting queue: {e}")

        logging.info("Dataset manager stopped successfully")

    def __del__(self):
        """
        Destructor to ensure cleanup when the object is garbage collected.
        """
        try:
            self.stop()
        except Exception as e:
            logging.error(f"Error in destructor: {e}")

    def __enter__(self):
        """
        Context manager entry point.
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Context manager exit point - ensures proper cleanup.
        """
        self.stop()

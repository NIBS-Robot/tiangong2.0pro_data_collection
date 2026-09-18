'''
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-22 10:46:53
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-18 12:49:35
FilePath: /rndcode/projects/policy_learning/dataset/lerobot_sim_dataset_manager.py
Description: 
1. A data management version for lerobot dataset - used for data collection and data management.
2. This class is not intended for training - training methods are removed.
'''
import logging
from typing import Dict, List
import os
import shutil
import json
import jsonlines
from pathlib import Path
import datasets
import numpy as np
import PIL.Image
import torch
import torch.utils
from datasets import load_dataset
import warnings
from robot_common.dataset.base_dataset import BaseDataset
from robot_common.dataset.dataset_utils.normalize_util import (
    calculate_dataset_statistics,
)
from robot_common.dataset.dataset_utils.image_writer import AsyncImageWriter, write_image
from robot_common.dataset.dataset_utils.utils import (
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
    DEFAULT_DEPTH_PATH,
    DEFAULT_CHUNK_SIZE,
)
from robot_common.dataset.dataset_utils.video_utils import (
    decode_video_frames_torchvision,
    encode_video_frames_cv2,
    encode_video_frames,
    decode_all_video_frames_torchvision,
)
from robot_common.dataset.lerobot_dataset_meta import LeRobotDatasetMetadata
import concurrent.futures
from tqdm import tqdm

CODEBASE_VERSION = "v2.0"
LEROBOT_HOME = Path(os.getenv("LEROBOT_HOME", "~/.cache/huggingface/lerobot")).expanduser()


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
        skill_sequence: List[str] | None = None,
        grounded_skill_path: str | None = None,
        # action_compose: list[str] | None = None
    ):
        super().__init__()
        self.repo_id = repo_id
        # self.root = Path(root) if root else LEROBOT_HOME / repo_id
        self.root = Path(root)

        self.episodes = None
        self.tolerance_s = tolerance_s
        self.video_backend = video_backend if video_backend else "pyav"
        self.local_files_only = local_files_only

        # => Added: debug_sampling to return more information in sampled dict.
        self.debug_sampling = debug_sampling
        
        # Used during data recording. Important to initialize it to enable
        # async image writing; otherwise huge lag will be introduced.
        self.image_writer = None    
        self.episode_buffer = None
        self.root.mkdir(exist_ok=True, parents=True)
        # =====Load metadata=====
        self.meta = LeRobotDatasetMetadata(
            self.repo_id,
            self.root,
            self.local_files_only,
            skill_sequence,
            grounded_skill_path
        )
        # if load_labels is not None:
        #     task_status_labels = self.meta.get_task_labels()
        #     self.episodes = []
        #     for label in load_labels:
        #         self.episodes.extend(task_status_labels[label])
        #     self.episodes.sort()
        # Check version
        check_version_compatibility(self.repo_id, self.meta._version, CODEBASE_VERSION)

        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(self.meta.episodes, self.episodes)
        # Check timestamps
        check_timestamps_sync(self.hf_dataset, self.episode_data_index, self.fps, self.tolerance_s)
        # self.update_dataset_info()
                
        # Available stats implies all videos have been encoded and dataset is iterable
        self.consolidated = self.meta.stats is not None
        self.episode_video_encode_failure_list = []

        # A flag to skip video frame query to save time during stats computation.
        self.skip_video_frame_query = False
        self.video_encode_method = video_encode_method

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        root: str | Path,
        # robot=None,
        robot_type: str | None = None,
        features: dict = None,
        use_videos: bool = False,
        tolerance_s: float = 1e-4,
        image_writer_processes: int = 0,
        image_writer_threads: int = 0,
        video_backend: str | None = None,
        video_encode_method: str = "cv2",
        skill_sequence: List[str] | None = None,
        grounded_skill_path: str | None = None,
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
            skill_sequence=skill_sequence,
            grounded_skill_path=grounded_skill_path,
        )
        # Initialize instance variables.
        obj.repo_id = obj.meta.repo_id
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
        return obj

    def load_hf_dataset(self) -> datasets.Dataset:
        """hf_dataset contains all the observations, states, actions, rewards, etc."""
        if self.episodes is None:
            # Load the entire dataset.
            path = str(self.root / "data")
            hf_dataset = load_dataset("parquet", data_dir=path, split="train")
        else:
            # Load the selected episodes - used to exclude discarded episodes.
            files = [str(self.root / self.meta.get_data_file_path(ep_idx)) for ep_idx in self.episodes]
            hf_dataset = load_dataset("parquet", data_files=files, split="train")

        # TODO(aliberts): hf_dataset.set_format("torch")
        hf_dataset.set_transform(hf_transform_to_torch)  # This already adds ToTensor() to the images
        return hf_dataset

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.meta.fps

    @property
    def num_frames(self) -> int:
        """Number of frames in selected episodes."""
        return len(self.hf_dataset) if self.hf_dataset is not None else self.meta.total_frames

    @property
    def num_episodes(self) -> int:
        """Number of episodes selected."""
        return len(self.episodes) if self.episodes is not None else self.meta.total_episodes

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
                if hasattr(timestamps, 'tolist'):
                    timestamp_list = timestamps.tolist()
                else:
                    timestamp_list = list(timestamps)
                query_timestamps[key] = torch.stack(timestamp_list).tolist()
            else:
                query_timestamps[key] = [current_ts]

        return query_timestamps

    def _query_videos(self, query_timestamps: Dict[str, List[float]], ep_idx: int) -> Dict:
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
        frame_idx = item["frame_index"].item()  # frame index within episode
        query_indices = None
        if not self.skip_video_frame_query:
            if len(self.meta.video_keys) > 0:
                current_ts = item["timestamp"].item()  # timestamp from the dataset.
                query_timestamps = self._get_query_timestamps(current_ts, query_indices)
                video_frames = self._query_videos(query_timestamps, ep_idx)
                item = {**video_frames, **item}
        
        # Process depth map data independently (not stored in parquet)
        depth_keys = [key for key in self.meta.features.keys() if self.meta.features[key].get("dtype") == "depth"]
        if len(depth_keys) > 0:
            for depth_key in depth_keys:
                # Generate depth file path based on episode and frame indices
                depth_npy_path = self._get_depth_file_path(ep_idx, depth_key, frame_idx, file_type="npy")
                
                # Check if zarr file exists (consolidated dataset)
                zarr_path = self._get_depth_file_path(ep_idx, depth_key, file_type="zarr")
                
                if zarr_path.exists():
                    # Load from zarr file
                    depth_data = self._query_depth([str(zarr_path)], frame_index=frame_idx)
                elif depth_npy_path.exists():
                    # Load from individual npy file
                    depth_data = self._query_depth([str(depth_npy_path)])
                else:
                    # Create placeholder if no depth data found
                    shape = self.meta.features[depth_key].get("shape", (224, 224, 1))
                    depth_data = np.zeros(shape, dtype=np.float32)
                    logging.warning(f"No depth data found for episode {ep_idx}, frame {frame_idx}, key {depth_key}")
                
                item[depth_key] = depth_data
        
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
        current_ep_idx = self.meta.total_episodes if episode_index is None else episode_index
        return {
            "size": 0,
            **{key: current_ep_idx if key == "episode_index" else [] for key in self.features},
        }

    def _get_image_file_path(self, episode_index: int, image_key: str, frame_index: int) -> Path:
        # FOR DATA COLLECTION.
        fpath = DEFAULT_IMAGE_PATH.format(
            image_key=image_key, episode_index=episode_index, frame_index=frame_index
        )
        return self.root / fpath

    def _get_depth_file_path(self, episode_index: int, depth_key: str, frame_index: int = None, file_type: str = "npy") -> Path:
        """Get the file path for depth data files.
        
        Args:
            episode_index: Episode index
            depth_key: The depth key (e.g., 'observation_depth')
            frame_index: Frame index within the episode (required for .npy files)
            file_type: File type, either "npy" or "zarr"
            
        Returns:
            Path to the depth file (.npy or .zarr)
        """
        episode_chunk = episode_index // DEFAULT_CHUNK_SIZE
        
        if file_type == "zarr":
            # For zarr files: depth/chunk-XXX/depth_key/episode_XXXXXX.zarr
            fpath = f"depth/chunk-{episode_chunk:03d}/{depth_key}/episode_{episode_index:06d}.zarr"
        elif file_type == "npy":
            # For npy files: depth/chunk-XXX/depth_key/episode_XXXXXX/frame_XXXXXX.npy
            if frame_index is None:
                raise ValueError("frame_index is required for .npy files")
            fpath = DEFAULT_DEPTH_PATH.format(
                episode_chunk=episode_chunk,
                depth_key=depth_key,
                episode_index=episode_index, 
                frame_index=frame_index
            )
        else:
            raise ValueError(f"Unsupported file_type: {file_type}")
            
        return self.root / fpath

    def _save_image(self, image: torch.Tensor | np.ndarray | PIL.Image.Image, fpath: Path) -> None:
        # FOR DATA COLLECTION.
        if self.image_writer is None:
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()
            write_image(image, fpath)
        else:
            self.image_writer.save_image(image=image, fpath=fpath)

    def update_dataset_info(self) -> None:
        # TODO: after loading a dataset, check if the dataset is consistent with the mata info.
        loaded_frames = len(self.hf_dataset)
        if loaded_frames != self.meta.total_frames:
            raise ValueError(f"Loaded frames {loaded_frames} do not match the total frames {self.meta.total_frames} in the metadata.")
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
        timestamp = frame.pop("timestamp") if "timestamp" in frame else frame_index / self.fps
        self.episode_buffer["frame_index"].append(frame_index)
        self.episode_buffer["timestamp"].append(timestamp)

        for key in frame:
            
            if key not in self.features and "index" not in key and "id" not in key:
                raise ValueError(key)

            if key not in self.features and ("index" in key or "id" in key):
                warnings.warn(f"Skipping {key} as it is not a feature.")
                continue

            if self.features[key]["dtype"] not in ["image", "video", "depth", "pointcloud"]:  # Handle regular features
                # Low dimensional features are saved as numpy arrays in memory.
                item = frame[key].numpy() if isinstance(frame[key], torch.Tensor) else frame[key]
                self.episode_buffer[key].append(item)
            elif self.features[key]["dtype"] in ["image", "video"]:  # Handle images and videos
                # images and videos are saved as file paths in the episode buffer.
                img_path = self._get_image_file_path(
                    episode_index=self.episode_buffer["episode_index"], image_key=key, frame_index=frame_index
                )
                if frame_index == 0:
                    img_path.parent.mkdir(parents=True, exist_ok=True)
                self._save_image(frame[key], img_path)
                self.episode_buffer[key].append(str(img_path))
            elif self.features[key]["dtype"] == "depth":  # Handle depth maps
                # Use the new depth file path structure
                depth_npy_path = self._get_depth_file_path(
                    episode_index=self.episode_buffer["episode_index"], 
                    depth_key=key,
                    frame_index=frame_index
                )
                
                if frame_index == 0:
                    depth_npy_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Get depth data
                depth_data = frame[key].numpy() if isinstance(frame[key], torch.Tensor) else frame[key]
                
                # Save raw depth data as NPY
                np.save(str(depth_npy_path), depth_data)
                
                # Store the NPY file path in the episode buffer
                self.episode_buffer[key].append(str(depth_npy_path))
            elif self.features[key]["dtype"] == "pointcloud":  # Handle point cloud data
                # TODO: Implement point cloud data saving
                raise NotImplementedError(f"Pointcloud features are not supported for now.")
        self.episode_buffer["size"] += 1

    def save_episode(
        self,
        task: str,
        encode_videos: bool = True,
        episode_data: dict | None = None,
        additional_metadata: dict = {},
        env_metadata: dict | None = None,
    ) -> None:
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
        if episode_index != self.meta.total_episodes:  # checks if this is the ${totoal_episodes + 1} episode to be saved.
            # TODO(aliberts): Add option to use existing episode_index
            raise NotImplementedError(
                "You might have manually provided the episode_buffer with an episode_index that doesn't "
                "match the total number of episodes in the dataset. This is not supported for now."
            )
        # No frames in the episode buffer.
        if episode_length == 0:
            # We shouldn't raise an error here - common case when episode aborted.
            logging.warning(
                "You must add one or several frames with `add_frame` before calling `add_episode`."
            )
            return False
        # Get the task index for the current episode.
        task_index = self.meta.get_task_index(task)
        env_index = self.meta.get_env_index(env_metadata)

        # Check if the episode buffer has all the features.
        if not set(episode_buffer.keys()) == set(self.features):
            raise ValueError()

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
            elif ft["dtype"] == "pointcloud":  # TODO(pointcloud): handle pointcloud feature.
                continue
            elif ft["dtype"] == "depth":  # Handle depth feature like video type for encoding
                continue
            elif ft["dtype"] == "string":
                # Handle string features - convert list of strings to numpy array
                episode_buffer[key] = np.array(episode_buffer[key], dtype=object)
            elif len(ft["shape"]) == 1 and ft["shape"][0] == 1:
                episode_buffer[key] = np.array(episode_buffer[key], dtype=ft["dtype"])
            elif len(ft["shape"]) == 1 and ft["shape"][0] > 1:
                episode_buffer[key] = np.stack(episode_buffer[key])
            elif len(ft["shape"]) > 1:  # Handle multi-dimensional arrays like camera matrices
                episode_buffer[key] = np.stack(episode_buffer[key])
            else:
                raise ValueError(f"Unsupported feature type: {key} with shape {ft['shape']}")
        #print(episode_buffer["skill_id"])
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
            env_metadata=env_metadata
        )
        
        # Add depth keys to video keys for encoding
        video_keys = self.meta.video_keys.copy()
        depth_keys = [key for key in self.features.keys() if self.features[key].get("dtype") == "depth"]
        
        # Encode the videos for the current episode.
        if encode_videos and (len(video_keys) > 0 or len(depth_keys) > 0):
            # Normally not recommended to call this function here.
            video_paths = self.encode_episode_videos(
                episode_index,
                method=self.video_encode_method
            )
            for key in video_keys:
                episode_buffer[key] = video_paths[key]
            
            # Also encode depth keys as videos
            for key in depth_keys:
                # Update the meta.video_keys to include depth keys
                if key not in self.meta.video_keys:
                    self.meta.video_keys.append(key)
                
                if key in video_paths:
                    episode_buffer[key] = video_paths[key]
                
        del self.episode_buffer  # TODO: Is this needed to free up memory usage?
        # TODO: A better way is to free up the low-dim features in the dataset, not only the episode buffer.
        if not episode_data:  # Reset the buffer
            self.episode_buffer = self.create_episode_buffer()
        # Reset the consolidated flag - need to consolidate (includes stats computation and video encoding).
        self.consolidated = False
        return True

    def _save_episode_table(self, episode_buffer: dict, episode_index: int) -> None:
        # Save all the features to parquet file.
        # Exclude depth keys from being saved to parquet
        depth_keys = [key for key in self.features.keys() if self.features[key].get("dtype") == "depth"]
        
        # Create episode_dict excluding depth keys
        episode_dict = {}
        for key in self.hf_features:
            if key not in depth_keys:
                episode_dict[key] = episode_buffer[key]
        
        ep_dataset = datasets.Dataset.from_dict(episode_dict, features=self.hf_features, split="train")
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

    def encode_videos(self, method="cv2", save_depth_images=False) -> None:
        """
        Use ffmpeg to convert frames stored as jpg into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """
        for ep_idx in range(self.meta.total_episodes):
            self.encode_episode_videos(ep_idx, method=method, save_depth_images=save_depth_images)

    def encode_depth(
        self,
        frame_num_per_zarr: int = 100,
        target_size: tuple[int, int] = (224, 224),
        dtype: str = "float32",
        keep_depth_files: bool = False
    ):
        """
        Encode all depth maps into zarr files
        
        Args:
            frame_num_per_zarr: Number of frames per zarr file
            target_size: Target size
            dtype: Data type
            keep_depth_files: Whether to keep original .npy depth files after encoding
        """
        # Check if there are depth keys
        depth_keys = [key for key in self.meta.features.keys() if self.meta.features[key].get("dtype") == "depth"]
        if not depth_keys:
            logging.info("No depth keys found in dataset")
            return
        
        # Ensure depth directory exists (changing from depth_zarr to depth)
        depth_dir = self.root / "depth"
        depth_dir.mkdir(parents=True, exist_ok=True)
        
        # Process depth maps for each episode
        for ep_idx in range(self.meta.total_episodes):
            logging.info(f"Encoding depth for episode {ep_idx}")
            self.encode_episode_depth(ep_idx, frame_num_per_zarr, target_size, dtype, keep_depth_files)
        
        logging.info(f"Finished encoding depth for all episodes")
        
        return

    def encode_episode_depth(
        self,
        episode_index: int,
        frame_num_per_zarr: int = 100,
        target_size: tuple[int, int] = (224, 224),
        dtype: str = "float32",
        keep_depth_files: bool = False
    ):
        """
        Encode depth images into zarr files
        
        Args:
            episode_index: Episode index to process
            frame_num_per_zarr: Number of frames per zarr file
            target_size: Target size
            dtype: Data type
            keep_depth_files: Whether to keep original depth files after encoding
        """
        import zarr
        from numcodecs import Blosc

        # Check if there are depth keys
        depth_keys = [key for key in self.meta.features.keys() if self.meta.features[key].get("dtype") == "depth"]
        if not depth_keys:
            logging.warning(f"No depth keys found in dataset")
            return
        
        # Get episode information from meta instead of loading parquet
        if episode_index >= len(self.meta.episodes):
            logging.warning(f"Episode index {episode_index} is out of range (max: {len(self.meta.episodes)-1})")
            return
            
        episode_info = self.meta.episodes[episode_index]
        num_frames = episode_info["length"]
        
        if num_frames == 0:
            logging.warning(f"No frames found for episode {episode_index}")
            return
        
        # Process each depth key
        for depth_key in depth_keys:

            # Generate depth file paths using _get_depth_file_path
            depth_paths = []
            for frame_idx in range(num_frames):
                depth_path = self._get_depth_file_path(episode_index, depth_key, frame_idx)
                depth_paths.append(str(depth_path))
            
            # Use _get_depth_file_path to generate zarr file path
            depth_zarr_path = self._get_depth_file_path(episode_index, depth_key, file_type="zarr")
            
            # Ensure parent directory exists
            depth_zarr_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Load depth data using our robust method
            depths = self._query_depth(depth_paths)
            
            # Create compression object
            compressor = Blosc(cname='zstd', clevel=3)
            
            # Create zarr array
            z = zarr.open(
                str(depth_zarr_path), 
                mode='w', 
                shape=depths.shape, 
                chunks=(frame_num_per_zarr,) + depths.shape[1:],
                dtype=dtype,
                compressor=compressor
            )
            
            # Write data
            z[:] = depths.astype(dtype)
            
            # Delete original depth files if not keeping them
            if not keep_depth_files:
                # Get the episode directory path
                episode_dir = self._get_depth_file_path(episode_index, depth_key, 0).parent
                
                if episode_dir.exists():
                    try:
                        # Remove the entire episode directory since it only contains .npy files
                        import shutil
                        shutil.rmtree(episode_dir)
                    except Exception as e:
                        logging.warning(f"[WARNING] Failed to delete episode directory {episode_dir}: {e}")
                else:
                    logging.warning(f"[WARNING] Episode directory not found: {episode_dir}")
            
            # logging.info(f"Encoded depth for episode {episode_index}, key {depth_key} to {depth_zarr_path}")
        
        return

    def _convert_depth_npy_to_images(self, episode_index: int, depth_key: str, output_dir: Path) -> None:
        """Convert depth .npy files to images for video encoding.
        
        Args:
            episode_index: Episode index
            depth_key: Depth key name
            output_dir: Output directory for depth images
        """
        # Get episode length from metadata
        episode_info = self.meta.episodes[episode_index]
        num_frames = episode_info["length"]
        
        for frame_idx in range(num_frames):
            # Get depth .npy file path
            depth_npy_path = self._get_depth_file_path(episode_index, depth_key, frame_idx)
            
            # Load depth data
            if depth_npy_path.exists():
                depth_data = np.load(str(depth_npy_path))
                
                # Normalize depth data for visualization (scale to 0-255)
                min_val = np.min(depth_data)
                max_val = np.max(depth_data)
                
                # Prevent division by zero
                if max_val > min_val:
                    normalized_depth = ((depth_data - min_val) / (max_val - min_val) * 255).astype(np.uint8)
                else:
                    normalized_depth = np.zeros_like(depth_data, dtype=np.uint8)
                
                # Create output image path
                img_path = output_dir / f"frame_{frame_idx:06d}.jpg"
                
                # Save as grayscale image
                import cv2
                if len(normalized_depth.shape) == 3 and normalized_depth.shape[-1] == 1:
                    normalized_depth = normalized_depth.squeeze(-1)
                
                cv2.imwrite(str(img_path), normalized_depth)
            else:
                logging.warning(f"Depth file not found: {depth_npy_path}")

    def encode_episode_videos(self, episode_index: int, method="cv2", save_depth_images=False) -> dict:
        """
        Use ffmpeg to convert frames stored as jpg into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """
        # import time # TODO: remove this
        video_paths = {}
        
        # Include all video keys and depth keys
        keys_to_encode = self.meta.video_keys.copy()
        depth_keys = [key for key in self.meta.features.keys() if self.meta.features[key].get("dtype") == "depth"]
        keys_to_encode.extend(depth_keys)
        
        for key in keys_to_encode:
            video_path = self.root / self.meta.get_video_file_path(episode_index, key)
            video_paths[key] = str(video_path)
            if video_path.is_file():
                # Skip if video is already encoded. Could be the case when resuming data recording.
                continue
            
            # Determine source directory based on key type
            if key in depth_keys:
                # For depth keys, we need to create images from .npy files first if save_depth_images is True
                if save_depth_images:
                    depth_img_dir = self._get_image_file_path(
                        episode_index=episode_index, image_key=f"{key}_image", frame_index=0
                    ).parent
                    depth_img_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Convert .npy files to images for video encoding
                    self._convert_depth_npy_to_images(episode_index, key, depth_img_dir)
                    img_dir = depth_img_dir
                else:
                    # Skip depth video encoding if save_depth_images is False
                    continue
            else:
                # For regular video keys, use the image directory
                img_dir = self._get_image_file_path(
                    episode_index=episode_index, image_key=key, frame_index=0
                ).parent
            
            if method == "cv2":
                episode_save_status = encode_video_frames_cv2(img_dir, video_path, self.fps, overwrite=True)
            elif method == "ffmpeg":
                episode_save_status = encode_video_frames(img_dir, video_path, self.fps, overwrite=True)
            else:
                raise ValueError(f"Invalid method: {method}")
            if not episode_save_status:
                self.episode_video_encode_failure_list.append(episode_index)
                print(f"[LeRobotDataset] Episode {episode_index} video encoding failed.")
        return video_paths

    def consolidate(
        self,
        run_compute_stats: bool = True,
        keep_image_files: bool = False,
        encode_depth_files: bool = True,
        keep_depth_files: bool = False,
        save_depth_images: bool = False,
        save_depth_videos: bool = False,
        **kwargs,
    ) -> None:
        """
        Consolidate the dataset by loading the hf_dataset,
        checking the timestamps, encoding videos,
        and removing image files if requested.
        
        Args:
            run_compute_stats (bool): Whether to compute dataset statistics
            keep_image_files (bool): Whether to keep original image files after encoding to videos
            encode_depth_files (bool): Whether to encode depth data to zarr format
            keep_depth_files (bool): Whether to keep original depth .npy files after encoding to zarr
            save_depth_images (bool): Whether to save depth visualization images
            save_depth_videos (bool): Whether to save depth videos
        """
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(self.meta.episodes, self.episodes)
        check_timestamps_sync(self.hf_dataset, self.episode_data_index, self.fps, self.tolerance_s)

        # Get depth keys that should be treated as videos
        depth_keys = [key for key in self.meta.features.keys() if self.meta.features[key].get("dtype") == "depth"]
        
        # Add depth keys to video_keys only if we want to save depth videos
        if save_depth_videos:
            for key in depth_keys:
                if key not in self.meta.video_keys:
                    self.meta.video_keys.append(key)
                    logging.info(f"Added depth key {key} to video_keys for encoding")

        if len(self.meta.video_keys) > 0:
            # Convert images to videos if the type is video.
            self.encode_videos(method=self.video_encode_method, save_depth_images=save_depth_images)
            self.meta.write_video_info()
            logging.info("[LeRobotDatasetManager] Videos encoded.")
            if not keep_image_files:
                # This is moved here as video must be used and
                # exist before removing the image files.
                img_dir = self.root / "images"
                if img_dir.is_dir():
                    shutil.rmtree(self.root / "images")
                logging.info("[LeRobotDatasetManager] Images removed after encoding videos.")
            
        # Detect and encode depth data
        if len(depth_keys) > 0 and encode_depth_files:
            logging.info("[LeRobotDatasetManager] Encoding depth data...")
            self.encode_depth(frame_num_per_zarr=100, keep_depth_files=keep_depth_files)
            logging.info("[LeRobotDatasetManager] Depth data encoded.")
            
        # Check if number of video files are consistent with the meta.
        # Allow for some flexibility with depth videos that may have been recently added
        video_files = list(self.root.rglob("*.mp4"))
        expected_video_count = self.meta.total_episodes * len(self.meta.video_keys)
        actual_video_count = len(video_files)
        
        # Use a more relaxed check instead of strict assertion
        if actual_video_count < expected_video_count:
            logging.warning(f"Found {actual_video_count} video files, expected {expected_video_count}. "
                           f"Some videos may still be in the process of being created.")
        else:
            logging.info(f"Video files count matches expected: {actual_video_count}")
        
        # Check if the number of parquet files are consistent with the meta.
        parquet_files = list(self.root.rglob("*.parquet"))
        assert len(parquet_files) == self.meta.total_episodes
        
        # Run stats computation if requested.
        if run_compute_stats:
            self.stop_image_writer()
            self.meta.stats = calculate_dataset_statistics(
                parquet_files, self.meta.video_keys
            )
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
                data_path = self.root / self.meta.get_data_file_path(ep_index=info_episode_index)
                if not data_path.is_file():
                    raise FileNotFoundError(f"Data file not found: {data_path}")
                data_frames = datasets.Dataset.from_parquet(str(data_path))
                if len(data_frames) != info_episode_frames:
                    warnings.warn(f"Episode {info_episode_index} has {len(data_frames)} frames, but episode info has {info_episode_frames} frames.")
                for key in self.meta.video_keys:
                    video_path = self.root / self.meta.get_video_file_path(ep_index=info_episode_index, vid_key=key)
                    if not video_path.is_file():
                        raise FileNotFoundError(f"Video file not found: {video_path}")
                    # Get video frame count
                    video_frames = decode_all_video_frames_torchvision(video_path).shape[0]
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
        save_parquet: bool = True
    ):
        """
        TODO: This is not tested! 
        Add a field the whole hf_dataset.
        """
        assert field_data.shape[0] == self.meta.total_frames, \
            "field_data must have the same number of rows as the total number of frames in the dataset"
        # TODO: Test if this is correct.
        self.hf_dataset[field_name] = field_data
        if save_parquet:
            for ep_idx in range(self.meta.total_episodes):
                # TODO: Test if this is correct.
                self.add_field_to_episode_parquet(
                    episode_index=ep_idx,
                    field_name=field_name,
                    field_data=field_data,
                    field_meta=field_meta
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
        ep_dict[field_name] = field_data        # Now create the dataset
        new_ep_dataset = datasets.Dataset.from_dict(ep_dict, features=ep_dataset.features)
        write_parquet(new_ep_dataset, ep_data_path)
        # if field_name not in self.meta.features:
        #     assert field_meta is not None, \
        #         "field_meta must be provided if field_name is not in meta.features"
        #     self.meta.features[field_name] = field_meta
        #     self.meta.save_info()
        return

    def backup_dataset(self):
        """Create a backup of the dataset"""
        #timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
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
        new_dataset.meta.info['total_tasks'] = self.meta.info['total_tasks']
        
        new_ep_idx = 0
        new_total_videos = 0
        new_total_frames = 0
        for edx in index:
            # Get source paths
            src_parquet = self.root / self.meta.get_data_file_path(edx)
            
            # Get destination paths (use current total episodes as offset)
            dst_parquet = new_dataset.root / new_dataset.meta.get_data_file_path(new_ep_idx)
            
            # Create destination directories if needed
            dst_parquet.parent.mkdir(parents=True, exist_ok=True)
            
            # Load and update parquet data
            ep_dataset = datasets.Dataset.from_parquet(str(src_parquet))
            ep_dict = ep_dataset.to_dict()
            
            # Update episode indices to continue from first dataset
            ep_dict['episode_index'] = np.full_like(ep_dict['episode_index'], new_ep_idx)
            
            # Save updated parquet file
            new_ep_dataset = datasets.Dataset.from_dict(ep_dict)
            write_parquet(new_ep_dataset, dst_parquet)
            new_total_frames += self.meta.episodes[edx]["length"]
            # Copy video files if they exist
            for vid_key in self.meta.video_keys:
                src_video = self.root / self.meta.get_video_file_path(edx, vid_key)
                dst_video = new_dataset.root / new_dataset.meta.get_video_file_path(new_ep_idx, vid_key)
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_video, dst_video)
                new_total_videos += 1
            new_ep_idx += 1
        #original_total_episodes = self.meta.total_episodes
        new_dataset.meta.info["total_episodes"] = len(index)
        new_dataset.meta.info["total_frames"] = new_total_frames
        new_dataset.meta.info["total_videos"] = new_total_videos

        # Copy selected episodes with updated indices
        new_dataset.meta.episodes = []
        for new_idx, old_idx in enumerate(index):
            episode = self.meta.episodes[old_idx].copy()  # Create a copy of the episode dict
            episode['episode_index'] = new_idx  # Update the episode index to match new dataset
            new_dataset.meta.episodes.append(episode)
        
        # Save updated metadata
        if saved:
            print("saving info")
            new_dataset.meta.save_info()
            new_dataset.meta.save_tasks()  
            new_dataset.meta.save_episodes()
            
            # Reload dataset after saving
            new_dataset.hf_dataset = new_dataset.load_hf_dataset()
            new_dataset.episode_data_index = get_episode_global_index(new_dataset.meta.episodes, new_dataset.episodes)
            new_dataset.consolidated = False
        else:
            shutil.rmtree(new_dataset.root)
        return new_dataset

    def merge_lerobot_datasets(
        self,
        other_dataset: "LeRobotDatasetManager"
    ):
        """
        Merge two datasets.
        """
        # Backup both datasets.
        # try:
        #     self.backup_dataset()
        # except Exception as e:
        #     logging.warning(f"Failed to backup dataset: {e}")
        # Check the meta.info's compatibility.other_dataset
        assert self.meta.info["codebase_version"] == other_dataset.meta.info["codebase_version"], "Codebase version is not compatible."
        #assert self.meta.info["data_path"] == other_dataset.meta.info["data_path"], "Data path is not compatible."
        #assert self.meta.info["video_path"] == other_dataset.meta.info["video_path"], "Video path is not compatible."
        assert self.meta.info["robot_type"] == other_dataset.meta.info["robot_type"], "Robot type is not compatible."
        assert self.meta.info["fps"] == other_dataset.meta.info["fps"], "FPS is not compatible."
        #print(self.meta.info["features"])
        #print(other_dataset.meta.info["features"])
        #assert self.meta.info["features"] == other_dataset.meta.info["features"], "Features are not compatible."
        # Merge the meta.info, meta.episodes.

        raise NotImplementedError("Merge datasets for skill sequence is not implemented yet.")
        ## TODO: merge total_tasks based on task_name and task_index
        ## TODO: Add task_to_task_index and merge on it

        # Check task table in meta.task. if consists of different tasks,
        # Append the new task to the task table; the task_index for the frames comming
        # from the other dataset is the current total_tasks.
        # print(self.meta.tasks)
        # print(other_dataset.meta.tasks)
        #print(self.meta.subtasks)
        #print(other_dataset.meta.subtasks)
        old_new_task_index_mapping = dict()
        old_new_subtask_index_mapping = dict()  # Initialize as empty dict
        #print("merging task table")
        if self.meta.tasks and other_dataset.meta.tasks:  # if both datasets have task table
            for other_task_name in other_dataset.meta.task_to_task_index:
                print(f"merging task: {other_task_name}")
                if other_task_name not in self.meta.task_to_task_index:  # if the task is not in the current dataset
                    ### Add the task to the current dataset
                    old_task_index = other_dataset.meta.task_to_task_index[other_task_name]
                    self.meta.task_to_task_index[other_task_name] = self.meta.info['total_tasks']
                    self.meta.tasks[self.meta.info['total_tasks']] = other_task_name
                    old_new_task_index_mapping[old_task_index] = self.meta.info['total_tasks']
                    self.meta.info['total_tasks'] += 1
                    #print(f"added task: {other_task_name} to {self.meta.info['total_tasks']}")
                    ### Add the subtasks to the current dataset
                    old_task_subtasks = other_dataset.meta.subtasks[old_task_index]
                    old_new_subtask_index_mapping[old_task_index] = {}
                    #print(old_new_task_index_mapping)
                    for old_subtask_key, subtask_name in old_task_subtasks.items():
                        self.meta.subtasks[old_new_task_index_mapping[old_task_index]] = {}
                        self.meta.subtasks[old_new_task_index_mapping[old_task_index]][old_subtask_key] = subtask_name
                        #print(f"adding subtask: {subtask_name} to {old_new_task_index_mapping[old_task_index]}")
                        old_new_subtask_index_mapping[old_task_index][old_subtask_key] = (old_new_task_index_mapping[old_task_index], old_subtask_key)
                        #print(f"added subtask: {subtask_name} to {old_new_task_index_mapping[old_task_index]}")
                        self.meta.subtask_to_subtask_index[subtask_name] = {
                            'task_index': old_new_task_index_mapping[old_task_index],
                            'subtask_index': old_subtask_key
                        }
                    #print(f"added subtasks: {old_task_subtasks} to {old_new_task_index_mapping[old_task_index]}")
                else:
                    # Task exists in current dataset, need to merge subtasks
                    old_task_index = other_dataset.meta.task_to_task_index[other_task_name]
                    current_task_index = self.meta.task_to_task_index[other_task_name]
                    old_new_task_index_mapping[old_task_index] = current_task_index
                    old_new_subtask_index_mapping[old_task_index] = {}

                    # Get existing subtasks in current dataset
                    current_subtasks = self.meta.subtasks[current_task_index]
                    existing_subtask_names = set(current_subtasks.values())
                    
                    # Find next available subtask key (assuming keys are strings of integers)
                    next_subtask_key = self.meta.get_subtasks_num(current_task_index)

                    # Iterate through other dataset's subtasks
                    for old_subtask_key, subtask_name in other_dataset.meta.subtasks[old_task_index].items():
                        if subtask_name not in existing_subtask_names:
                            # Add new subtask
                            self.meta.subtasks[current_task_index][next_subtask_key] = subtask_name
                            old_new_subtask_index_mapping[old_task_index][old_subtask_key] = (current_task_index, next_subtask_key)
                            self.meta.subtask_to_subtask_index[subtask_name] = {
                                'task_index': current_task_index,
                                'subtask_index': next_subtask_key
                            }
                            next_subtask_key = int(next_subtask_key) + 1
                        else:
                            # Subtask already exists
                            old_new_subtask_index_mapping[old_task_index][old_subtask_key] = (current_task_index, self.meta.subtask_to_subtask_index[subtask_name]['subtask_index'])

        print(old_new_task_index_mapping)
        print(old_new_subtask_index_mapping)
        #assert False
        # Append all the frames other dataset to the current dataset.
        for edx in range(other_dataset.meta.total_episodes):
            # Get source paths
            src_parquet = other_dataset.root / other_dataset.meta.get_data_file_path(edx)
            
            # Get destination paths (use current total episodes as offset)
            new_ep_idx = self.meta.total_episodes + edx
            dst_parquet = self.root / self.meta.get_data_file_path(new_ep_idx)
            
            # Create destination directories if needed
            dst_parquet.parent.mkdir(parents=True, exist_ok=True)
            
            # Load and update parquet data
            ep_dataset = datasets.Dataset.from_parquet(str(src_parquet))
            ep_dict = ep_dataset.to_dict()
            
            # Update episode indices to continue from first dataset
            ep_dict['episode_index'] = np.full_like(ep_dict['episode_index'], new_ep_idx)
            
            # Update task indices and subtask indices if there were any mappings
            if old_new_task_index_mapping:
                # Get original task indices array
                old_task_indices = ep_dict['task_index']
                num_frames = len(old_task_indices)
                
                # Map task indices
                new_task_indices = []
                for idx in old_task_indices:
                    idx = int(idx)  # Ensure integer type
                    new_idx = old_new_task_index_mapping.get(idx, idx)
                    new_task_indices.append(int(new_idx))
                ep_dict['task_index'] = new_task_indices

                # Update subtask indices if they exist in the dataset
                if 'subtask_index' in ep_dict:
                    old_subtask_indices = ep_dict['subtask_index']
                    new_subtask_indices = []
                    
                    # For each frame in the episode
                    for frame_idx in range(num_frames):
                        old_task_idx = int(old_task_indices[frame_idx])
                        old_subtask_idx = int(old_subtask_indices[frame_idx][0])
                        
                        # Get the new task and subtask indices from our mapping
                        if old_task_idx in old_new_subtask_index_mapping and str(old_subtask_idx) in old_new_subtask_index_mapping[old_task_idx]:
                            _, new_subtask_idx = old_new_subtask_index_mapping[old_task_idx][str(old_subtask_idx)]
                            #print(new_subtask_idx)
                            new_subtask_indices.append([int(new_subtask_idx)])
                        else:
                            # If no mapping exists, keep the old index
                            new_subtask_indices.append([int(old_subtask_idx)])
                    
                    ep_dict['subtask_index'] = new_subtask_indices

            # Save updated parquet file with original features to preserve dtypes
            new_ep_dataset = datasets.Dataset.from_dict(ep_dict, features=ep_dataset.features)
            write_parquet(new_ep_dataset, dst_parquet)
            
            # Copy video files if they exist
            for vid_key in self.meta.video_keys:
                src_video = other_dataset.root / other_dataset.meta.get_video_file_path(edx, vid_key)
                dst_video = self.root / self.meta.get_video_file_path(new_ep_idx, vid_key)
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_video, dst_video)
        original_total_episodes = self.meta.total_episodes
        self.meta.info["total_episodes"] = self.meta.total_episodes + other_dataset.meta.total_episodes
        self.meta.info["total_frames"] = self.meta.total_frames + other_dataset.meta.total_frames
        self.meta.info["total_videos"] += other_dataset.meta.info["total_videos"]
        #self.meta.info["episodes"] = self.meta.episodes + other_dataset.meta.episodes
        #print(self.meta.total_frames)
        #self.meta.info["episodes"] = self.meta.episodes + other_dataset.meta.episodes
        other_episodes = other_dataset.meta.episodes.copy()
        for ep in other_episodes:
            ep['episode_index'] = original_total_episodes + ep['episode_index']

        self.meta.episodes = self.meta.episodes + other_episodes
        
        # Save updated metadata
        self.meta.save_info()
        # print("Saving tasks")
        # print(self.meta.tasks)
        self.meta.save_tasks() 
        self.meta.save_episodes()
        # Reload dataset
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(self.meta.episodes, self.episodes)

        # Reset consolidated flag since we need to recompute stats
        self.consolidated = False
        return

    def encode_videos_mt(self, method="cv2", max_workers=8, save_depth_images=False) -> None:
        """
        Encode video in parallel using multithreading
        Args:
            method (str): Encoding method, "cv2" or "ffmpeg"
            max_workers (int): Maximum number of threads
            save_depth_images (bool): Whether to save depth visualization images
        """
        episode_indices = list(range(self.meta.total_episodes))
        pbar = tqdm(total=len(episode_indices), desc="Video encoding")
        video_paths_list = []

        def process_episode(ep_idx):
            try:
                result = self.encode_episode_videos(ep_idx, method, save_depth_images=save_depth_images)
                return ep_idx, result, None
            except Exception as e:
                return ep_idx, None, str(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_episode, ep_idx): ep_idx for ep_idx in episode_indices}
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
            logging.warning(f"Failed to encode videos for {len(self.episode_video_encode_failure_list)} episodes")

        return video_paths_list


    def consolidate_mt(
        self, 
        run_compute_stats=True, 
        keep_image_files=False,
        ignore_video_stats=True, 
        max_workers=8, 
        batch_size=32, 
        num_workers=8,
        encode_depth_files=True, 
        keep_depth_files=False,
        save_depth_images=False,
        save_depth_videos=False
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
            encode_depth_files (bool): Whether to encode depth files
            keep_depth_files (bool): Whether to keep original depth .npy files
            save_depth_images (bool): Whether to save depth visualization images
            save_depth_videos (bool): Whether to save depth videos
        """
        logging.info("Start consolidating the dataset (multithreading version)")
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(self.meta.episodes, self.episodes)
        check_timestamps_sync(self.hf_dataset, self.episode_data_index, self.fps, self.tolerance_s)
        
        # Get depth keys that should be treated as videos
        depth_keys = [key for key in self.meta.features.keys() if self.meta.features[key].get("dtype") == "depth"]
        
        # Add depth keys to video_keys only if we want to save depth videos
        if save_depth_videos:
            for key in depth_keys:
                if key not in self.meta.video_keys:
                    self.meta.video_keys.append(key)
                    logging.info(f"Added depth key {key} to video_keys for encoding")
        
        if len(self.meta.video_keys) > 0:
            logging.info(f"Using {max_workers} threads to encode videos...")
            self.encode_videos_mt(method=self.video_encode_method, max_workers=max_workers, save_depth_images=save_depth_images)
            self.meta.write_video_info()
            logging.info("[LeRobotDatasetManager] Video encoding completed")

            if not keep_image_files:
                img_dir = self.root / "images"
                if img_dir.is_dir():
                    logging.info("Deleting original image files...")
                    shutil.rmtree(self.root / "images")
                
        # Process depth data with multithreading
        if len(depth_keys) > 0 and encode_depth_files:
            logging.info(f"Using {max_workers} threads to encode depth data...")
            self.encode_depth_mt(max_workers=max_workers, keep_depth_files=keep_depth_files)
            logging.info("[LeRobotDatasetManager] Depth encoding completed")
        
        # Allow for some flexibility with depth videos that may have been recently added
        video_files = list(self.root.rglob("*.mp4"))
        expected_video_count = self.meta.total_episodes * len(self.meta.video_keys)
        actual_video_count = len(video_files)
        
        # Use a more relaxed check instead of strict assertion
        if actual_video_count < expected_video_count:
            logging.warning(f"Found {actual_video_count} video files, expected {expected_video_count}. "
                          f"Some videos may still be in the process of being created.")
        else:
            logging.info(f"Video files count matches expected: {actual_video_count}")

        parquet_files = list(self.root.rglob("*.parquet"))
        if len(parquet_files) != self.meta.total_episodes:
            logging.warning(f"Parquet file number mismatch: found {len(parquet_files)}, expected {self.meta.total_episodes}")

        if run_compute_stats:
            self.stop_image_writer()
            logging.info("Computing stats...")
            self.meta.stats = calculate_dataset_statistics(
                parquet_files, self.meta.video_keys
            )
            serialized_stats = serialize_dict(self.meta.stats)
            write_json(serialized_stats, self.root / STATS_PATH)
            self.consolidated = True
            logging.info("Statistics calculation completed and saved")
        else:
            logging.warning("Skipping dataset statistics calculation, dataset is not fully consolidated")

        logging.info("Dataset consolidation completed")

        return


    def merge_lerobot_datasets_mt(self, other_dataset, max_workers=8):
        """
        Merge datasets using multithreading

        Args:
            other_dataset: The dataset to merge
            max_workers (int): Maximum number of threads
        """
        assert self.meta.info["codebase_version"] == other_dataset.meta.info["codebase_version"], "Codebase version is not compatible."
        assert self.meta.info["robot_type"] == other_dataset.meta.info["robot_type"], "Robot type is not compatible."
        assert self.meta.info["fps"] == other_dataset.meta.info["fps"], "FPS is not compatible."

        old_new_task_index_mapping = {}
        old_new_subtask_index_mapping = {}
        if self.meta.tasks and other_dataset.meta.tasks:
            other_task_keys = list(other_dataset.meta.tasks.keys())
            for other_task_key in other_task_keys:
                if other_task_key not in self.meta.tasks:
                    self.meta.tasks[other_task_key] = other_dataset.meta.tasks[other_task_key]
                else:
                    if self.meta.tasks[other_task_key] != other_dataset.meta.tasks[other_task_key]:
                        logging.warning(
                            f"Task table mismatch, key {other_task_key}: "
                            f"{self.meta.tasks[other_task_key]} != "
                            f"{other_dataset.meta.tasks[other_task_key]}"
                        )
                        logging.warning(
                            f"Merging the task {other_dataset.meta.tasks[other_task_key]} into the task table, index is {self.meta.info['total_tasks']}."
                        )
                        old_task = other_dataset.meta.tasks[other_task_key]
                        old_new_task_index_mapping[other_task_key] = self.meta.info['total_tasks']
                        del other_dataset.meta.tasks[other_task_key]
                        new_task_index = self.meta.info['total_tasks']
                        self.meta.tasks[new_task_index] = old_task
                        other_dataset.meta.tasks[new_task_index] = old_task
                        self.meta.info['total_tasks'] += 1

        logging.info(f"Using {max_workers} threads to merge {other_dataset.meta.total_episodes} episodes...")
        original_total_episodes = self.meta.total_episodes
        episode_indices = list(range(other_dataset.meta.total_episodes))
        pbar = tqdm(total=len(episode_indices), desc="Merging dataset")

        def copy_episode_data(edx):
            try:
                new_ep_idx = original_total_episodes + edx
                src_parquet = other_dataset.root / other_dataset.meta.get_data_file_path(edx)
                dst_parquet = self.root / self.meta.get_data_file_path(new_ep_idx)
                dst_parquet.parent.mkdir(parents=True, exist_ok=True)
                ep_dataset = datasets.Dataset.from_parquet(str(src_parquet))
                ep_dict = ep_dataset.to_dict()
                ep_dict['episode_index'] = np.full_like(ep_dict['episode_index'], new_ep_idx)
                if old_new_task_index_mapping:
                    old_task_indices = ep_dict['task_index']
                    num_frames = len(old_task_indices)
                    
                    # Map task indices
                    new_task_indices = []
                    for idx in old_task_indices:
                        idx = int(idx)  # Ensure integer type
                        new_idx = old_new_task_index_mapping.get(idx, idx)
                        new_task_indices.append(int(new_idx))
                    ep_dict['task_index'] = new_task_indices

                    # Update subtask indices if they exist in the dataset
                    if 'subtask_index' in ep_dict:
                        old_subtask_indices = ep_dict['subtask_index']
                        new_subtask_indices = []
                        
                        # For each frame in the episode
                        for frame_idx in range(num_frames):
                            old_task_idx = int(old_task_indices[frame_idx])
                            old_subtask_idx = int(old_subtask_indices[frame_idx][0])
                            
                            # Get the new task and subtask indices from our mapping
                            if old_task_idx in old_new_subtask_index_mapping and str(old_subtask_idx) in old_new_subtask_index_mapping[old_task_idx]:
                                _, new_subtask_idx = old_new_subtask_index_mapping[old_task_idx][str(old_subtask_idx)]
                                new_subtask_indices.append([int(new_subtask_idx)])
                            else:
                                # If no mapping exists, keep the old index
                                new_subtask_indices.append([int(old_subtask_idx)])
                        
                        ep_dict['subtask_index'] = new_subtask_indices

                # Save updated parquet file with original features to preserve dtypes
                new_ep_dataset = datasets.Dataset.from_dict(ep_dict, features=ep_dataset.features)
                write_parquet(new_ep_dataset, dst_parquet)
                
                # Copy video files if they exist
                for vid_key in self.meta.video_keys:
                    src_video = other_dataset.root / other_dataset.meta.get_video_file_path(edx, vid_key)
                    dst_video = self.root / self.meta.get_video_file_path(new_ep_idx, vid_key)
                    dst_video.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_video, dst_video)

                return edx, None
            except Exception as e:
                return edx, str(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(copy_episode_data, edx): edx for edx in episode_indices}
            for future in concurrent.futures.as_completed(futures):
                edx, error = future.result()
                if error:
                    logging.error(f"Error processing episode {edx}: {error}")
                pbar.update(1)

        pbar.close()

        self.meta.info["total_episodes"] = self.meta.total_episodes + other_dataset.meta.total_episodes
        self.meta.info["total_frames"] = self.meta.total_frames + other_dataset.meta.total_frames
        self.meta.info["total_videos"] += other_dataset.meta.info["total_videos"]

        other_episodes = other_dataset.meta.episodes.copy()
        for ep in other_episodes:
            ep['episode_index'] = original_total_episodes + ep['episode_index']

        self.meta.episodes = self.meta.episodes + other_episodes
        logging.info("Saving updated metadata...")
        self.meta.save_info()
        # print("Saving tasks")
        # print(self.meta.tasks)
        self.meta.save_tasks() 
        self.meta.save_episodes()
        # Reload dataset
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(self.meta.episodes, self.episodes)

        # Reset consolidated flag since we need to recompute stats
        self.consolidated = False
        return

    def encode_depth_mt(
        self, 
        frame_num_per_zarr: int = 100, 
        target_size: tuple[int, int] = (224, 224),
        dtype: str = "float32",
        keep_depth_files: bool = False,
        max_workers: int = 8
    ):
        """
        Encode all depth maps in parallel using multithreading
        
        Args:
            frame_num_per_zarr: Number of frames per zarr file
            target_size: Target size
            dtype: Data type
            keep_depth_files: Whether to keep original depth .npy files
            max_workers: Maximum number of worker threads
        """
        import concurrent.futures
        from tqdm import tqdm
        
        # Check if there are depth keys
        depth_keys = [key for key in self.meta.features.keys() if self.meta.features[key].get("dtype") == "depth"]
        if not depth_keys:
            logging.info("No depth keys found in dataset")
            return
        
        # Ensure depth directory exists (changing from depth_zarr to depth)
        depth_dir = self.root / "depth"
        depth_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all episode indices to process
        episode_indices = list(range(self.meta.total_episodes))
        pbar = tqdm(total=len(episode_indices), desc="Depth encoding")
        
        # Define function to execute in parallel
        def process_episode(ep_idx):
            try:
                self.encode_episode_depth(ep_idx, frame_num_per_zarr, target_size, dtype, keep_depth_files)
                return ep_idx, None
            except Exception as e:
                return ep_idx, str(e)
        
        # Use thread pool for parallel processing
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_episode, ep_idx): ep_idx for ep_idx in episode_indices}
            for future in concurrent.futures.as_completed(futures):
                ep_idx, error = future.result()
                if error:
                    logging.warning(f"Episode {ep_idx} depth encoding failed: {error}")
                pbar.update(1)
        
        pbar.close()
        logging.info(f"Finished encoding depth for all episodes")
        return

    def _query_depth(self, depth_paths: list[str], frame_index: int = None) -> np.ndarray:
        """
        Load depth map data with improved error handling and fallback mechanisms
        
        Args:
            depth_paths: List of depth map paths
            frame_index: Specific frame index to load from zarr files (optional)
            
        Returns:
            Loaded depth map data
        """
        depths = []
        for i, path in enumerate(depth_paths):
            try:
                # Check if the path exists and is a .npy file
                if os.path.exists(path) and path.endswith('.npy'):
                    # Load .npy format depth data
                    depth = np.load(path)
                elif os.path.exists(path) and path.endswith('.zarr'):
                    # Load zarr format depth data
                    import zarr
                    z = zarr.open(path, mode='r')
                    if frame_index is not None:
                        # Load specific frame
                        depth = z[frame_index]
                    else:
                        # Load all frames or single frame based on shape
                        depth = z[i] if len(z.shape) > len(self.meta.features.get("depth", {}).get("shape", (224, 224, 1))) else z[:]
                else:
                    # File not found, create placeholder
                    logging.warning(f"[WARNING] Depth file not found: {path}")
                    shape = self.meta.features.get("depth", {}).get("shape", (224, 224, 1))
                    depth = np.zeros(shape, dtype=np.float32)
                    logging.info(f"[DEBUG] Created empty depth map with shape {shape}")
                
                # Check depth data quality
                if np.all(depth == 0):
                    logging.warning(f"[WARNING] Depth data is all zeros")
                elif np.isnan(depth).any():
                    logging.warning(f"[WARNING] Depth data contains NaN values")
                # else:
                #     logging.info(f"[DEBUG] Depth range: min={np.min(depth):.6f}, max={np.max(depth):.6f}, mean={np.mean(depth):.6f}")
                
                depths.append(depth)
            except Exception as e:
                logging.error(f"[ERROR] Error loading depth file {path}: {str(e)}")
                shape = self.meta.features.get("depth", {}).get("shape", (224, 224, 1))
                depths.append(np.zeros(shape, dtype=np.float32))
                logging.info(f"[INFO] Created empty depth map with shape {shape} due to error")
        
        # Check all loaded depth data
        if depths:
            try:
                if len(depths) == 1:
                    return depths[0]  # Return single depth map
                else:
                    stacked_depths = np.stack(depths)
                    logging.info(f"[INFO] Stacked depths shape: {stacked_depths.shape}")
                    all_zeros = np.all(stacked_depths == 0)
                    if all_zeros:
                        logging.warning(f"[WARNING] All depth data is zeros!")
                    return stacked_depths
            except Exception as e:
                logging.error(f"[ERROR] Error stacking depths: {str(e)}")
                shape = self.meta.features.get("depth", {}).get("shape", (224, 224, 1))
                return np.zeros((len(depths),) + shape, dtype=np.float32)
        else:
            logging.warning("[WARNING] No depth data loaded")
            shape = self.meta.features.get("depth", {}).get("shape", (224, 224, 1))
            return np.zeros(shape, dtype=np.float32)
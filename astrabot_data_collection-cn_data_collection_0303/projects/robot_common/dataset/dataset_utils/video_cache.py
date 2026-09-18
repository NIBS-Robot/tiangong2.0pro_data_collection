"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-15 11:58:57
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-01-15 12:46:50
FilePath: /policy_learning_pipline/robot_learning/dataset/lerobot_utils/video_cache.py
Description: 1. video caching for training.
"""
from typing import List, Dict
import zarr
from pathlib import Path
import torch
import threading
from typing import Optional
import numpy as np
from tqdm import tqdm
from multiprocessing import Manager
from concurrent.futures import ThreadPoolExecutor
from torchvision.transforms.v2 import Resize
from robot_common.dataset.dataset_utils.video_utils import (
    decode_all_video_frames_torchvision,
)



class VideoSharedCache:
    def __init__(self, size=None, max_cache_size=5):
        """
        TODO: This needs to be refactored. Not in use now.
        Dynamically caches video frames in memory and shared across processes.
        It will free the cache if it has been idle for too long.
        This requires locking to ensure safe access.

        Args:
            size (tuple, optional): Optional resize dimensions (height, width). Defaults to None.
            max_cache_size (int, optional): Maximum number of episodes to keep in cache. Defaults to 5.
            free_cache_after_idle_step (int, optional):
                The number of steps after which the cache will be freed. Defaults to 10.
        """
        # Use multiprocessing.Manager for shared memory management
        self.manager = Manager()
        # Shared dictionary to store video frames in uint8 format to save memory
        self.video_cache = self.manager.dict()
        # Track idle steps for each episode
        self.cache_idle_step = self.manager.dict()
        # Track access counts for LRU cache management
        self.cache_access_count = self.manager.dict()
        # Lock for cache write operations
        self.cache_write_lock = self.manager.Lock()
        # Lock for updating cache stats
        self.cache_stats_lock = self.manager.Lock()

        self.size = size
        self.max_cache_size = max_cache_size

        if size is not None:
            self.resize_transform = Resize(size)

    def __del__(self):
        """Clean up shared resources."""
        self.video_cache.clear()
        self.cache_idle_step.clear()
        self.cache_access_count.clear()

    def __len__(self):
        """Return number of episodes in cache."""
        return len(self.video_cache)

    def episode_in_cache(self, ep_index: int) -> bool:
        """Check if episode is in cache."""
        return ep_index in self.video_cache

    def _update_cache_stats(self, ep_index: int):
        """Update cache statistics for LRU management."""
        with self.cache_stats_lock:
            if ep_index in self.cache_access_count:
                self.cache_access_count[ep_index] += 1
            else:
                self.cache_access_count[ep_index] = 1

    def _manage_cache_size(self):
        """Remove least recently used episodes if cache exceeds max size."""
        with self.cache_stats_lock:
            if len(self.video_cache) > self.max_cache_size:
                # Sort episodes by access count
                sorted_episodes = sorted(
                    self.cache_access_count.items(), key=lambda x: x[1]
                )
                # Remove least accessed episodes until we're under max size
                while len(self.video_cache) > self.max_cache_size:
                    ep_to_remove = sorted_episodes[0][0]
                    del self.video_cache[ep_to_remove]
                    del self.cache_idle_step[ep_to_remove]
                    del self.cache_access_count[ep_to_remove]
                    sorted_episodes = sorted_episodes[1:]

    def block_query(
        self,
        ep_index: int,
        meta,
        query_indices: dict[str, int],
    ) -> dict[str, torch.Tensor]:
        """Query frames from cache with proper locking.

        Args:
            ep_index (int): Episode index to query
            meta: Dataset metadata containing video paths
            query_indices (dict[str, int]): Dictionary mapping video keys to frame indices

        Returns:
            dict[str, torch.Tensor]: Dictionary of normalized video frames
        """
        # First try to load into cache if needed
        with self.cache_write_lock:
            if not self.episode_in_cache(ep_index):
                print(
                    f"[VideoCache] Adding video to cache for episode {ep_index}, {meta.video_keys}"
                )
                videos = {}
                for vid_key in meta.video_keys:
                    video_path = meta.root / meta.get_video_file_path(ep_index, vid_key)
                    print(f"Decoding video {vid_key} for episode {ep_index}")
                    this_video_frames = decode_all_video_frames_skvideo(video_path)  # noqa: F821
                    if self.resize_transform is not None:
                        this_video_frames = self.resize_transform(this_video_frames)
                    videos[vid_key] = this_video_frames
                self.video_cache[ep_index] = videos
                self.cache_idle_step[ep_index] = self.video_cache[ep_index][
                    vid_key
                ].shape[0]
                print(f"[VideoCache] Saved Cache {ep_index}: {self.video_cache.keys()}")
                self._manage_cache_size()

        # Update access stats
        self._update_cache_stats(ep_index)

        # Get requested frames
        query_frames = {}
        for key in self.video_cache[ep_index].keys():
            query_index = query_indices[key]
            # Normalize frames to [0, 1] and convert to float32
            query_frames[key] = (
                self.video_cache[ep_index][key][query_index].type(torch.float32) / 255.0
            )

        # Update idle counter and clean if needed
        with self.cache_stats_lock:
            self.cache_idle_step[ep_index] -= 1
            if self.cache_idle_step[ep_index] <= 0:
                print(f"[VideoCache] Freeing video cache for episode {ep_index}")
                del self.video_cache[ep_index]
                del self.cache_idle_step[ep_index]
                del self.cache_access_count[ep_index]

        return query_frames


class VideoCache:
    def __init__(self, size=None, num_workers=4):
        """
        Simple video cache that stores all video frames in memory.
        Args:
            size: If specified, resize the cached video frames to this size to save memory.
            num_workers: Number of parallel workers for loading videos
        """
        self.video_cache: dict[int, dict[str, torch.Tensor]] = {}
        self.num_workers: int = num_workers
        self.lock: threading.Lock = threading.Lock()  # Thread-safe dictionary updates
        # self.size: int | None = size
        if size is not None:
            self.resize_transform: Resize | None = Resize(size)

    def __del__(self):
        self.video_cache.clear()

    def __len__(self):
        # essentially a counter of the number of episodes strored inn the cache
        return len(self.video_cache)

    def episode_in_cache(self, ep_index: int):
        return ep_index in self.video_cache

    def _load_single_episode(
        self,
        ep_index,
        meta,
        train_video_keys,
    ):
        """Load all video frames for a single episode into the cache.

        Args:
            ep_index (int): Episode index to load.
            meta: Dataset metadata.
            train_video_keys (list[str]): List of video keys to load.
        """
        if not self.episode_in_cache(ep_index):
            episode_cache = {}
            for vid_key in train_video_keys:
                # Need LeRobotDatasetMetadata to get the video path.
                video_path = meta.root / meta.get_video_file_path(ep_index, vid_key)
                # decode video frames and store in cache in torch.uint8 format.
                this_video_frames = decode_all_video_frames_torchvision(video_path)
                # this_video_frames = decode_all_video_frames_skvideo(video_path)
                if self.resize_transform is not None:
                    this_video_frames = self.resize_transform(this_video_frames)
                episode_cache[vid_key] = this_video_frames
            # Thread-safe update of the cache
            with self.lock:
                self.video_cache[ep_index] = episode_cache

    def load(
        self,
        episodes_to_cache: list[int],
        meta,
        train_video_keys: list[str],
    ):
        """Load all video frames for the given episodes into the cache.

        Args:
            episodes_to_cache (list[int]): List of episode indices to cache.
            meta: Dataset metadata.
            train_video_keys (list[str]): List of video keys to cache.
        """
        # args = [(ep_index, meta, train_video_keys) for ep_index in episodes_to_cache]
        # Create main progress bar
        main_pbar = tqdm(
            total=len(episodes_to_cache),
            desc=f"Loading {len(episodes_to_cache)} episode videos.",
            position=0,
            leave=True,
        )

        def update_progress(future):
            main_pbar.update(1)

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = []
            for ep_index in episodes_to_cache:
                future = executor.submit(
                    self._load_single_episode, ep_index, meta, train_video_keys
                )
                future.add_done_callback(update_progress)
                futures.append(future)
            # Wait for all futures to complete
            for future in futures:
                future.result()
        main_pbar.close()

    def query(self, ep_index: int, query_indices: List[int] | Dict[str, List[int]]):
        """Query video frames from the cache.

        Args:
            ep_index (int): Episode index to query.
            query_indices (dict[str, list[int]]): Dictionary mapping video keys to frame indices.

        Returns:
            dict[str, torch.Tensor]: Dictionary of video frames. Unnormalized uint8 in [0, 255] of shape (T, C, H, W).
        """
        query_frames = {}
        for key in self.video_cache[ep_index].keys():
            if isinstance(query_indices, list):
                query_index = query_indices
            else:
                # TODO(siyuan): This is for compatibility with old code.
                query_index = query_indices[key]
            query_index = torch.clamp(
                torch.tensor(query_index),
                0,
                self.video_cache[ep_index][key].shape[0] - 1,
            )
            query_frames[key] = self.video_cache[ep_index][key][
                query_index
            ]  # uint8 in [0, 255].
        return query_frames


class VideoZarrCache:
    def __init__(self, size=None, num_workers=8):
        """
        Video cache that stores frames using Zarr arrays in memory with efficient chunking and compression.

        Args:
            size: If specified, resize the cached video frames to this size to save memory
            num_workers: Number of parallel workers for loading videos
        """
        self.num_workers = num_workers
        self.lock = threading.Lock()

        if size is not None:
            self.resize_transform: Optional[Resize] = Resize(size)
        else:
            self.resize_transform = None

        # Create Zarr store in memory
        self.store = zarr.MemoryStore()
        self.root = zarr.group(store=self.store)

    def __del__(self):
        """Ensure proper cleanup of Zarr store"""
        self.store.clear()

    def clear_cache(self):
        """Clear all cached data"""
        self.store.clear()
        self.root = zarr.group(store=self.store)

    def __len__(self):
        """Return number of episodes in cache"""
        return len(self.root.keys())

    def episode_in_cache(self, ep_index: int) -> bool:
        """Check if episode exists in cache"""
        return str(ep_index) in self.root

    def _load_single_episode(self, ep_index: int, meta, train_video_keys: list[str]):
        """Load all video frames for a single episode into the Zarr store.

        Args:
            ep_index (int): Episode index to load
            meta: Dataset metadata
            train_video_keys (list[str]): List of video keys to load
        """
        if not self.episode_in_cache(ep_index):
            # Create a group for this episode
            with self.lock:
                episode_group = self.root.create_group(str(ep_index))

            for vid_key in train_video_keys:
                video_path = meta.root / meta.get_video_file_path(ep_index, vid_key)
                # Decode video frames
                frames = decode_all_video_frames_torchvision(video_path)

                if self.resize_transform is not None:
                    frames = self.resize_transform(frames)

                # Convert to numpy for Zarr storage
                frames_np = frames.numpy()

                # Store in Zarr with appropriate chunking
                # Use a chunk size that balances compression and access speed
                chunk_size = min(frames_np.shape[0], 32)  # Chunk by 32 frames or less
                with self.lock:
                    episode_group.create_dataset(
                        vid_key,
                        data=frames_np,
                        chunks=(chunk_size, *frames_np.shape[1:]),
                        compression="blosc",
                        compression_opts=dict(cname="lz4", clevel=1),
                    )

    def load(self, episodes_to_cache: list[int], meta, train_video_keys: list[str]):
        """Load all video frames for the given episodes into the cache.

        Args:
            episodes_to_cache (list[int]): List of episode indices to cache
            meta: Dataset metadata
            train_video_keys (list[str]): List of video keys to cache
        """
        main_pbar = tqdm(
            total=len(episodes_to_cache),
            desc=f"Loading {len(episodes_to_cache)} episode videos",
            position=0,
            leave=True,
        )

        def update_progress(future):
            main_pbar.update(1)

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = []
            for ep_index in episodes_to_cache:
                if not self.episode_in_cache(ep_index):
                    future = executor.submit(
                        self._load_single_episode, ep_index, meta, train_video_keys
                    )
                    future.add_done_callback(update_progress)
                    futures.append(future)
                else:
                    main_pbar.update(1)
            # Wait for all futures to complete
            for future in futures:
                future.result()
        main_pbar.close()

    def query(
        self, ep_index: int, query_indices: dict[str, list[int]]
    ) -> dict[str, torch.Tensor]:
        """Query video frames from the cache.

        Args:
            ep_index (int): Episode index to query
            query_indices (dict[str, list[int]]): Dictionary mapping video keys to frame indices

        Returns:
            dict[str, torch.Tensor]: Dictionary of video frames in uint8 format [0, 255]
        """
        query_frames = {}
        episode_group = self.root[str(ep_index)]

        for key in episode_group.keys():
            # Get frame indices and ensure they're within bounds
            indices = query_indices[key]
            max_idx = episode_group[key].shape[0] - 1
            indices = np.clip(indices, 0, max_idx)
            # Load frames from Zarr store
            frames = episode_group[key][indices]
            # Convert to torch tensor
            query_frames[key] = torch.from_numpy(frames)
        return query_frames


class VideoFileCache:
    def __init__(self, size=None, num_workers=8, cache_dir: Path = Path("tmp_cache")):
        """
        Cache video frames in a file system using Zarr.

        Args:
            size: If specified, resize the cached video frames to this size to save memory
            num_workers: Number of parallel workers for loading videos
            cache_dir: Directory to store the cached data
        """
        self.num_workers = num_workers
        self.lock = threading.Lock()

        if size is not None:
            self.resize_transform: Optional[Resize] = Resize(size)
        else:
            self.resize_transform = None

        # Create Zarr store in directory
        # Get the working directory
        self.cache_dir = cache_dir
        print(f"[VideoFileCache] Cache directory: {self.cache_dir}")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.store = zarr.DirectoryStore(str(self.cache_dir))
        self.root = zarr.group(store=self.store)

    @classmethod
    def from_cache_dir(cls, cache_dir: Path, num_workers: int = 8):
        """Create a VideoFileCache instance from an existing cache directory.

        This method is used when the directory store already exists and we want to
        reuse the cached data instead of reloading everything.

        Args:
            cache_dir (Path): Path to the existing cache directory
            num_workers (int, optional): Number of workers for parallel operations. Defaults to 8.

        Returns:
            VideoFileCache: A new instance using the existing cache

        Raises:
            ValueError: If the cache directory doesn't exist or isn't a valid Zarr store
        """
        if not cache_dir.exists():
            raise ValueError(f"Cache directory {cache_dir} does not exist")

        try:
            # Create instance without initializing new cache
            instance = cls.__new__(cls)
            instance.num_workers = num_workers
            instance.lock = threading.Lock()
            instance.resize_transform = None  # Cannot infer original resize settings

            # Get the working directory and set up cache path
            instance.cache_dir = cache_dir
            print(
                f"[VideoFileCache] Loading from cache directory: {instance.cache_dir}"
            )

            # Try to open existing Zarr store
            instance.store = zarr.DirectoryStore(str(instance.cache_dir))
            instance.root = zarr.open_group(store=instance.store, mode="r+")

            # Verify this is a valid cache by checking if it has the expected structure
            if not isinstance(instance.root, zarr.Group):
                raise ValueError(
                    "Cache directory exists but does not contain a valid Zarr group"
                )

            return instance

        except Exception as e:
            raise ValueError(f"Failed to load cache from {cache_dir}: {str(e)}")

    def release_cache(self):
        """Release all cached data and close the store"""
        if hasattr(self, "root"):
            del self.root
        if hasattr(self, "store"):
            del self.store

    def __del__(self):
        """Ensure proper cleanup when object is deleted"""
        self.release_cache()

    def clear_cache(self):
        """Clear all cached data from disk"""
        import shutil

        self.release_cache()
        shutil.rmtree(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.store = zarr.DirectoryStore(str(self.cache_dir))
        self.root = zarr.group(store=self.store)

    def __len__(self):
        """Return number of episodes in cache"""
        return len(self.root.keys())

    def episode_in_cache(self, ep_index: int) -> bool:
        """Check if episode exists in cache"""
        return str(ep_index) in self.root

    def _load_single_episode(self, ep_index: int, meta, train_video_keys: list[str]):
        """Load all video frames for a single episode into the Zarr store.

        Args:
            ep_index (int): Episode index to load
            meta: Dataset metadata
            train_video_keys (list[str]): List of video keys to load
        """
        if not self.episode_in_cache(ep_index):
            # Create a group for this episode
            with self.lock:
                episode_group = self.root.create_group(str(ep_index))

            for vid_key in train_video_keys:
                video_path = meta.root / meta.get_video_file_path(ep_index, vid_key)
                # Decode video frames
                frames = decode_all_video_frames_torchvision(video_path)

                if self.resize_transform is not None:
                    frames = self.resize_transform(frames)

                # Convert to numpy for Zarr storage
                frames_np = frames.numpy()

                # Store in Zarr with appropriate chunking
                # Use a chunk size that balances compression and access speed
                chunk_size = min(frames_np.shape[0], 32)  # Chunk by 32 frames or less
                with self.lock:
                    episode_group.create_dataset(
                        vid_key,
                        data=frames_np,
                        chunks=(chunk_size, *frames_np.shape[1:]),
                        compression="blosc",
                        compression_opts=dict(cname="lz4", clevel=5),
                    )

    def load(self, episodes_to_cache: list[int], meta, train_video_keys: list[str]):
        """Load all video frames for the given episodes into the cache.

        Args:
            episodes_to_cache (list[int]): List of episode indices to cache
            meta: Dataset metadata
            train_video_keys (list[str]): List of video keys to cache
        """
        main_pbar = tqdm(
            total=len(episodes_to_cache),
            desc=f"Loading {len(episodes_to_cache)} episode videos",
            position=0,
            leave=True,
        )

        def update_progress(future):
            main_pbar.update(1)

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = []
            for ep_index in episodes_to_cache:
                if not self.episode_in_cache(ep_index):
                    future = executor.submit(
                        self._load_single_episode, ep_index, meta, train_video_keys
                    )
                    future.add_done_callback(update_progress)
                    futures.append(future)
                else:
                    main_pbar.update(1)

            # Wait for all futures to complete
            for future in futures:
                future.result()

        main_pbar.close()

    def query(
        self, ep_index: int, query_indices: dict[str, list[int]]
    ) -> dict[str, torch.Tensor]:
        """Query video frames from the cache.

        Args:
            ep_index (int): Episode index to query
            query_indices (dict[str, list[int]]): Dictionary mapping video keys to frame indices

        Returns:
            dict[str, torch.Tensor]: Dictionary of video frames in uint8 format [0, 255]
        """
        query_frames = {}
        episode_group = self.root[str(ep_index)]

        for key in episode_group.keys():
            # Get frame indices and ensure they're within bounds
            indices = query_indices[key]
            max_idx = episode_group[key].shape[0] - 1
            indices = np.clip(indices, 0, max_idx)
            # Load frames from Zarr store
            frames = episode_group[key][indices]
            # Convert to torch tensor
            query_frames[key] = torch.from_numpy(frames)
        return query_frames


# coding=utf-8
# Copyright 2021 The Ravens Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Image dataset."""

import pickle
import os
import cv2
import numpy as np
from pathlib import Path
import pandas as pd
import zarr
from robot_common.utils.transform_util import Transform

# See transporter.py, regression.py, dummy.py, task.py, etc.
PIXEL_SIZE = 0.003125

BOUNDS = np.array([[0.25, 0.75], [-0.5, 0.5], [0, 0.28]])

# Names as strings, REVERSE-sorted so longer (more specific) names are first.
TASK_NAMES = "block-insertion"
TASK_NAMES = sorted(TASK_NAMES)[::-1]


class Dataset:
    """A simple image dataset class."""

    def __init__(self, path):
        """A simple RGB-D image dataset."""
        self.path = Path(path)
        self.sample_set = []
        self.max_seed = -1
        self.n_episodes = 0
        # Track existing dataset if it exists.
        color_path = os.path.join(self.path, "action")
        if os.path.exists(color_path):
            for fname in sorted(os.listdir(color_path)):
                if ".pkl" in fname:
                    seed = int(fname[(fname.find("-") + 1) : -4])
                    self.n_episodes += 1
                    self.max_seed = max(self.max_seed, seed)

        self._cache = {}

    #     # Load metadata
    #     self.meta = self._load_metadata()
    #     self.n_episodes = self.meta["total_episodes"]

    # def _load_metadata(self):
    #     """Load metadata from the dataset directory."""
    #     meta_dir = self.path / "meta"
    #     info_path = meta_dir / "info.json"
    #     episodes_path = meta_dir / "episodes.jsonl"
    #     tasks_path = meta_dir / "tasks.jsonl"

    #     with open(info_path, "r") as f:
    #         info = json.load(f)

    #     episodes = []
    #     with open(episodes_path, "r") as f:
    #         for line in f:
    #             episodes.append(json.loads(line))

    #     tasks = []
    #     with open(tasks_path, "r") as f:
    #         for line in f:
    #             tasks.append(json.loads(line))

    #     return {
    #         "info": info,
    #         "episodes": episodes,
    #         "tasks": tasks,
    #         "total_episodes": len(episodes),
    #     }

    def add(self, seed, episode):
        """Add an episode to the dataset.
        Args:
            seed: random seed used to initialize the episode.
            episode: list of (obs, act, reward, info) tuples.
        """
        color, depth, action, reward, info = [], [], [], [], []
        for obs, act, r, i in episode:
            color.append(obs["color"])
            depth.append(obs["depth"])
            action.append(act)
            reward.append(r)
            info.append(i)

        color = np.uint8(color)
        depth = np.float32(depth)

        def dump(data, field):
            field_path = self.path / field
            if not field_path.exists():
                field_path.mkdir(parents=True)
            fname = f"{self.n_episodes:06d}-{seed}.pkl"
            with open(field_path / fname, "wb") as f:
                pickle.dump(data, f)

        dump(color, "color")
        dump(depth, "depth")
        dump(action, "action")
        dump(reward, "reward")
        dump(info, "info")

        self.n_episodes += 1
        self.max_seed = max(self.max_seed, seed)

    def set(self, episodes):
        """Limit random samples to specific fixed set."""
        self.sample_set = episodes

    def load(self, episode_id, images=True, cache=False):
        """Load data from a saved episode.
        Args:
            episode_id: the ID of the episode to be loaded.
            images: load image data if True.
            cache: load data from memory if True.
        Returns:
            episode: list of (obs, act, reward, info) tuples.
            seed: random seed used to initialize the episode.
        """
        # Check if sample is in cache.
        if cache:
            if episode_id in self._cache:
                return self._cache[episode_id]
            else:
                self._cache[episode_id] = {}

        # Get episode info from metadata
        episode_info = self.meta["episodes"][episode_id]
        breakpoints = episode_info["breakpoints"]

        # Only process episodes with exactly 2 breakpoints
        if len(breakpoints) != 2:
            return None, 0

        episode_length = episode_info["length"]

        # Load action data from parquet file
        chunk_dir = self.path / "data" / "chunk-000"
        parquet_file = chunk_dir / f"episode_{episode_id:06d}.parquet"
        if not parquet_file.exists():
            print(f"Warning: No action data found for episode {episode_id}")
            return None, 0

        df = pd.read_parquet(parquet_file)

        # Get ee_pose from the last frame of view skill (first skill)
        ee_pose_frame = breakpoints[0] - 1  # Last frame of view skill
        if ee_pose_frame >= len(df):
            return None, 0

        # Get pose0 from the last frame of pick skill (before second breakpoint)
        pose0_frame = breakpoints[1] - 1  # Last frame of pick skill
        if pose0_frame >= len(df):
            return None, 0
        pose0_data = df.iloc[pose0_frame]["observation_states_ee_pose_left"]
        pose0_rotation_6d_tf = Transform.from_rep(
            pose0_data[:9], from_rep="rotation_6d"
        )
        pose0 = pose0_rotation_6d_tf.to_rep(
            "euler", seq="ZYX", degrees=False, euler_in_rpy=True
        )
        pose0_xyz = pose0[:3]
        pose0_euler = pose0[3:6]

        # Get pose1 from the last frame of the entire episode (end of place skill)
        pose1_frame = episode_length - 1
        if pose1_frame >= len(df):
            return None, 0
        pose1_data = df.iloc[pose1_frame]["observation_states_ee_pose_left"]
        pose1_rotation_6d_tf = Transform.from_rep(
            pose1_data[:9], from_rep="rotation_6d"
        )
        pose1 = pose1_rotation_6d_tf.to_rep(
            "euler", seq="ZYX", degrees=False, euler_in_rpy=True
        )
        pose1_xyz = pose1[:3]
        pose1_euler = pose1[3:6]

        # Create a single episode with all frames for fused heightmap
        episode = []
        obs_list = []
        ee_pose_list = []
        for frame_idx in range(episode_length):
            # Load color and depth images
            color_img = self._load_image(episode_id, frame_idx, "color")
            depth_img = self._load_image(episode_id, frame_idx, "depth")
            if frame_idx < ee_pose_frame:
                ee_pose_data = df.iloc[frame_idx]["observation_states_ee_pose_left"]
                ee_pose_rotation_6d_tf = Transform.from_rep(
                    ee_pose_data[:9], from_rep="rotation_6d"
                )
                ee_pose = ee_pose_rotation_6d_tf.to_rep(
                    "euler", seq="ZYX", degrees=False, euler_in_rpy=True
                )
                # Create observation dictionary
                obs = {"color": color_img, "depth": depth_img}
                ee_pose_list.append(ee_pose)
                obs_list.append(obs)

        reward = 1.0 if frame_idx == episode_length - 1 else 0.0
        info = {}

        # Use the same pose0 and pose1 for all frames
        act = {"pose0": (pose0_xyz, pose0_euler), "pose1": (pose1_xyz, pose1_euler)}
        episode.append((obs_list, act, reward, info, ee_pose_list))

        if cache:
            self._cache[episode_id] = episode

        return episode, 0  # Return 0 as seed since we don't have seed information

    def load_original(self, episode_id, images=True, cache=False):
        """Load data from a saved episode.
        Args:
        episode_id: the ID of the episode to be loaded.
        images: load image data if True.
        cache: load data from memory if True.
        Returns:
        episode: list of (obs, act, reward, info) tuples.
        seed: random seed used to initialize the episode.
        """

        def load_field(episode_id, field, fname):
            # Check if sample is in cache.
            if cache:
                if episode_id in self._cache:
                    if field in self._cache[episode_id]:
                        return self._cache[episode_id][field]
                else:
                    self._cache[episode_id] = {}

            # Load sample from files.
            path = os.path.join(self.path, field)
            data = pickle.load(open(os.path.join(path, fname), "rb"))
            if cache:
                self._cache[episode_id][field] = data
            return data

        # Get filename and random seed used to initialize episode.
        seed = None
        path = os.path.join(self.path, "action")
        for fname in sorted(os.listdir(path)):
            if f"{episode_id:06d}" in fname:
                seed = int(fname[(fname.find("-") + 1) : -4])

                # Load data.
                color = load_field(episode_id, "color", fname)
                depth = load_field(episode_id, "depth", fname)
                action = load_field(episode_id, "action", fname)
                reward = load_field(episode_id, "reward", fname)
                info = load_field(episode_id, "info", fname)

                # Reconstruct episode.
                episode = []
                for i in range(len(action)):
                    obs = {"color": color[i], "depth": depth[i]} if images else {}
                    episode.append((obs, action[i], reward[i], info[i]))
                return episode, seed

    def sample(self, images=True, cache=False):
        """Uniformly sample from the dataset.
        Args:
            images: load image data if True.
            cache: load data from memory if True.
        Returns:
            sample: randomly sampled (obs, act, reward, info, ee_pose) tuple.
            goal: the last (obs, act, reward, info, ee_pose) tuple in the episode.
        """
        # Choose random episode.
        if len(self.sample_set) > 0:  # pylint: disable=g-explicit-length-test
            episode_id = np.random.choice(self.sample_set)
        else:
            episode_id = np.random.choice(range(self.n_episodes))

        # Keep trying until we find a valid episode
        max_attempts = 10
        for _ in range(max_attempts):
            episode, _ = self.load_original(episode_id, images, cache)
            if episode is not None:
                # Return random observation action pair (and goal) from episode.
                sample = episode[0]
                return sample
            episode_id = np.random.choice(range(self.n_episodes))

        raise ValueError("Could not find a valid episode after maximum attempts")

    def _get_image_path(
        self, episode_idx: int, frame_idx: int, camera_type: str
    ) -> Path:
        """Get the path to a color image file."""
        if camera_type == "color":
            return (
                self.path
                / "images"
                / "observation_images_left_wrist"
                / f"episode_{episode_idx:06d}"
                / f"frame_{frame_idx:06d}.jpg"
            )
        else:
            raise ValueError(
                f"This method is only for color images. Depth images are stored in zarr format."
            )

    def _load_image(
        self, episode_idx: int, frame_idx: int, camera_type: str
    ) -> np.ndarray:
        """Load an image from file."""
        if camera_type == "color":
            img_path = self._get_image_path(episode_idx, frame_idx, camera_type)
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:  # depth
            # Load depth data from zarr file
            depth_zarr_path = (
                self.path
                / "depth_data"
                / "observation_depth"
                / f"episode_{episode_idx:06d}.zarr"
            )
            if not depth_zarr_path.exists():
                raise FileNotFoundError(f"Depth zarr file not found: {depth_zarr_path}")

            z = zarr.open(str(depth_zarr_path), mode="r")
            if frame_idx >= z.shape[0]:
                raise IndexError(
                    f"Frame {frame_idx} not found in zarr file (has {z.shape[0]} frames)"
                )

            img = z[frame_idx].astype(np.float32)
        return img

    def get_zarr_info(self, episode_idx: int) -> dict:
        """Get information about zarr files for an episode."""
        info = {}

        # Check depth zarr file
        depth_zarr_path = (
            self.path
            / "depth_data"
            / "observation_depth"
            / f"episode_{episode_idx:06d}.zarr"
        )
        if depth_zarr_path.exists():
            z = zarr.open(str(depth_zarr_path), mode="r")
            info["depth"] = {
                "path": str(depth_zarr_path),
                "shape": z.shape,
                "dtype": str(z.dtype),
                "chunks": z.chunks,
                "compressor": str(z.compressor) if z.compressor else None,
                "size_mb": z.nbytes / (1024 * 1024),
            }
        else:
            info["depth"] = {"path": str(depth_zarr_path), "exists": False}

        return info

"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-04 14:25:00
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-04 14:59:08
FilePath: /rndcode/projects/robot_data_collection/scripts/umi_filter.py
Description: filter the data based on the kinematic constraints
"""

import logging
import json
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from pathlib import Path
from typing import Optional, Tuple
import pytorch_kinematics as pk
from robot_common.data_types import DatasetEpisodeQuality
from tqdm import tqdm
from robot_common.utils.transform_util import xyz_rot_6d_to_homogeneous


class XarmUmiDataKinematicFilter:
    def __init__(
        self,
        urdf_path,
        end_effector_link,
        device="cuda:0",
        max_iterations=50,
        num_retries=20,
        lr=0.1,
        num_processes=3,
    ):
        # initialize the parameters
        self.lr = lr
        self.urdf_path = urdf_path
        self.num_retries = num_retries
        self.device = torch.device(device)
        self.max_iterations = max_iterations
        self.end_effector_link = end_effector_link
        self.num_processes = num_processes

        # initialize the data, metadata and valid indices
        self.episodes_pose_list = []
        self.episodes_metadata = {}
        self.valid_episodes_indices = []
        self.episode_qualities = {}  # Store quality for each episode

        # build the model
        self._validate_device()
        self._build_model()

    def _validate_device(self):
        """
        Validate the device
        """
        if self.device.type == "cuda":
            logging.info(f"Using GPU: {self.device}")
        else:
            logging.info(f"Using CPU")

    def _build_model(self):
        """
        Build the model from the urdf file and initialize the ik solver
        """
        try:
            with open(self.urdf_path, "r") as f:
                urdf_content = f.read()

            # load the urdf file and build the model
            self.model = pk.build_serial_chain_from_urdf(
                urdf_content, self.end_effector_link
            )

            # Move the entire model to the correct device
            self.model.to(device=self.device)

            # Get joint limits and ensure they're on the correct device
            self.joint_limits = torch.tensor(
                self.model.get_joint_limits(), device=self.device
            )

            # create IK solver
            self.ik = pk.PseudoInverseIK(
                self.model,
                max_iterations=self.max_iterations,
                num_retries=self.num_retries,
                joint_limits=self.joint_limits.T,
                early_stopping_any_converged=True,
                early_stopping_no_improvement="all",
                debug=False,
                lr=self.lr,
            )
            logging.info(
                f"Successfully built kinematic model from {self.urdf_path} on {self.device}"
            )
        except Exception as e:
            logging.error(f"Failed to build kinematic model: {e}")
            raise e

    def _preprocess_episode_actions(
        self, episode: pd.DataFrame
    ) -> Optional[pk.Transform3d]:
        """
        Preprocess batched transformation matrix from episode DataFrame

        Args:
            episode (pd.DataFrame): Episode DataFrame with action columns

        Returns:
            Optional[pk.Transform3d]: Processed action data in format pk.Transform3d
        """
        # get the action columns
        action_columns = [col for col in episode.columns if col.startswith("action_")]
        if not action_columns:
            logging.warning("No action columns found in episode")
            return None

        # TODO(junhao): handle multiple action columns in the future
        # preprocess the actions to pk.Transform3d
        action_col = action_columns[0]
        episode_actions = np.stack(episode[action_col].to_numpy())  # (num_actions, 10)
        episode_pose = episode_actions[:, :9]  # (num_actions, 9)

        # Convert from millimeters to meters (dataset is in mm)
        episode_pose[:, :3] = episode_pose[:, :3] / 1000.0
        episode_pose[:, 2] += 0.11
        episode_pose_mtx = xyz_rot_6d_to_homogeneous(
            episode_pose
        )  # (num_actions, 4, 4)

        episode_pose_mtx_torch = torch.tensor(
            episode_pose_mtx, device=self.device, dtype=torch.float32
        )
        one_episode_pose = pk.Transform3d(
            matrix=episode_pose_mtx_torch, device=self.device
        )

        return one_episode_pose

    def _check_episode_kinematic(
        self, episode_pose: pk.Transform3d, debug=False
    ) -> DatasetEpisodeQuality:
        """
        Check if the episode is valid by checking the kinematic constraints

        Args:
            episode_pose (pk.Transform3d): Episode pose

        Returns:
            DatasetEpisodeQuality: Quality of the episode
        """
        results = self.ik.solve(episode_pose)
        valid_percentage = results.converged.any(dim=1).float().mean().item()

        # Determine quality based on convergence percentage``
        if valid_percentage >= 1:  # 100% convergence
            quality = DatasetEpisodeQuality.SMOOTH
        elif valid_percentage >= 0.95:  # 90-100% convergence
            quality = DatasetEpisodeQuality.CORRECTED
        else:  # Below 90% convergence
            quality = DatasetEpisodeQuality.FAILED

        if debug:
            # Debug information
            total_poses = results.converged.shape[0]
            total_retries = results.converged.shape[1]
            converged_poses = results.converged.any(dim=1).sum().item()
            total_converged_retries = results.converged.sum().item()
            logging.info(f"Total poses: {total_poses}, Total retries: {total_retries}")
            logging.info(f"Converged poses: {converged_poses}/{total_poses}")
            logging.info(
                f"Total converged retries: {total_converged_retries}/{total_poses * total_retries}"
            )
            logging.info(
                f"Episode quality: {quality}, valid percentage: {valid_percentage:.2%}"
            )

        return quality

    def _check_episode_kinematic_worker(
        self, args: Tuple[int, pk.Transform3d, str, str, dict]
    ) -> Tuple[int, DatasetEpisodeQuality]:
        """
        Worker function for multiprocessing IK checking

        Args:
            args: Tuple of (episode_idx, episode_pose, urdf_path, end_effector_link, ik_params)

        Returns:
            Tuple[int, DatasetEpisodeQuality]: (episode_idx, quality)
        """
        episode_idx, episode_pose, urdf_path, end_effector_link, ik_params = args

        try:
            # Build IK solver in worker process
            with open(urdf_path, "r") as f:
                urdf_content = f.read()

            model = pk.build_serial_chain_from_urdf(urdf_content, end_effector_link)
            model.to(device=ik_params["device"])

            joint_limits = torch.tensor(
                model.get_joint_limits(), device=ik_params["device"]
            )

            ik = pk.PseudoInverseIK(
                model,
                max_iterations=ik_params["max_iterations"],
                num_retries=ik_params["num_retries"],
                joint_limits=joint_limits.T,
                early_stopping_any_converged=True,
                early_stopping_no_improvement="all",
                debug=False,
                lr=ik_params["lr"],
            )

            # Solve IK
            results = ik.solve(episode_pose)

            # Determine quality based on convergence percentage
            valid_percentage = results.converged.any(dim=1).float().mean().item()
            if valid_percentage >= 1:  # 100% convergence
                quality = DatasetEpisodeQuality.SMOOTH
            elif valid_percentage >= 0.95:  # 95-100% convergence
                quality = DatasetEpisodeQuality.CORRECTED
            else:  # Below 90% convergence
                quality = DatasetEpisodeQuality.FAILED

            return episode_idx, quality

        except Exception as e:
            logging.error(f"Error in worker process for episode {episode_idx}: {e}")
            return episode_idx, DatasetEpisodeQuality.FAILED

    def load_data(self, data_path: str):
        """
        Load the data from the data_path and episodes metadata

        Args:
            data_path (str): Path to the dataset directory

        Returns:
            list: List of loaded DataFrames
        """
        # load parquet files and preprocess the actions
        data_path = Path(data_path)
        parquet_files = list(data_path.rglob("*.parquet"))
        logging.info(f"Found {len(parquet_files)} parquet files")
        for parquet_file in tqdm(parquet_files, desc="Loading parquet files"):
            try:
                episode_df = pd.read_parquet(parquet_file)
                one_episode_pose = self._preprocess_episode_actions(episode_df)
                self.episodes_pose_list.append(one_episode_pose)
            except Exception as e:
                logging.error(f"Failed to load {parquet_file}: {e}")
        logging.info(f"Loaded and preprocessed {len(self.episodes_pose_list)} episodes")

        # load episodes metadata
        episodes_file = data_path / "meta" / "episodes.jsonl"
        if episodes_file.exists():
            with open(episodes_file, "r") as f:
                for line in f:
                    episode_data = json.loads(line.strip())
                    episode_index = episode_data.get("episode_index")
                    if episode_index is not None:
                        self.episodes_metadata[episode_index] = episode_data
            logging.info(
                f"Loaded {len(self.episodes_metadata)} episode metadata entries"
            )

    def filter(self, debug=False, use_multiprocessing=True):
        """
        Filter the data based on the kinematic constraints

        Args:
            debug (bool): Whether to enable debug logging
            use_multiprocessing (bool): Whether to use multiprocessing for faster processing

        Returns:
            tuple: (valid_indices, success_rate)
        """
        total_episodes = len(self.episodes_pose_list)
        logging.info(f"Starting kinematic filtering for {total_episodes} episodes")

        if use_multiprocessing and self.num_processes > 1:
            return self._filter_multiprocessing(debug)
        else:
            return self._filter_sequential(debug)

    def _filter_sequential(self, debug=False):
        """
        Sequential filtering without multiprocessing
        """
        total_episodes = len(self.episodes_pose_list)
        valid_indices = []
        tqdm_iter = tqdm(self.episodes_pose_list, desc="Checking episodes")
        for episode_idx, episode_pose in enumerate(tqdm_iter):
            quality = self._check_episode_kinematic(episode_pose, debug=debug)
            self.episode_qualities[episode_idx] = quality

            # Consider SMOOTH and CORRECTED as valid
            if quality is DatasetEpisodeQuality.SMOOTH:
                valid_indices.append(episode_idx)

        self.valid_episodes_indices = valid_indices
        success_rate = len(valid_indices) / total_episodes if total_episodes > 0 else 0
        logging.info(
            f"Filtering complete: {len(valid_indices)}/{total_episodes} episodes passed ({success_rate:.2%})"
        )

        return valid_indices, success_rate

    def _filter_multiprocessing(self, debug=False):
        """
        Multiprocessing filtering for faster processing
        """
        total_episodes = len(self.episodes_pose_list)

        # Prepare arguments for multiprocessing
        ik_params = {
            "max_iterations": self.max_iterations,
            "num_retries": self.num_retries,
            "lr": self.lr,
            "device": str(self.device),
        }

        args_list = [
            (
                episode_idx,
                episode_pose,
                self.urdf_path,
                self.end_effector_link,
                ik_params,
            )
            for episode_idx, episode_pose in enumerate(self.episodes_pose_list)
        ]

        # Use multiprocessing to check episodes
        logging.info(f"Using {self.num_processes} processes for IK checking")

        # Set multiprocessing start method
        mp.set_start_method("spawn", force=True)

        valid_indices = []
        with mp.Pool(processes=self.num_processes) as pool:
            results = list(
                tqdm(
                    pool.imap(self._check_episode_kinematic_worker, args_list),
                    total=len(args_list),
                    desc="Checking episodes (multiprocessing)",
                )
            )

            for episode_idx, quality in results:
                self.episode_qualities[episode_idx] = quality

                # Consider SMOOTH as valid
                if quality is DatasetEpisodeQuality.SMOOTH:
                    valid_indices.append(episode_idx)

        self.valid_episodes_indices = valid_indices
        success_rate = len(valid_indices) / total_episodes if total_episodes > 0 else 0
        logging.info(
            f"Filtering complete: {len(valid_indices)}/{total_episodes} episodes passed ({success_rate:.2%})"
        )

        return valid_indices, success_rate

    def update_skill_quality(self, episodes_jsonl_path: str = None):
        """
        Change the skill quality of episodes based on kinematic validation

        Args:
            episodes_jsonl_path (str, optional): Path to episodes.jsonl file to update

        Returns:
            dict: Updated episodes metadata
        """
        # check if the episodes metadata is loaded
        if not self.episodes_metadata:
            logging.warning("No episodes metadata loaded. Call load_data() first.")
            return {}

        # update the episodes metadata
        for episode_idx in self.episodes_metadata.keys():
            if episode_idx in self.episode_qualities:
                quality = self.episode_qualities[episode_idx]
                self.episodes_metadata[episode_idx]["frame_labels"]["skill"][
                    "skill_quality"
                ] = [quality]
                self.episodes_metadata[episode_idx]["quality"] = quality
            else:
                self.episodes_metadata[episode_idx]["frame_labels"]["skill"][
                    "skill_quality"
                ] = [DatasetEpisodeQuality.FAILED]

        # Save updated episodes.jsonl if path provided
        if episodes_jsonl_path:
            try:
                with open(episodes_jsonl_path, "w") as f:
                    for episode_data in self.episodes_metadata.values():
                        f.write(json.dumps(episode_data) + "\n")
                logging.info(
                    f"Updated episodes metadata saved to {episodes_jsonl_path}"
                )
            except Exception as e:
                logging.error(f"Failed to save episodes metadata: {e}")

        return self.episodes_metadata

    def get_statistics(self) -> dict:
        """
        Get filtering statistics

        Returns:
            dict: Statistics about the filtering process
        """
        total_episodes = len(self.episodes_pose_list)
        filtered_episodes = len(self.valid_episodes_indices)

        return {
            "total_episodes": total_episodes,
            "filtered_episodes": filtered_episodes,
            "success_rate": filtered_episodes / total_episodes
            if total_episodes > 0
            else 0,
            "rejection_rate": (total_episodes - filtered_episodes) / total_episodes
            if total_episodes > 0
            else 0,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Initialize filter with device validation and multiprocessing
    filter_obj = XarmUmiDataKinematicFilter(
        urdf_path="/home/house3/junhao/rndcode/projects/robot_common/asset/urdf/xarm7.urdf",
        end_effector_link="link7",
        device="cuda:0",
        num_processes=1,
    )

    # Load data with preprocessing
    filter_obj.load_data("/home/house3/do-spaces/datasets/xarm_umi/UMI_100_2025-08-07")

    # Filter episodes with multiprocessing
    valid_indices, success_rate = filter_obj.filter(use_multiprocessing=False)

    # Update episode quality
    filter_obj.update_skill_quality("episodes.jsonl")

    # Get statistics
    stats = filter_obj.get_statistics()
    print(f"Filtering results: {stats}")

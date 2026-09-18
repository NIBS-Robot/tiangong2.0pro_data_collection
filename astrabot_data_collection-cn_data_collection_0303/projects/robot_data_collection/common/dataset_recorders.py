"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-07-14 12:43:20
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-18 12:13:00
FilePath: /rndcode/projects/robot_data_collection/common/dataset_recorders.py
Description:
- Refactored dataset recorder using the new config system. - v.07/14/2025
"""

import time
import os
import yaml
import shutil
import numpy as np
from typing import Dict, List, Any
from pathlib import Path
from robot_common.utils.utils_fn import log_say
from robot_common.robot_setups import RobotSetupConfig
from robot_common.data_types import DatasetEpisodeQuality
from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from robot_common.data_transform.utils import convert_feature_meta_to_lerobot_features
from enum import Enum
import lakefs
from robot_common.utils.lakefs_utils import is_lakefs_path
import sys

DEFAULT_DATASET_ROOT = "./data/dataset_{}/"
SVO2_DIR_MAP = {
    "observation_depth_head": Path("svo2_data/"),
}


class DataRecorderMode(str, Enum):
    DATA_COLLECTION = "data_collection"
    HUMAN_IN_THE_LOOP = "human_in_the_loop"


def parse_dora_graph_path(dora_graph_path: str, config_path: str) -> str:
    if not os.path.isabs(dora_graph_path):
        # First try relative to current working directory (where dora is run from)
        cwd_path = os.path.join(os.getcwd(), dora_graph_path)
        if os.path.exists(cwd_path):
            dora_graph_path = cwd_path
            print(
                f"[dataset_recorder] Found graph file in current directory: {dora_graph_path}"
            )
        else:
            # Fallback to dataset config directory
            config_dir = os.path.dirname(os.path.abspath(config_path))
            config_relative_path = os.path.join(config_dir, dora_graph_path)
            if os.path.exists(config_relative_path):
                dora_graph_path = config_relative_path
                print(
                    f"[dataset_recorder] Found graph file relative to config: {dora_graph_path}"
                )
            else:
                raise FileNotFoundError(
                    "[dataset_recorder] Graph file not found in either location."
                )
    return dora_graph_path


def get_episode_quality(skill_quality_list: List[str]) -> str:
    """
    Determine the overall episode quality from a list of skill qualities.
    1. If all are 'smooth', return 'smooth'.
    2. If 'smooth' or 'corrected' exists but not all, return 'corrected'.
    3. If 'N/A' exists, return 'N/A'.
    4. If 'fail' exists, return 'fail'.
    5. If only 'abort' exists, return 'abort'.
    """
    if not skill_quality_list:
        return "N/A"
    unique_qualities = set(skill_quality_list)

    # 5. If only 'abort' exists, return 'abort'.
    if unique_qualities == {"abort"}:
        return "abort"
    elif unique_qualities == {"smooth"}:
        return "smooth"
    # 4. If 'fail' exists, return 'fail'.
    elif "N/A" in unique_qualities:
        return "N/A"
    elif "smooth" in unique_qualities or "corrected" in unique_qualities:
        return "corrected"
    elif "fail" in unique_qualities:
        return "fail"
    else:
        raise ValueError(f"Invalid skill quality list: {skill_quality_list}")


class LeRobotDatasetRecorder:
    def __init__(
        self,
        robot_type: str,  # Use this to determine the task setup config.
        root: str | None = None,
        use_videos: bool = True,
        image_writer_threads: int = 16,
        video_encode_method: str = "cv2",
        skill_config_path: str | None = None,  # TODO: Change this to task_graph_id.
        skill_library_path: str | None = None,
        dora_graph_path: str | None = None,
        # resume_path: str | None = None,
        collector_name: str = "N/A",
        use_audio: bool = False,
        use_depth: bool = False,
        use_logging_say: bool = False,
        send_instruction: bool = False,
        task_id: str = "",
        fps: int = 30,
        repo_id: str = "dataset/unamed_dataset",
        live_upload: bool = True,
        bucket_name: str = "cn-dataset",
        dual_write: bool = False,
    ):
        """Manages the recording logics of a LeRobot dataset during data collection.

        Args:
            robot_type (str): The name of the robot. Defaults to "xarm_wsg".
            image_writer_threads (int): The number of threads for image writing. Defaults to 16.
            video_encode_method (str): The method for video encoding. Defaults to "ffmpeg".
            dataset_config (str | None): The path to the dataset config file. Defaults to None.
            skill_library_path (str | None): The path to the grounded skill. Defaults to None.
            resume_path (str | None): The path to the resume file. Defaults to None.
            collector_name (str): The name of the collector. Defaults to "N/A".
            use_audio (bool): Whether to use audio. Defaults to False.
            use_logging_say (bool): Whether to use logging say. Defaults to False.
            send_instruction (bool): Whether to send instruction. Defaults to False.
            live_upload (bool): Whether to enable live upload to object storage. Defaults to True.
            dual_write (bool): If True, simultaneously write two datasets:
                - Joint-based: action = joint delta (7) + gripper (1) = 8 dims per arm
                - Pose-based: action = xyz (3) + rotation_6d (6) + gripper (1) = 10 dims per arm
        """
        self.robot_type = robot_type
        self.image_writer_threads = image_writer_threads
        self.video_encode_method = video_encode_method
        self.collector_name = collector_name
        self.use_audio = use_audio
        self.use_logging_say = use_logging_say
        self.use_depth = use_depth
        # Get dora graph path from environment
        self.dora_graph_path = dora_graph_path
        self.human_interference_mode = False
        self.send_instruction = send_instruction
        self.log(
            f"[{robot_type}_recorder] DORA_GRAPH_PATH from env: {self.dora_graph_path}"
        )

        # Resolve absolute path. TODO: Make this a util function.
        if self.dora_graph_path and skill_config_path:
            # If path is relative, resolve it
            self.dora_graph_path = parse_dora_graph_path(
                self.dora_graph_path, skill_config_path
            )
        self.log(
            f"[{robot_type}_recorder] Final dora_graph_path: {self.dora_graph_path}"
        )

        # Initialize dataset parameters
        self.task_id = task_id

        # Initialize task setup config from the robot type used.
        self.task_setup_config = RobotSetupConfig.get_task_config(robot_type)
        self.log(f"[dataset_recorder] Using task setup from {robot_type}.")

        self.raw_features = {
            **self.task_setup_config.sensor_features,
            **self.task_setup_config.actions,
        }  # To reshape the flattened sensor data.
        self.sensor_preprocessor = (
            self.task_setup_config.data_transform.sensor_preprocessor
        )  # To preprocess the sensor data.

        # Dual-writer mode: simultaneously record joint-based and pose-based actions.
        self.dual_write = dual_write
        if self.dual_write:
            self.raw_features_pose = {
                **self.task_setup_config.sensor_features,
                **self.task_setup_config.robot.pose_actions,
            }  # Pose-based raw features: action = xyz(3) + rotation_6d(6) + gripper(1)
            self.log("[dataset_recorder] Dual-writer mode enabled: joint + pose actions.")

        # Initialize recording state
        self.episode_start = False
        # self.terminate_episode = False
        self.episode_count = 0
        self.episode_saved = 0
        self.episode_frame_count = 0

        # ==============================
        # Define chunk labels
        # ==============================
        # 1. Skill labels
        self.episode_skill_labels = {
            "skill_sequence": [],
            "skill_quality": [],
            "breakpoints": [],
        }
        # ==============================
        # End of chunk labels
        # ==============================

        # Log current skill id and skill instruction.
        self.current_skill_id = None
        self.current_skill_instruction = None
        if self.send_instruction:
            self.data_collection_instruction = "Preset"

        # Generate the dataset.
        # TODO: Rename this to skill config.
        # TODO: In the future, use task_id to identify the skill conbination.
        # Also need to get rid of the skill components in the recorder.
        if isinstance(skill_config_path, str):
            with open(skill_config_path, "r", encoding="utf-8") as f:
                self.skill_config = yaml.safe_load(f)
        else:
            self.skill_config = {}  # Initialize as empty dict if no config
        self.skill_ids = self.skill_config.get("skill_ids", [])

        assert skill_library_path is not None
        self.skill_library_path = skill_library_path

        if root is not None and (os.path.exists(root) or is_lakefs_path(root)):
            # Resuming from a previous dataset.
            print(f"[{self.robot_type}_recorder] Resuming from: {root}")
            # Don't convert LakeFS paths to Path objects as it corrupts the URL format
            if is_lakefs_path(root):
                self.root = root  # Keep as string for LakeFS paths
            else:
                self.root = Path(root)  # Convert to Path for local paths
            # For LakeFS paths, we need local_files_only=False to enable resume
            local_files_only = not is_lakefs_path(root)
            self.dataset = LeRobotDatasetManager(
                repo_id,
                self.root,
                local_files_only=local_files_only,
                tolerance_s=1e-3,
                debug_sampling=True,
                video_encode_method=self.video_encode_method,
                skill_sequence=self.skill_ids,
                skill_library_path=self.skill_library_path,
                task_id=self.task_id,
                live_upload=live_upload,
            )
            self.dataset.start_image_writer(num_threads=self.image_writer_threads)
            self.episode_saved = self.dataset.meta.info["total_episodes"]
            self.episode_count = self.episode_saved
            self.log(
                f"[{self.robot_type}_recorder] Resuming from: {self.root} with {self.episode_saved} episodes saved."
            )

            # Create/resume the pose-based dataset for dual-writer mode.
            if self.dual_write:
                pose_root = str(self.root) + "_pose"
                self.root_pose = (
                    pose_root if is_lakefs_path(str(self.root)) else Path(pose_root)
                )
                pose_exists = is_lakefs_path(pose_root) or os.path.exists(pose_root)
                if pose_exists:
                    # Resume an existing pose-based dataset.
                    self.dataset_pose = LeRobotDatasetManager(
                        repo_id + "_pose",
                        self.root_pose,
                        local_files_only=local_files_only,
                        tolerance_s=1e-3,
                        debug_sampling=True,
                        video_encode_method=self.video_encode_method,
                        skill_sequence=self.skill_ids,
                        skill_library_path=self.skill_library_path,
                        task_id=self.task_id,
                        live_upload=live_upload,
                    )
                    self.dataset_pose.start_image_writer(
                        num_threads=self.image_writer_threads
                    )
                    self.log(
                        f"[{self.robot_type}_recorder] Resuming pose dataset from: {self.root_pose}."
                    )
                else:
                    # The pose dataset does not exist yet: create a new one.
                    pose_dataset_features = self._build_pose_dataset_features()
                    self.dataset_pose = LeRobotDatasetManager.create(
                        repo_id=repo_id + "_pose",
                        fps=fps,
                        root=self.root_pose,
                        use_videos=use_videos,
                        robot_type=robot_type,
                        features=pose_dataset_features,
                        use_depth=self.use_depth,
                        image_writer_threads=self.image_writer_threads,
                        video_encode_method=self.video_encode_method,
                        skill_sequence=self.skill_ids,
                        skill_library_path=self.skill_library_path,
                        dora_graph_path=self.dora_graph_path,
                        task_id=self.task_id,
                        live_upload=live_upload,
                        bucket_name=bucket_name,
                    )
                    self.log(
                        "[dataset_recorder] Pose-based dataset created for the resumed session."
                    )
        else:
            self.root = Path(
                DEFAULT_DATASET_ROOT.format(time.strftime("%Y-%m-%d_%H-%M-%S"))
            )
            dataset_features = convert_feature_meta_to_lerobot_features(
                self.task_setup_config.dataset_features
            )
            self.log(f"[dataset_recorder] dataset_features: {dataset_features}")
            self.dataset = LeRobotDatasetManager.create(
                repo_id=repo_id,
                fps=fps,
                root=self.root,
                use_videos=use_videos,
                robot_type=robot_type,
                features=dataset_features,
                use_depth=self.use_depth,
                image_writer_threads=self.image_writer_threads,
                video_encode_method=self.video_encode_method,
                skill_sequence=self.skill_ids,
                skill_library_path=self.skill_library_path,
                dora_graph_path=self.dora_graph_path,  # Udpate: Graph logging.
                task_id=self.task_id,
                live_upload=live_upload,
                bucket_name=bucket_name,
            )
            # - if episode_count = episode_saved + 1 , a new episode is started and yet to be saved.
            # - if episode_count = episode_saved, the dataset is ready to be saved.
            self.episode_saved = 0  # Number of episodes saved.
            self.episode_count = 0  # Number of epsiode started.

            # Create pose-based dataset for dual-writer mode.
            if self.dual_write:
                self.root_pose = Path(
                    str(self.root) + "_pose"
                )
                pose_dataset_features = self._build_pose_dataset_features()
                self.log(f"[dataset_recorder] pose_dataset_features: {pose_dataset_features}")
                self.dataset_pose = LeRobotDatasetManager.create(
                    repo_id=repo_id + "_pose",
                    fps=fps,
                    root=self.root_pose,
                    use_videos=use_videos,
                    robot_type=robot_type,
                    features=pose_dataset_features,
                    use_depth=self.use_depth,
                    image_writer_threads=self.image_writer_threads,
                    video_encode_method=self.video_encode_method,
                    skill_sequence=self.skill_ids,
                    skill_library_path=self.skill_library_path,
                    dora_graph_path=self.dora_graph_path,
                    task_id=self.task_id,
                    live_upload=live_upload,
                    bucket_name=bucket_name,
                )
                self.log("[dataset_recorder] Pose-based dataset created successfully.")
        # Initialize audio recorder if needed
        if self.use_audio:
            from robot_common.dora_nodes.sensors.microphone.mic_usb_node import (
                AudioRecorder,
            )

            self.log(f"[{self.robot_type}_recorder] Using audio recorder.")
            self.audio_folder = self.dataset.root / "audio"
            os.makedirs(self.audio_folder, exist_ok=True)
            self.audio_recorder = AudioRecorder()

        if self.use_depth:
            # This should be handled by the dataset manager.
            self.depth_folder = self.dataset.root / "depth"
            os.makedirs(self.depth_folder, exist_ok=True)

    @property
    def pending_save_episode(self):
        if self.episode_count != self.episode_saved:
            assert self.episode_count == self.episode_saved + 1, (
                f"Episode count {self.episode_count} is not equal to episode saved {self.episode_saved} + 1."
            )
            return True
        else:
            return False

    def _build_pose_dataset_features(self) -> Dict[str, Dict[str, Any]]:
        """Build LeRobot dataset features for the pose-based action dataset.
        
        The pose dataset uses the same observation features as the joint dataset,
        but replaces action features with pose-based ones (xyz + rotation_6d + gripper).
        """
        from robot_common.data_transform.utils import (
            transform_feature_meta,
        )
        # Build sensor_features with pose actions instead of joint actions.
        pose_sensor_features = {
            **{k: v for k, v in self.task_setup_config.sensor_features.items()
               if not k.startswith("action")},
            **self.task_setup_config.robot.pose_actions,
        }
        # Apply the same sensor_preprocessor transform to get dataset features.
        pose_dataset_features = transform_feature_meta(
            pose_sensor_features,
            self.task_setup_config.data_transform.sensor_preprocessor,
            is_tensor=False,
        )
        return convert_feature_meta_to_lerobot_features(pose_dataset_features)

    def _build_pose_action_obs_dict(self, obs_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Build an obs_dict for the pose-based dataset.
        
        Constructs pose actions from ee_pose + gripper observations:
        - action_left  = concat(observation_states_ee_pose_left,  observation_states_gripper_left)  → (10,)
        - action_right = concat(observation_states_ee_pose_right, observation_states_gripper_right) → (10,)
        - action_chassis is kept as-is.
        """
        from robot_common.constants import (
            ACTION_PREFIX, LEFT_SUFFIX, RIGHT_SUFFIX,
            OBS_STATE_POSE, OBS_STATE_PREFIX,
        )
        pose_obs_dict = obs_dict.copy()

        for side, suffix in [("left", LEFT_SUFFIX), ("right", RIGHT_SUFFIX)]:
            action_key = f"{ACTION_PREFIX}_{suffix}"
            ee_pose_key = f"{OBS_STATE_POSE}_{suffix}"
            gripper_key = f"{OBS_STATE_PREFIX}_gripper_{suffix}"

            if ee_pose_key in obs_dict and gripper_key in obs_dict:
                pose_action = np.concatenate([
                    obs_dict[ee_pose_key].flatten(),
                    obs_dict[gripper_key].flatten(),
                ]).astype(np.float32)
                pose_obs_dict[action_key] = pose_action

        return pose_obs_dict

    def toggle_human_interference_mode(self):
        self.human_interference_mode = not self.human_interference_mode

    def add_frame(self, obs_dict: Dict[str, np.ndarray]):
        """Add a frame to the current episode. Writes to both datasets in dual-write mode."""
        if not self.episode_start:
            return

        # --- Write to joint-based dataset (original behavior) ---
        joint_obs_dict = obs_dict.copy()
        for key in joint_obs_dict.keys():
            if key in self.raw_features:
                joint_obs_dict[key] = joint_obs_dict[key].reshape(self.raw_features[key].shape)
        joint_obs_dict = self.sensor_preprocessor(joint_obs_dict)
        joint_obs_dict["task_id"] = str(self.task_id)
        assert self.current_skill_id is not None
        if self.human_interference_mode:
            joint_obs_dict["skill_id"] = str(self.current_skill_id) + "_recover"
        else:
            joint_obs_dict["skill_id"] = str(self.current_skill_id)
        self.dataset.add_frame(joint_obs_dict)

        # --- Write to pose-based dataset (dual-write mode) ---
        if self.dual_write:
            pose_obs_dict = self._build_pose_action_obs_dict(obs_dict)
            for key in pose_obs_dict.keys():
                if key in self.raw_features_pose:
                    pose_obs_dict[key] = pose_obs_dict[key].reshape(self.raw_features_pose[key].shape)
            pose_obs_dict = self.sensor_preprocessor(pose_obs_dict)
            pose_obs_dict["task_id"] = str(self.task_id)
            if self.human_interference_mode:
                pose_obs_dict["skill_id"] = str(self.current_skill_id) + "_recover"
            else:
                pose_obs_dict["skill_id"] = str(self.current_skill_id)
            self.dataset_pose.add_frame(pose_obs_dict)

        self.episode_frame_count += 1

    def add_skill_breakpoint(self, quality: str = "smooth"):
        if self.episode_frame_count == 0:
            # Handle the exception of no frame recorded for the first skill,
            # Then we make the new skill as the first skill.
            self.episode_skill_labels["skill_sequence"] = [self.current_skill_id]
            self.log(
                "No frame recorded for previous skill, Setting the new skill as the first skill."
            )
        else:
            # Append the next skill to the skill sequence.
            self.episode_skill_labels["skill_sequence"].append(self.current_skill_id)
            # Label the previous skill.
            self.episode_skill_labels["breakpoints"].append(self.episode_frame_count)
            self.episode_skill_labels["skill_quality"].append(
                quality
            )  # TODO (C.C): handle skill status internally

    def set_current_skill(self, skill_id: str, skill_instruction: str):
        """Set the current skill ID."""
        # if self.current_skill_id == skill_id:
        #     self.current_skill_instruction = skill_instruction
        #     return
        self.current_skill_id = skill_id
        self.current_skill_instruction = skill_instruction

        if self.episode_start:
            self.add_skill_breakpoint()
            self.log(f"{skill_instruction}")
        else:
            # Recording is not started, so here we set the initial skill id.
            if not self.pending_save_episode:
                self.log(f"Set initial skill: {skill_instruction}")
                self.episode_skill_labels["skill_sequence"] = [skill_id]

    def toggle_recording(self) -> bool:
        """Toggle recording state and handle episode start/stop."""
        if not self.episode_start:
            # Handle post-recording sanity checks.
            if self.pending_save_episode:
                # Potentially an unsaved episode.
                self.log(
                    f"Episode {self.episode_count} is not saved. Please label and save it."
                )
                self.episode_start = False
                return self.episode_start

            # Handle pre-recording sanity checks.
            if len(self.episode_skill_labels["skill_sequence"]) == 0:
                self.log(
                    "No initial skill id set. Please set the initial skill id first."
                )
                self.episode_start = False
                return self.episode_start
            assert len(self.episode_skill_labels["skill_sequence"]) == 1, (
                f"Initial skill id is not set. Current skill label: {self.episode_skill_labels}"
            )
            assert (
                self.episode_skill_labels["skill_sequence"][0] == self.current_skill_id
            ), (
                f"Initial skill id is not set. Current skill label: {self.episode_skill_labels}"
            )
            assert len(self.episode_skill_labels["skill_quality"]) == 0, (
                f"Current skill label: {self.episode_skill_labels}"
            )
            assert len(self.episode_skill_labels["breakpoints"]) == 0, (
                f"Current skill label: {self.episode_skill_labels}"
            )

            self.episode_count += 1  # Record number of episodes, not index of episodes.
            if self.use_audio:
                self.audio_recorder.start()
            self.log(
                f"Episode {self.episode_count - 1} started. {self.current_skill_instruction}"
            )
            self.episode_start = True
        elif self.episode_start:
            if self.episode_frame_count == 0:
                self.log("No frame recorded, aborting the episode.")
                self.episode_start = False
                self._abort_episode()
            else:
                self.log(
                    f"Episode {self.episode_count - 1} stopped, label the episode and save it."
                )
                self.episode_start = False
            if self.use_audio:
                self.audio_recorder.stop_recording()
        return self.episode_start

    def _abort_episode(self):
        assert self.pending_save_episode, "No episode to abort, should not happen."
        self.dataset._wait_image_writer()
        self.dataset.clear_episode_buffer()
        if self.dual_write:
            self.dataset_pose._wait_image_writer()
            self.dataset_pose.clear_episode_buffer()
        chunk = self.dataset.meta.get_episode_chunk(self.episode_count)
        if self.use_audio:
            # TODO: Move this inside of the dataset_manager!
            audio_file_path = (
                self.audio_folder
                / f"chunk_{chunk:03d}"
                / f"episode_{self.episode_count:06d}.wav"
            )
            if audio_file_path.exists():
                os.remove(audio_file_path)
                self.log(
                    f"[{self.robot_type}_recorder] Deleted audio file: {audio_file_path}"
                )
        if self.use_depth:
            for depth_key in SVO2_DIR_MAP.keys():
                depth_file_path = (
                    self.depth_folder
                    / f"chunk_{chunk:03d}"
                    / depth_key
                    / f"episode_{self.episode_count:06d}.svo2"
                )
                if depth_file_path.exists():
                    os.remove(depth_file_path)
                    self.log(
                        f"[{self.robot_type}_recorder] Deleted depth data: {depth_file_path}"
                    )
        self.episode_count -= 1
        self.episode_frame_count = 0
        self.episode_skill_labels = {
            "skill_sequence": [],
            "skill_quality": [],
            "breakpoints": [],
        }

    def save_episode(self, quality: str, add_meta: Dict[str, any] = None):
        assert quality in DatasetEpisodeQuality._value2member_map_, (
            f"Invalid quality: {quality}. Valid qualities: {DatasetEpisodeQuality._value2member_map_.keys()}"
        )
        """Save the current episode with the given status."""
        if not self.episode_start and self.pending_save_episode:
            # There is an episode to save.
            if self.episode_frame_count == 0:
                # If no frame is recorded, abort the episode.
                self._abort_episode()
                self.log("No frame recorded.")
            elif quality == DatasetEpisodeQuality.ABORT:
                # If the episode is labeled as aborted, abort the episode.
                self.log(f"Episode {self.episode_count - 1} aborted.")
                self._abort_episode()
            else:
                # If the episode is valid, save the episode.
                self.episode_skill_labels["skill_quality"].append(quality)

                # Determine the quality of the entire episode.
                episode_quality = get_episode_quality(
                    self.episode_skill_labels["skill_quality"]
                )

                # Prepare additional metadata.
                additional_metadata = {
                    "robot_type": self.robot_type,
                    "quality": episode_quality,
                    "collector_name": self.collector_name,
                    "collection_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "frame_labels": {
                        "skill": self.episode_skill_labels,
                    },
                }
                if add_meta is not None:
                    additional_metadata.update(add_meta)
                self.additional_metadata = additional_metadata

                # Save the episode.
                save_status = self.dataset.save_episode(
                    self.task_id,
                    encode_videos=False,
                    additional_metadata=additional_metadata,
                )

                # Save to pose dataset in dual-write mode.
                if self.dual_write:
                    pose_save_status = self.dataset_pose.save_episode(
                        self.task_id,
                        encode_videos=False,
                        additional_metadata=additional_metadata,
                    )
                    if not pose_save_status:
                        self.log(
                            f"Episode {self.episode_count - 1} failed to save to pose dataset."
                        )

                # If the episode is not saved, clear the episode buffer and decrement the episode count.
                if not save_status:
                    self.log(
                        f"Episode {self.episode_count - 1} failed to save, aborting."
                    )
                    self._abort_episode()
                    self.log(f"Error saving episode {self.episode_count - 1} aborted.")
                else:
                    # TODO: May move these to the dataset class?
                    if self.use_audio:
                        chunk = self.dataset.meta.get_episode_chunk(
                            self.episode_count - 1
                        )
                        audio_chunk_dir = self.audio_folder / f"chunk_{chunk:03d}"
                        audio_chunk_dir.mkdir(exist_ok=True)
                        audio_file_path = (
                            audio_chunk_dir
                            / f"episode_{self.episode_count - 1:06d}.wav"
                        )
                        self.audio_recorder.save(audio_file_path)
                        self.log(
                            f"[{self.robot_type}_recorder] Audio saved to {audio_file_path}"
                        )

                    if self.use_depth:
                        chunk = self.dataset.meta.get_episode_chunk(
                            self.episode_count - 1
                        )
                        depth_chunk_dir = self.depth_folder / f"chunk_{chunk:03d}"
                        depth_chunk_dir.mkdir(exist_ok=True)
                        for key, svo2_dir in SVO2_DIR_MAP.items():
                            # Get the latest svo2 file from the source directory
                            assert svo2_dir.exists(), (
                                f"Depth data folder {svo2_dir} does not exist."
                            )
                            svo2_files = [
                                f for f in svo2_dir.iterdir() if f.suffix == ".svo2"
                            ]
                            # get latest svo2 file in the corresponding key folder.
                            latest_svo2 = max(
                                svo2_files, key=lambda x: x.stat().st_ctime
                            )
                            # source_path = svo2_dir / latest_svo2
                            # Create destination path with 6-digit episode number in the chunk directory
                            dest_path = depth_chunk_dir / key
                            if not dest_path.exists():
                                dest_path.mkdir(exist_ok=True)
                            # Copy the file
                            shutil.move(
                                latest_svo2,
                                dest_path
                                / f"episode_{self.episode_count - 1:06d}.svo2",
                            )
                            self.log(
                                f"[{self.robot_type}_recorder] Depth data {key} saved to {dest_path}"
                            )

                    self.episode_saved += 1
                    assert not self.pending_save_episode, (
                        "No episode to save, should not happen."
                    )
                    self.log(
                        f"Episode {self.episode_count - 1} saved, labeled as {quality}."
                    )
                    self.episode_frame_count = 0
                    self.episode_skill_labels = {
                        "skill_sequence": [],
                        "skill_quality": [],
                        "breakpoints": [],
                    }
                    # Reset the episode state and labels.
        else:
            # Handle no episode to save.
            self.log("No episode to save.")

    def cleanup(self):
        """
        Clean up resources and save any episode pending to be saved / unlabelled.
        """
        self.episode_start = False
        if self.pending_save_episode:
            self._abort_episode()
            self.log(f"Episode {self.episode_saved} saved but unlabelled.")
        if self.use_audio:
            # Terminate the audio encoder.
            self.audio_recorder.close()
        time.sleep(1)
        if self.use_depth:
            # Remove the depth caching folder.
            for _, svo2_dir in SVO2_DIR_MAP.items():
                shutil.rmtree(svo2_dir)
        # Clean up pose dataset in dual-write mode.
        if self.dual_write:
            self.dataset_pose._wait_image_writer()
            self.log(f"[{self.robot_type}_recorder] Pose dataset cleaned up.")
        self.log(f"Total Episodes saved: {self.episode_saved}")

    # def log(self, message: str):
    #     """
    #     Logging method for the three components: instruction, logging, and say.
    #     """
    #     print(f"[{self.robot_type}_recorder] {message}")
    #     if self.send_instruction:
    #         self.data_collection_instruction = message
    #     if self.use_logging_say:
    #         log_say(message, play_sounds=True)
    def log(self, message: str):
        """
        Logging method for the three components: instruction, logging, and say.
        """
        # Write logs to both stdout and stderr, and flush immediately
        # so they appear in all terminals / log collectors in real time.
        line = f"[{self.robot_type}_recorder] {message}"
        print(line, flush=True)
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
        if self.send_instruction:
            self.data_collection_instruction = message
        if self.use_logging_say:
            log_say(message, play_sounds=True)
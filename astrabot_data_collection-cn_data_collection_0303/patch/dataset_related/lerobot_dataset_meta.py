"""
Author: Adapted from LeRobotDataset
Date: 2025-01-14 15:47:06
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2026-01-14 06:38:15
FilePath: /policy_learning/external/robot_common/dataset/lerobot_dataset_meta.py
Description:
"""

import logging
import random
from collections import Counter

# import tempfile
from functools import cached_property
from pathlib import Path
from typing import Dict, Any, List, Optional, TYPE_CHECKING
import os
import yaml

if TYPE_CHECKING:
    from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig
from robot_common.constants import (
    OBS_STATE_PREFIX,
    OBS_STATE_FLAT,
    ACTION_PREFIX,
    OBS_STATE_POSE,
)
from robot_common.skills.skill_metadata import (
    SkillMetadata,
)  # TODO(code): correct this.
from robot_common.data_types import DatasetEpisodeQuality
from huggingface_hub import snapshot_download
from robot_common.dataset.dataset_utils.utils import (
    # Rule: define the constants in the utils file.
    DEFAULT_FEATURES,
    ENV_METADATA_PATH,
    EPISODES_PATH,
    INFO_PATH,
    TASKS_PATH,
    STATS_PATH,
    SKILLS_PATH,
    serialize_dict,
    append_jsonlines,
    create_empty_dataset_info,
    get_hub_safe_version,
    load_episodes,
    load_info,
    load_stats,
    load_tasks,
    load_env_meta,
    write_json,
    write_jsonlines,
    load_skill_ids,
    load_skills_metadata,
    update_grounded_skills,
    load_prompt_augmentations,
    load_action_stats,
    load_extra_stats,
)
from robot_common.dataset.dataset_utils.video_utils import (
    get_video_info,
)
import shutil
from robot_common.utils.lakefs_utils import is_lakefs_path, setup_lakefs_resume

if TYPE_CHECKING:
    from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig



CODEBASE_VERSION = "v2.0"
LEROBOT_HOME = Path(
    os.getenv("LEROBOT_HOME", "~/.cache/huggingface/lerobot")
).expanduser()


class LeRobotDatasetMetadata:
    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        local_files_only: bool = False,
        # TODO: these should formatted as some update_skill method.
        # skill_sequence: list[str] | None = None,
        # skill_library_path: str | None = None,
        load_skill_metadata: bool = False,
        meta_dict: Optional[Dict[str, Any]] = None,
        original_root: str | Path | None = None,  # For LakeFS handling
        force_cache_sync: bool = False,
    ):
        """Metadata for a LeRobotDataset.

        Args:
            repo_id (str): Hugging Face repository ID, e.g. "qtus/reach_tape_xarm"
            root (str | Path | None, optional): Path to the dataset on disk. Defaults to None.
            local_files_only (bool, optional): If `True`, avoid downloading the file and
                return the path to the local cached file if it exists.
            load_skills (bool): If `True`, load the skill metadata from the dataset.
            force_cache_sync (bool, optional): Flag to sync and refresh local files first.
                If True, will force redownload of metadata. Defaults to False.
        """
        if meta_dict is not None:
            self.info = meta_dict["info"]
            self.stats = meta_dict["stats"]
            self.tasks = meta_dict["tasks"]
            self.episodes = meta_dict["episodes"]
            self.prompt_augmentations = meta_dict["prompt_augmentations"]
            self.action_stats = meta_dict["action_stats"]
            self.env_meta = meta_dict["env_meta"]
            self.skills = {}

            if load_skill_metadata:
                for skill in meta_dict["skills"]:
                    self.skills[skill["skill_id"]] = SkillMetadata.from_dict(skill)
        else:
            self.repo_id = repo_id  # something like "qtus/reach_tape_xarm"
            self.original_root = original_root
            self.local_files_only = local_files_only
            self.lakefs_info = (
                None  # Will store LakeFS information if using LakeFS path
            )
            # print(f"original_root: {original_root}")
            # Handle LakeFS paths
            if is_lakefs_path(str(original_root)):
                print(f"Setting up LakeFS resume from: {original_root}")
                # Create a temporary local directory for LakeFS files
                local_temp_root = Path(LEROBOT_HOME / "lakefs_cache" / repo_id)
                # Download metadata from LakeFS to the temporary directory
                self.lakefs_info = setup_lakefs_resume(
                    str(original_root), local_temp_root
                )
                self.root = local_temp_root  # Use the local cache directory
                print(f"Using local temporary directory: {self.root}")

                # Debug: Check what files were downloaded
                print(f"DEBUG: Checking contents of {self.root}")
                if self.root.exists():
                    print(f"DEBUG: Root directory exists")
                    for item in self.root.rglob("*"):
                        print(f"DEBUG: Found file/dir: {item}")
                else:
                    print(f"DEBUG: Root directory does not exist!")

                # Check specifically for meta directory and info.json
                meta_dir = self.root / "meta"
                info_file = meta_dir / "info.json"
                print(f"DEBUG: Meta directory exists: {meta_dir.exists()}")
                print(f"DEBUG: Info file exists: {info_file.exists()}")
                if meta_dir.exists():
                    print(f"DEBUG: Contents of meta directory:")
                    for item in meta_dir.iterdir():
                        print(f"DEBUG: Meta file: {item}")
            else:
                # Standard local path handling
                self.root = Path(root) if root is not None else LEROBOT_HOME / repo_id

            try:  # TODO(zhexin): use a streaming logic to load the metadata.
                if force_cache_sync:
                    raise FileNotFoundError
                self.info = load_info(self.root)  # Dataset info
                self.stats = load_stats(self.root)  # Data stats for normalization
                self.tasks = load_tasks(self.root)  # Tasks
                self.episodes = load_episodes(self.root)  # Episodes
            except (FileNotFoundError, NotADirectoryError):
                # If force_cache_sync is True or files don't exist, pull from repo
                (self.root / "meta").mkdir(exist_ok=True, parents=True)
                self.pull_from_repo(allow_patterns="meta/")
                # Now load the metadata after pulling
                self.info = load_info(self.root)  # Dataset info
                self.stats = load_stats(self.root)  # Data stats for normalization
                self.tasks = load_tasks(self.root)  # Tasks
                self.episodes = load_episodes(self.root)  # Episodes

            # self.skill_ids = load_skill_ids(self.root)  # load list of skill identifiers.
            # # Update additional grounded skills if provided
            # if skill_sequence is not None and skill_library_path is not None:
            #     # TODO: What if the skill is already in the dataset?
            #     self.skill_ids = update_grounded_skills(
            #         root=self.root,
            #         skills=self.skill_ids,
            #         skill_sequence=skill_sequence,
            #         skill_library_path=skill_library_path,
            #     )

            self.skill_ids = load_skill_ids(self.root)
            logging.info(f"[LeRobotDatasetMetadata] Skill ids: {self.skill_ids}")
            self.skills = {}
            if load_skill_metadata:
                # If training involves skills, load the skill metadata from the dataset.
                # For data collection we don't quite need to load the skill meta, just the skill ids.
                self.skills = load_skills_metadata(self.root, self.skill_ids)
            logging.info(f"[LeRobotDatasetMetadata] Skills loaded: {self.skills}")
            logging.info(f"[LeRobotDatasetMetadata] Skill sequence: {self.skill_ids_sequence}")

            # Training related metadata
            # TODO: This needs to be refactored.
            self.task_augmentations = load_prompt_augmentations(self.root)
            self.action_stats = load_action_stats(self.root)
            self.extra_stats = load_extra_stats(self.root)
            self.env_meta = load_env_meta(
                self.root
            )  # only valid for simulation datasets.

    @cached_property
    def skill_ids_sequence(self) -> list[str]:
        """
        Get the skill ids sequence from the dataset.

        NOTE(stage_prediction): As we don't currently have a predefined skill sequence,
        we need to load the skill ids sequence from the episode metadata.
        """

        skills = self.info.get("skills")
        if skills is not None:
            num_skills = len(skills)  # Expected number of skills in the dataset.
            for episode in self.episodes:
                # Fine the first smooth episode with the expected number of skills,
                # Use as the skill ids sequence.
                quality = episode.get("quality", None)
                if quality is not None and quality == DatasetEpisodeQuality.SMOOTH.value:
                    this_episode_skills = episode["frame_labels"]["skill"]["skill_sequence"]
                    if len(this_episode_skills) == num_skills:
                        return this_episode_skills
        else:
            # If the dataset does not have the skills information,
            # We iterate through all the smooth episodes, use the sequence of skills that most of the episodes agree on.
            sequence_counter: Counter[tuple[str, ...]] = Counter()

            for episode in self.episodes:
                quality = episode.get("quality")
                if quality is None or quality != DatasetEpisodeQuality.SMOOTH.value:
                    continue

                frame_labels = episode.get("frame_labels", {})
                skill_info = frame_labels.get("skill", {})
                skill_sequence = skill_info.get("skill_sequence")
                if not skill_sequence:
                    continue

                sequence_counter[tuple(skill_sequence)] += 1

            if not sequence_counter:
                logging.warning(
                    "No smooth episodes with skill annotations found; returning empty skill sequence."
                )
                return []

            most_common_sequence, _ = sequence_counter.most_common(1)[0]
            return list(most_common_sequence)

    def update_skills(self, skill_sequence: list[str], skill_library_path: str):
        """
        Update the skill ids and grounded skill files in the dataset if there is any change.
        """
        if skill_sequence is not None and skill_library_path is not None:
            self.skill_ids = update_grounded_skills(
                root=self.root,
                skills=self.skill_ids,
                skill_sequence=skill_sequence,
                skill_library_path=skill_library_path,
            )

    def pull_from_repo(
        self,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
    ) -> None:
        snapshot_download(
            self.repo_id,
            repo_type="dataset",
            revision=self._hub_version,
            local_dir=self.root,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            local_files_only=self.local_files_only,
        )

    @cached_property
    def _hub_version(self) -> str | None:
        # return (
        #     None
        #     if self.local_files_only
        #     else get_hub_safe_version(self.repo_id, CODEBASE_VERSION)
        # )
        return None

    @property
    def _version(self) -> str:
        """Codebase version used to create this dataset."""
        return self.info["codebase_version"]

    def get_data_file_path(self, ep_index: int) -> Path:
        ep_chunk = self.get_episode_chunk(ep_index)
        fpath = self.data_path.format(episode_chunk=ep_chunk, episode_index=ep_index)
        return Path(fpath)

    def get_video_file_path(self, ep_index: int, vid_key: str) -> Path:
        ep_chunk = self.get_episode_chunk(ep_index)
        fpath = self.video_path.format(
            episode_chunk=ep_chunk, video_key=vid_key, episode_index=ep_index
        )
        return Path(fpath)

    def get_episode_chunk(self, ep_index: int) -> int:
        return ep_index // self.chunks_size

    @property
    def data_path(self) -> str:
        """Formattable string for the parquet files."""
        # path to the parquet files that contain the low-dimensional data
        return self.info["data_path"]

    @property
    def video_path(self) -> str | None:
        """Formattable string for the video files."""
        # path to the video files that contain the high-dimensional data
        return self.info["video_path"]

    @property
    def robot_type(self) -> str | None:
        """Robot type used in recording this dataset."""
        # This is the robot type used in recording this dataset
        return self.info["robot_type"]

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        # This is the fps used during data collection
        return self.info["fps"]

    @property
    def features(self) -> dict[str, dict]:
        """All features contained in the dataset."""
        # This is the features contained in the dataset (observation, action, etc.)
        return self.info["features"]

    @property
    def features_keys(self) -> list[str]:
        """All features contained in the dataset."""
        # This is the features contained in the dataset (observation, action, etc.)
        return self.info["features"].keys()

    @property
    def state_keys(self) -> list[str]:
        """Keys to access state modalities."""
        # This is the keys to access state modalities
        # Support both hierarchical (observation_states_*) and flat (observation.state) patterns
        return [
            key for key in self.features.keys() 
            if key.startswith(OBS_STATE_PREFIX)
            or key.startswith(OBS_STATE_FLAT)  # TODO: What is the use of this?
        ]

    @property
    def pose_keys(self) -> list[str]:
        """Keys to access pose modalities."""
        # This is the keys to access pose modalities
        return [
            key
            for key in self.features.keys()
            # HACK: This is a hack for UMI stuff. Should be removed if tested not needed.
            if key.startswith(OBS_STATE_POSE) and "wrt" not in key
        ]

    # @property
    # def pose_repr(self) -> str:
    #     """Representation of pose modalities."""
    #     # This is the representation of pose modalities
    #     if len(self.pose_keys) == 0:
    #         return None
    #     return self.features[self.pose_keys[0]]["rep"]

    @property
    def action_keys(self) -> list[str]:
        """Keys to access action modalities."""
        # This is the keys to access action modalities
        return [
            key for key in self.features.keys() if key.startswith(ACTION_PREFIX)
        ]  # TODO: This is hardcoded for now.

    @property
    def action_features(self) -> dict[str, dict]:
        """Features for action modalities."""
        # This is the features for action modalities
        return {
            key: self.features[key]
            for key in self.features
            if key.startswith(ACTION_PREFIX)
        }

    # @property
    # def action_repr(self) -> str | None:
    #     """Representation of action modalities."""
    #     # This is the representation of action modalities
    #     for action_key in self.action_keys:
    #         rep = self.features[action_key].get("rep", None)
    #         if rep:
    #             return rep
    #     logging.warning("No action representation found in the dataset.")
    #     return None

    @property
    def image_keys(self) -> list[str]:
        """Keys to access visual modalities stored as images."""
        # This is the keys to access visual modalities stored as images
        return [key for key, ft in self.features.items() if ft["dtype"] == "image"]

    @property
    def video_keys(self) -> list[str]:
        """Keys to access visual modalities stored as videos."""
        # This is the keys to access visual modalities stored as videos
        return [key for key, ft in self.features.items() if ft["dtype"] == "video"]

    @property
    def depth_keys(self) -> list[str]:
        """Keys to access depth modalities."""
        # TODO: This is the keys to access depth modalities
        return [key for key, ft in self.features.items() if ft["dtype"] == "depth"]

    @property
    def visual_keys(self) -> list[str]:
        """Keys to access visual modalities (regardless of their storage method)."""
        # This is the keys to access visual modalities (regardless of their storage method)
        return [
            key
            for key, ft in self.features.items()
            if ft["dtype"] in ["video", "image"]
        ]

    @property
    def names(self) -> dict[str, list | dict]:
        """Names of the various dimensions of vector modalities."""
        # This is the names of the various dimensions of vector modalities
        return {key: ft["names"] for key, ft in self.features.items()}

    @property
    def shapes(self) -> dict:
        """Shapes for the different features."""
        # This is the shapes for the different features
        return {key: tuple(ft["shape"]) for key, ft in self.features.items()}

    @property
    def total_episodes(self) -> int:
        """Total number of episodes available."""
        # This is the total number of episodes available
        return self.info["total_episodes"]

    @property
    def total_frames(self) -> int:
        """Total number of frames saved in this dataset."""
        # This is the total number of frames saved in this dataset
        return self.info["total_frames"]

    @property
    def total_tasks(self) -> int:
        """Total number of different tasks performed in this dataset."""
        # This is the total number of different tasks performed in this dataset
        return self.info["total_tasks"]

    @property
    def total_envs(self) -> int:
        """Total number of different environments performed in this dataset."""
        return len(self.env_meta) if self.env_meta is not None else 0

    @property
    def is_simulation_dataset(self) -> bool:
        """Whether this is a simulation dataset."""
        return self.env_meta is not None

    @property
    def total_chunks(self) -> int:
        """Total number of chunks (groups of episodes)."""
        # This is the total number of chunks (groups of episodes)
        # chunk = ceil(episode_index / chunks_size)
        return self.info["total_chunks"]

    @property
    def chunks_size(self) -> int:
        """Max number of episodes per chunk."""
        # This is the max number of episodes per chunk
        return self.info["chunks_size"]

    @property
    def task_to_task_index(self) -> dict:
        """Map from task to task index."""
        # This is the map from task to task index in tasks.jsonl
        return {task: task_idx for task_idx, task in self.tasks.items()}

    def get_skill_metadata(self, skill_id: str) -> SkillMetadata:
        """Get the skill metadata for a given skill ID."""
        # This is the skill metadata for a given skill ID
        skill_yaml_path = self.root / SKILLS_PATH / f"{skill_id}.yaml"
        return SkillMetadata.from_yaml(skill_yaml_path)

    def get_quality_labels(self) -> Dict[str, List[int]]:
        """
        Aggregate episode indices by task status lablels.
        """
        quality_labels = {
            status: [] for status in DatasetEpisodeQuality._value2member_map_.keys()
        }
        for episode_dict in self.episodes:
            this_ep_label = episode_dict["quality"]
            quality_labels[this_ep_label].append(episode_dict["episode_index"])
        if len(quality_labels[DatasetEpisodeQuality.UNLABELLED.value]) > 0:
            logging.warning(
                f"There are {len(quality_labels[DatasetEpisodeQuality.UNLABELLED.value])} unlabelled episodes in the dataset."
            )
        return quality_labels

    def get_episode_quality_label(self, ep_index: int):
        """
        Get the task status label for a given episode index.
        """
        episode_dict = self.episodes[ep_index]
        assert ep_index == episode_dict["episode_index"], "Episode index does not match"
        # assert "quality" in episode_dict, "Quality is not in the episode dict"
        return episode_dict["quality"]

    def get_episode_labels(self, ep_index: int) -> Dict[str, Any]:
        """
        Get the labels for a given episode index.
        """
        return self.episodes[ep_index]

    def get_episode_frame_label(self, ep_index: int, label_key: str) -> List[str]:
        """
        Get selected frame labels for a given episode index.
        """
        return self.episodes[ep_index]["frame_labels"][label_key]

    def get_task_index(self, task: str) -> int:
        """
        Given a task in natural language, returns its task_index if the task already exists in the dataset,
        otherwise creates a new task_index.
        """
        task_index = self.task_to_task_index.get(task, None)
        return task_index if task_index is not None else self.total_tasks

    def get_task_description(
        self,
        task_index: int,
        use_augmentation: bool = True,
    ) -> str:
        """
        TODO(jihai): This is a temporary solution for task augmentation.
        Get the task description for a given task index.

        Args:
            task_index (int): The index of the task to get the description for.
            use_augmentation (bool): Whether to use augmented skill description.
            use_long_horizon (bool): Whether to use long horizon task augmentation,
                i.e. randomly use the full task description to replace the single-step description.
        Returns:
            str: The task description.
        """
        if use_augmentation and self.task_augmentations is not None:
            # Predefined augmentations for the task description.
            return random.choice(self.task_augmentations[str(task_index)])
        else:
            return self.tasks[task_index]

    def get_task_from_episode_metadata(
        self,
        ep_index: int,
        # use_augmentation: bool = True,
        # load_from_episodes: bool = False,
    ) -> str:
        """
        Get task description from the episode metadata's task field.

        Args:
            ep_index (int): The (real) index of the episode to get the task description for.
        Returns:
            str: The task description.
        """
        return self.episodes[ep_index]["tasks"][0]

    def get_skill_description(
        self,
        skill_id: str,
        use_augmentation: bool = False,
    ) -> str:
        """Get the skill description for a given skill ID."""
        # Strip any "_recover" suffixes (can appear multiple times)
        # e.g., "xarm_dual.place_item_on_location_23e7d825_recover_recover" -> "xarm_dual.place_item_on_location_23e7d825"
        clean_skill_id = skill_id
        if clean_skill_id.endswith("_recover"):
            clean_skill_id = clean_skill_id.rstrip("_recover")
        clean_skill_id = clean_skill_id.split(".")[-1]

        return self.skills[clean_skill_id].get_minimal_prompt(
            random_choice=use_augmentation
        )

    # def get_prompts_from_skill_sequence(
    #     self,
    #     skill_sequence: List[str],
    #     join_with: str = " ",
    #     clean_instruction: bool = True,
    # ) -> str:
    #     """ TODO: Udpate this method. Get prompts for a sequence of skills and join them together.

    #     Args:
    #         skill_sequence (List[str]): List of skill IDs to get prompts for
    #         join_with (str, optional): String to join the prompts with. Defaults to space.
    #         clean_instruction (bool, optional): Whether to clean instructions by removing angle brackets.

    #     Returns:
    #         str: The joined prompts for the skill sequence (it describes the all skills in long horizon dataset)
    #     """
    #     if not skill_sequence:
    #         return ""

    #     # Get dictionary of all skill descriptions
    #     skill_descriptions = self.get_skill_description(clean_instruction)

    #     # Get descriptions for each skill in the sequence
    #     prompts = []
    #     for skill_id in skill_sequence:
    #         if skill_id in skill_descriptions:
    #             prompts.append(skill_descriptions[skill_id])
    #         else:
    #             logging.warning(f"Skill ID '{skill_id}' not found in available skills")
    #             prompts.append(skill_id)

    #     return join_with.join(prompts)

    def get_env_index(self, env_meta: Dict[str, Any] | None) -> int:
        """
        Get the index of the simulation environment for a given episode.
        TODO: Test this.
        """
        if env_meta is None:
            return None
        for idx, saved_env_meta in self.env_meta.items():
            # logging.info(f"saved_env_meta: {saved_env_meta}")
            # logging.info(f"env_meta: {env_meta}")
            # logging.info(f"saved_env_meta == env_meta: {saved_env_meta == env_meta}")
            if saved_env_meta == env_meta:
                return idx
        return self.total_envs

    def get_env_meta(self, env_index: int) -> Dict[str, Any]:
        """
        Get the simulation environment metadata for a given index.
        """
        return self.env_meta[env_index]

    def get_episode_env_meta(self, episode_index: int) -> Dict[str, Any]:
        """
        Get the simulation environment metadata for a given episode.
        """
        env_index = self.episodes[episode_index]["env_index"]
        return self.env_meta[env_index]

    def save_episode(
        self,
        episode_index: int,
        episode_length: int,
        task: str,  # Modify
        task_index: int,  # Modify
        additional_metadata: Dict[str, Any] = {},
        env_index: int | None = None,
        env_metadata: Dict[str, Any] | None = None,
    ) -> None:
        """Append an episode to the dataset.

        Args:
            episode_index (int): Index of the episode to append. Used to determine the chunk.
            episode_length (int): Length of the episode to append.
            task (str): Task description to append. (if task_index matches an existing task, this is ignored)
            task_index (int): Index of the task to append.
            additional_metadata (Dict[str, Any]): Additional meta data such as skill_sequence, breakpoints, etc.
            env_metadata (Dict[str, Any] | None): The simulation environment metadata.
        """
        self.info["total_episodes"] += 1
        self.info["total_frames"] += episode_length

        # Update tasks, assign task index and update tasks.jsonl if not exists.
        if task_index not in self.tasks:
            self.info["total_tasks"] += 1
            self.tasks[task_index] = task
            task_dict = {
                "task_index": task_index,
                "task": task,
            }
            append_jsonlines(task_dict, self.root / TASKS_PATH)

        # Update env_meta, update env_metadata.jsonl if not exists.
        if env_metadata is not None:
            assert env_index is not None, "env_index must be provided"
            if env_index not in self.env_meta:
                self.env_meta[env_index] = env_metadata
                env_meta_dict = {
                    "env_index": env_index,
                    "env_args": env_metadata,
                }
                additional_metadata["env_index"] = env_index
                append_jsonlines(env_meta_dict, self.root / ENV_METADATA_PATH)

        chunk = self.get_episode_chunk(episode_index)
        if chunk >= self.total_chunks:
            self.info["total_chunks"] += 1

        self.info["splits"] = {"train": f"0:{self.info['total_episodes']}"}
        self.info["total_videos"] += len(self.video_keys)

        # Update skill statistics if skill information is present
        self._update_skill_statistics(additional_metadata, episode_length)

        write_json(self.info, self.root / INFO_PATH)

        episode_dict = {
            "episode_index": episode_index,
            "tasks": [task],
            "length": episode_length,
        }
        episode_dict.update(additional_metadata)
        self.episodes.append(episode_dict)
        append_jsonlines(episode_dict, self.root / EPISODES_PATH)

        # TODO(aliberts): refactor stats in save_episodes
        # TODO(dataset): Now the stats are not updated in save_episode.
        # image_sampling = int(self.fps / 2)  # sample 2 img/s for the stats
        # ep_stats = compute_episode_stats(episode_buffer, self.features, episode_length, image_sampling=image_sampling)
        # ep_stats = serialize_dict(ep_stats)
        # append_jsonlines(ep_stats, self.root / STATS_PATH)

    def save_info(self):
        # save current self.info to self.root / INFO_PATH
        write_json(self.info, self.root / INFO_PATH)

    def save_stats(self):
        # save current self.stats to self.root / STATS_PATH
        serialized_stats = serialize_dict(self.stats)
        write_json(serialized_stats, self.root / STATS_PATH)

    def save_tasks(self):
        # Convert tasks dict to list of dicts with task_index and task fields
        tasks_list = []
        for task_index, task in self.tasks.items():
            task_dict = {
                "task_index": task_index,
                "task": task,
            }
            tasks_list.append(task_dict)
        # Write as jsonlines where each line is a complete task entry
        write_jsonlines(tasks_list, self.root / TASKS_PATH)

    def save_env_meta(self):
        if self.env_meta is None or len(self.env_meta) == 0:
            return
        # save current self.env_meta to self.root / ENV_METADATA_PATH
        write_jsonlines(self.env_meta, self.root / ENV_METADATA_PATH)

    def save_episodes(self):
        # save current self.episodes to self.root / EPISODES_PATH
        # print("Saving episodes")
        # print(self.episodes)
        # print(self.root / EPISODES_PATH)
        write_jsonlines(self.episodes, self.root / EPISODES_PATH)

    def write_video_info(self) -> None:
        """
        Warning: this function writes info from first episode videos, implicitly assuming that all videos have
        been encoded the same way. Also, this means it assumes the first episode exists.
        """
        try:
            for key in self.video_keys:
                if not self.features[key].get("info", None):
                    video_path = self.root / self.get_video_file_path(
                        ep_index=0, vid_key=key
                    )
                    self.info["features"][key]["info"] = get_video_info(video_path)

            write_json(self.info, self.root / INFO_PATH)
        except Exception as e:
            logging.error(f"Error writing video info: {e}, skipping...")

    def _calculate_skill_frames(
        self, skill_sequence: List[str], breakpoints: List[int], episode_length: int
    ) -> Dict[str, int]:
        """
        Calculate frame count for each skill in an episode.

        Args:
            skill_sequence: List of skill_ids in order
            breakpoints: List of frame indices where skills transition
            episode_length: Total frames in episode

        Returns:
            Dict mapping skill_id to frame count in this episode
        """
        skill_frames = {}

        if not skill_sequence:
            return skill_frames

        # Handle single skill case (no breakpoints)
        if len(skill_sequence) == 1:
            skill_frames[skill_sequence[0]] = episode_length
            return skill_frames

        # Calculate frames for each skill
        start_frame = 0
        for i, skill_id in enumerate(skill_sequence):
            if i < len(breakpoints):
                # Not the last skill
                end_frame = breakpoints[i]
            else:
                # Last skill goes to end of episode
                end_frame = episode_length

            frames = end_frame - start_frame
            skill_frames[skill_id] = frames
            start_frame = end_frame

        return skill_frames

    def _update_skill_statistics(
        self, episode_metadata: Dict[str, Any], episode_length: int
    ) -> None:
        """
        Update skill statistics in info.json when saving an episode.

        This tracks:
        - episode_nums: Count of episodes containing each skill
        - num_of_frames: Total frames across all episodes for each skill

        Args:
            episode_metadata: Episode metadata containing frame_labels with skill info
            episode_length: Total frames in the episode
        """
        # Initialize skills dict in info if not exists
        if "skills" not in self.info:
            self.info["skills"] = {}

        # Extract skill information from episode metadata
        frame_labels = episode_metadata.get("frame_labels", {})
        skill_info = frame_labels.get("skill", {})
        skill_sequence = skill_info.get("skill_sequence", [])
        breakpoints = skill_info.get("breakpoints", [])

        if not skill_sequence:
            # No skills in this episode
            return

        # Load skill instructions for this episode's skills
        skill_id_to_instruction = {}
        for skill_id in skill_sequence:
            try:
                skill_yaml_path = self.root / SKILLS_PATH / f"{skill_id}.yaml"
                if skill_yaml_path.exists():
                    with open(skill_yaml_path, "r") as f:
                        skill_data = yaml.safe_load(f)
                        instruction = skill_data.get("instruction")
                        if instruction:
                            skill_id_to_instruction[skill_id] = instruction
                        else:
                            # Fallback to skill_id if no instruction
                            skill_id_to_instruction[skill_id] = skill_id
                else:
                    # Fallback to skill_id if YAML file doesn't exist
                    skill_id_to_instruction[skill_id] = skill_id
            except Exception as e:
                logging.warning(f"Could not load skill {skill_id}: {e}")
                skill_id_to_instruction[skill_id] = skill_id

        # Calculate frames per skill in this episode
        skill_frames = self._calculate_skill_frames(
            skill_sequence, breakpoints, episode_length
        )

        # Update statistics for each skill in this episode
        for skill_id, frames in skill_frames.items():
            instruction = skill_id_to_instruction.get(skill_id, skill_id)

            # Initialize skill stats if first time seeing this instruction
            if instruction not in self.info["skills"]:
                self.info["skills"][instruction] = {
                    "episode_nums": 0,
                    "num_of_frames": 0,
                }

            # Increment episode count (this skill appears in this episode)
            self.info["skills"][instruction]["episode_nums"] += 1
            # Add frames from this episode
            self.info["skills"][instruction]["num_of_frames"] += frames

    def __repr__(self):
        feature_keys = list(self.features)
        return (
            f"{self.__class__.__name__}({{\n"
            f"    Repository ID: '{self.repo_id}',\n"
            f"    Total episodes: '{self.total_episodes}',\n"
            f"    Total frames: '{self.total_frames}',\n"
            f"    Features: '{feature_keys}',\n"
            "})',\n"
        )

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        root: str | Path | None = None,
        robot_type: str | None = None,  # Override the robot type from the robot setup.
        task_setup: "RobotSetupConfig | None" = None,
        features: dict | None = None,  # Override the features from the robot setup.
        use_videos: bool = True,
        use_depth: bool = False,
        skill_sequence: list[str] | None = None,
        skill_library_path: str | None = None,
        dora_graph_path: str | None = None,  # New parameter for dora graph
    ) -> "LeRobotDatasetMetadata":
        """Creates metadata for a LeRobotDataset.

        Args:
            repo_id (str): Hugging Face repository ID, e.g. "qtus/reach_tape_xarm"
            fps (int): Frames per second used during data collection.
            root (str | Path | None, optional): Path to the dataset on disk. Defaults to None.
            robot_type (str | None, optional): WE SHOULD PASS THIS ARGUMENT.
            features (dict | None, optional): WE SHOULD PASS THIS ARGUMENT.
            use_videos (bool, optional): IN OUR CASE, WE USE VIDEOS.
            skill_sequence (list[str] | None, optional): Skill sequence to append.
            skill_library_path (str | None, optional): Path to the skill library file.
            dora_graph_path (str | None, optional): Path to the dora graph config to save.
        """
        # Lazy import to avoid circular dependency
        from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig
        
        obj = cls.__new__(cls)
        obj.repo_id = repo_id
        obj.root = Path(root)
        obj.root.mkdir(parents=True, exist_ok=True)
        obj.local_files_only = True

        # Create meta directory
        meta_dir = obj.root / "meta"
        meta_dir.mkdir(exist_ok=True, parents=True)

        # Save dora graph config if provided
        if dora_graph_path:
            graph_path = Path(dora_graph_path)
            if graph_path.exists():
                shutil.copy2(graph_path, meta_dir / "dora_graph.yaml")

        if task_setup:
            features = task_setup.dataset_features
            task_robot_type = task_setup.robot.name
            if robot_type is not None and task_robot_type != robot_type:
                logging.warning(
                    f"Robot type mismatch between task setup and provided robot type. "
                    f"Using task setup robot type: {task_robot_type}."
                )
            robot_type = task_robot_type
            features = {**features, **DEFAULT_FEATURES}
        elif features:
            assert robot_type is not None, (
                "robot_type must be provided if features are passed"
            )
            features = {**features, **DEFAULT_FEATURES}
        else:
            raise ValueError(
                "Dataset features must either come from a TaskSetup or explicitly passed upon creation with the robot_type argument."
            )

        obj.tasks = {}
        obj.stats = {}
        obj.episodes = []
        obj.skill_ids = set()
        obj.skills = {}
        obj.env_meta = {}
        obj.info = create_empty_dataset_info(
            CODEBASE_VERSION,
            fps,
            robot_type,
            features,
            use_videos,
            use_depth,
        )

        if len(obj.video_keys) > 0 and not use_videos:
            raise ValueError("Video keys are not empty but use_videos is False")
        write_json(obj.info, obj.root / INFO_PATH)
        if skill_sequence is not None and skill_library_path is not None:
            # Create the skill dir only if skill_sequence is provided.
            skills_dir = obj.root / SKILLS_PATH
            skills_dir.mkdir(exist_ok=True, parents=True)
            obj.skill_ids = update_grounded_skills(
                root=obj.root,
                skills=obj.skill_ids,
                skill_sequence=skill_sequence,
                skill_library_path=skill_library_path,
            )
        return obj

"""
Author: Adapted from LeRobot.
Date: 2025-05-09 02:22:06
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-30 21:19:35
FilePath: /policy_learning/external/robot_common/dataset/dataset_utils/utils.py
Description:
- Define all the constants and utils for the LeRobotDataset.
- Added some customized metas, e.g. prompt augmentations, skill grounding, etc.
"""

import os
import re
import yaml
import json
import torch
import shutil
import hashlib
import logging
import textwrap
import datasets
import jsonlines
import numpy as np
from pathlib import Path
from pprint import pformat
import importlib.resources
from datetime import datetime
from itertools import accumulate
from types import SimpleNamespace
from PIL import Image as PILImage
from torchvision import transforms
from robot_common.constants import (
    ACTION,
    OBS_PREFIX,
)
from collections.abc import Iterator, Iterable
from collections import deque
from typing import Any, Dict, List, Set, Generic, TypeVar
from datasets.table import embed_table_storage
from robot_common.skills.skill_metadata import (
    SkillMetadata,
)  # TODO(code): change where this is placed.
from huggingface_hub import DatasetCard, DatasetCardData, HfApi
from robot_common.data_types import (
    ImageStatsPreset,
)
from robot_common.constants import (
    DEFAULT_IMAGE_STATS,
    IMAGENET_IMAGE_STATS,
    CLIP_IMAGE_STATS,
)
from robot_common.utils.pytorch_util import dict_apply


DEFAULT_CHUNK_SIZE = 1000  # Max number of episodes per chunk

# Required by original LeRobotDataset.
INFO_PATH = "meta/info.json"
EPISODES_PATH = "meta/episodes.jsonl"
STATS_PATH = "meta/stats.json"
TASKS_PATH = "meta/tasks.jsonl"
# Customized Metas.
ACTION_STATS_PATH = "meta/action_stats.json"
EXTRA_STATS_PATH = "meta/processed_data_stats.json"
ENV_METADATA_PATH = "meta/env_meta.jsonl"
SKILLS_PATH = "meta/skills"
PROMPT_AUGMENTATIONS_PATH = "meta/prompt_augmentations.json"
# Default paths for the dataset saving.
DEFAULT_VIDEO_PATH = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
)
DEFAULT_PARQUET_PATH = (
    "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
)
DEFAULT_IMAGE_PATH = (
    "images/{image_key}/episode_{episode_index:06d}/frame_{frame_index:06d}.jpg"
)
DEFAULT_DEPTH_PATH = "depth/chunk-{episode_chunk:03d}/{depth_key}/episode_{episode_index:06d}.svo2"  # TODO: Determine this.

DATASET_CARD_TEMPLATE = """
---
# Metadata will go there
---
This dataset was created using [LeRobot](https://github.com/huggingface/lerobot).

## {}

"""

# Default features additional to the robot features.
DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
    # Unique string identifier for tasks and skills.
    "task_id": {"dtype": "string", "shape": (1,), "names": None},
    "skill_id": {"dtype": "string", "shape": (1,), "names": None},
}

DATASET_TORCH_DTYPE_MAPPING = {
    "float32": torch.float32,
    "int64": torch.int64,
    "depth": torch.float32,
    "video": torch.uint8,
    "image": torch.uint8,
}


def prepare_timestamps(
    sample_rate: float, horizon: int, n_obs_steps: int
) -> Dict[str, List[float]]:
    """Prepare sampling timestamps for action and observation.

    Args:
        sample_rate (float): Sampling rate of the dataset.
        horizon (int): Horizon of the dataset.
        n_obs_steps (int): Number of observation steps.

    Returns:
        Dict[str, List[float]]: Delta timestamps for action and observation.
    """
    dt = 1 / sample_rate
    action_timestamps = [(i - n_obs_steps + 1) * dt for i in range(horizon)]
    observation_timestamps = action_timestamps[:n_obs_steps]
    delta_timestamps = {}
    delta_timestamps[OBS_PREFIX] = observation_timestamps
    delta_timestamps[ACTION] = action_timestamps
    return delta_timestamps


def flatten_dict(d: Dict, parent_key: str = "", sep: str = "/") -> Dict:
    """Flatten a nested dictionary structure by collapsing nested keys into one key with a separator.

    For example:
    ```
    >>> dct = {"a": {"b": 1, "c": {"d": 2}}, "e": 3}`
    >>> print(flatten_dict(dct))
    {"a/b": 1, "a/c/d": 2, "e": 3}
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, Dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def unflatten_dict(d: Dict, sep: str = "/") -> Dict:
    outdict = {}
    for key, value in d.items():
        parts = key.split(sep)
        d = outdict
        for part in parts[:-1]:
            if part not in d:
                d[part] = {}
            d = d[part]
        d[parts[-1]] = value
    return outdict


def serialize_dict(stats: Dict[str, torch.Tensor | np.ndarray | Dict]) -> Dict:
    """`
    Convert the Dict to a Dict of lists.
    """
    serialized_dict = {}
    for key, value in flatten_dict(stats).items():
        if isinstance(value, torch.Tensor | np.ndarray):
            serialized_dict[key] = value.tolist()
        else:
            serialized_dict[key] = value

    # for key, value in serialized_dict.items():
    return unflatten_dict(serialized_dict)


def write_parquet(dataset: datasets.Dataset, fpath: Path) -> None:
    # Embed image bytes into the table before saving to parquet
    format = dataset.format
    dataset = dataset.with_format("arrow")
    dataset = dataset.map(embed_table_storage, batched=False)
    dataset = dataset.with_format(**format)
    dataset.to_parquet(fpath)


def load_json(fpath: Path) -> Any:
    with open(fpath) as f:
        return json.load(f)


def write_json(data: Dict, fpath: Path) -> None:
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with open(fpath, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def load_jsonlines(fpath: Path) -> List[Dict]:
    with jsonlines.open(fpath, "r") as reader:
        return list(reader)


def write_jsonlines(data: Dict, fpath: Path) -> None:
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with jsonlines.open(fpath, "w") as writer:
        writer.write_all(data)


def append_jsonlines(data: Dict, fpath: Path) -> None:
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with jsonlines.open(fpath, "a") as writer:
        writer.write(data)


def load_info(local_dir: Path) -> Dict:
    info = load_json(local_dir / INFO_PATH)
    for ft in info["features"].values():
        ft["shape"] = tuple(ft["shape"])
    return info


def load_stats(local_dir: Path) -> Dict[str, torch.Tensor] | None:
    if not (local_dir / STATS_PATH).exists():
        logging.warning(f"Stats file not found: {local_dir / STATS_PATH}")
        return None
    stats = load_json(local_dir / STATS_PATH)
    stats = {key: torch.tensor(value) for key, value in flatten_dict(stats).items()}
    return unflatten_dict(stats)


def load_action_stats(local_dir: Path) -> Dict[str, List[Dict]] | None:
    """
    Load action stats from action_stats.json file, if any.
    """
    if not (local_dir / ACTION_STATS_PATH).exists():
        return None
    stats = load_json(local_dir / ACTION_STATS_PATH)
    # stats = {key: torch.tensor(value) for key, value in flatten_dict(stats).items()}
    return stats


def load_extra_stats(local_dir: Path) -> Dict[str, List[Dict]] | None:
    """
    Load action stats from action_stats.json file, if any.
    """
    if not (local_dir / EXTRA_STATS_PATH).exists():
        return None
    stats = load_json(local_dir / EXTRA_STATS_PATH)
    # stats = {key: torch.tensor(value) for key, value in flatten_dict(stats).items()}
    return stats


def load_tasks(local_dir: Path) -> Dict[int, str]:
    """Load tasks from tasks.jsonl file.

    Returns:
        Dict: Dictionary mapping task_index to task string
    """
    tasks_file = local_dir / TASKS_PATH
    if not tasks_file.exists():
        # tasks.jsonl is optional - tasks are stored in episodes metadata
        logging.warning(f"Tasks file not found: {tasks_file}. Returning empty dict.")
        return {}

    tasks = load_jsonlines(tasks_file)
    # Return a dictionary with task_index as key and task string as value
    return {
        item["task_index"]: item["task"]
        for item in sorted(tasks, key=lambda x: x["task_index"])
    }


def load_env_meta(local_dir: Path) -> Dict[int, Dict] | None:
    """
    Load the simulation environment metadata, if any.

    Returns:
        Dict[int, Dict]: Dictionary mapping env_index to env_args.
    """
    if not (local_dir / ENV_METADATA_PATH).exists():
        return None
    env_meta = load_jsonlines(local_dir / ENV_METADATA_PATH)
    return {
        item["env_index"]: item["env_args"]
        for item in sorted(env_meta, key=lambda x: x["env_index"])
    }


def load_prompt_augmentations(local_dir: Path) -> Dict[str, str] | None:
    """
    Load the prompt augmentations, if any.
    TODO: This has not been decided yet.
    """
    if not (local_dir / PROMPT_AUGMENTATIONS_PATH).exists():
        return None
    return load_json(local_dir / PROMPT_AUGMENTATIONS_PATH)


def update_grounded_skills(
    root: Path,
    skills: Set[str],
    skill_sequence: List[str] | None = None,
    skill_library_path: Path | str | None = None,
) -> Set[str]:
    """
    Load grounded skills from the skill library and copy them to the dataset.

    Args:
        root (Path): Path to the dataset root.
        skills (Set[str]): Set of skill identifiers.
        skill_sequence (List[str], optional): Sequence of skills identifiers. Defaults to None.
        skill_library_path (Path | str, optional): Path to the grounded skill library. Defaults to None.

    Returns:
        Set[str]: Set of skill identifiers.
    """
    if skill_sequence is None or skill_library_path is None:
        return skills

    skills_dir = root / SKILLS_PATH
    if isinstance(skill_library_path, str):
        skill_library_path = Path(skill_library_path)
    # print(f"Grounded skill path: {skill_library_path}")
    for skill in skill_sequence:
        skills.add(skill)
        skill_file = f"{skill}.yaml"
        skill_file_path = skill_library_path / skill_file
        # Copy the grounded skill file to meta/skills/ of this dataset.
        assert skill_file_path.exists(), (
            f"Grounded skill file not found: {skill_file_path}"
        )
        dest_path = skills_dir / skill_file
        if dest_path.exists():
            logging.warning(f"Skill {skill_file} already exists in dataset {dest_path}")
            continue
        # print(f"Copying skill file {skill_file_path} to {dest_path}")
        shutil.copy2(skill_file_path, dest_path)
        logging.info(f"Copied grounded skill {skill_file} to {dest_path}")
    return skills


def load_skill_ids(local_dir: Path) -> Set[str]:
    """
    Load all the skill ids that a dataset has.

    Args:
        skill_path (Path): Path to the directory containing skill yaml files

    Returns:
        set[str]: Set of skill names (yaml filenames without extension)
    """
    skill_path = local_dir / SKILLS_PATH
    skill_ids = set()
    if not skill_path.exists():
        return skill_ids
    for yaml_file in skill_path.glob("*.yaml"):
        # Add the filename without extension to the skills set
        skill_ids.add(yaml_file.stem)
    return skill_ids


def load_skills_metadata(
    local_dir: Path,
    skill_ids: Set[str],
) -> Dict[str, SkillMetadata]:
    """
    Load the skill metadata from datasets' skill library.

    TODO(Siyuan): If skill cannot be found inside of a dataset, try to look for it in the skill lib.
    """
    skills = {}
    for skill_id in skill_ids:
        skill_file_path = local_dir / SKILLS_PATH / f"{skill_id}.yaml"
        if not skill_file_path.exists():
            raise FileNotFoundError(f"Skill file does not exist: {skill_file_path}")
        skill_meta = SkillMetadata.from_yaml(skill_file_path)
        skills[skill_id.split(".")[-1]] = skill_meta
    return skills


def load_skill_descriptions(
    local_dir: Path, skill_ids: Set[str], clean_instruction: bool = True
) -> Dict[str, str] | None:
    """
    TODO(Siyuan): This doesn't handle the variable names in the instruction.
    Load skill descriptions from the skill library.
    """
    if len(skill_ids) == 0 or skill_ids is None:
        return None
    skill_descriptions = {}
    # Process each skill
    for skill in skill_ids:
        # Construct path to the skill YAML file
        skill_file_path = local_dir / SKILLS_PATH / f"{skill}.yaml"
        if not skill_file_path.exists():
            logging.warning(f"Skill file does not exist: {skill_file_path}")
            skill_descriptions[skill] = skill
            continue
        try:
            # Load the YAML file
            with open(skill_file_path, "r") as f:
                skill_data = yaml.safe_load(f)
            instruction = None
            # Extract instruction from YAML
            if "instruction" in skill_data:
                instruction = skill_data["instruction"]
            # If instruction is found, add to dictionary
            if instruction:
                skill_descriptions[skill] = (
                    clean_instruction_text(instruction)
                    if clean_instruction
                    else instruction
                )
            else:
                # Fall back to skill_id if no instruction found
                logging.warning(f"No instruction found in {skill_file_path}")
                skill_descriptions[skill] = skill

        except Exception as e:
            logging.error(f"Error reading skill file {skill_file_path}: {e}")
            skill_descriptions[skill] = skill
    return skill_descriptions


def load_episodes(local_dir: Path) -> List[Dict]:
    return load_jsonlines(local_dir / EPISODES_PATH)


def load_image_as_numpy(
    fpath: str | Path, dtype="float32", channel_first: bool = True
) -> np.ndarray:
    img = PILImage.open(fpath).convert("RGB")
    img_array = np.array(img, dtype=dtype)
    if channel_first:  # (H, W, C) -> (C, H, W)
        img_array = np.transpose(img_array, (2, 0, 1))
    if "float" in dtype:
        img_array /= 255.0
    return img_array


def load_image_stats_preset(preset: ImageStatsPreset) -> Dict[str, torch.Tensor]:
    match preset:
        case ImageStatsPreset.DEFAULT:
            stats = DEFAULT_IMAGE_STATS
            return dict_apply(stats, lambda x: torch.tensor(x, dtype=torch.float32))
        case ImageStatsPreset.IMAGENET:
            stats = IMAGENET_IMAGE_STATS
            return dict_apply(stats, lambda x: torch.tensor(x, dtype=torch.float32))
        case ImageStatsPreset.CLIP:
            stats = CLIP_IMAGE_STATS
            return dict_apply(stats, lambda x: torch.tensor(x, dtype=torch.float32))


def hf_transform_to_torch(items_dict: Dict[str, torch.Tensor | None]):
    """Get a transform function that convert items from Hugging Face dataset (pyarrow)
    to torch tensors. Importantly, images are converted from PIL, which corresponds to
    a channel last representation (h w c) of uint8 type, to a torch image representation
    with channel first (c h w) of float32 type in range [0,1].
    """
    for key in items_dict:
        first_item = items_dict[key][0]
        if isinstance(first_item, PILImage.Image):
            to_tensor = transforms.ToTensor()
            items_dict[key] = [to_tensor(img) for img in items_dict[key]]
        elif isinstance(first_item, str):  # Add handling for string data
            continue  # Keep strings as they are
        elif first_item is None:
            pass
        else:
            items_dict[key] = [torch.tensor(x) for x in items_dict[key]]
    return items_dict


def _get_major_minor(version: str) -> tuple[int]:
    split = version.strip("v").split(".")
    return int(split[0]), int(split[1])


class BackwardCompatibilityError(Exception):
    def __init__(self, repo_id, version):
        message = textwrap.dedent(f"""
            BackwardCompatibilityError: The dataset you requested ({repo_id}) is in {version} format.

            We introduced a new format since v2.0 which is not backward compatible with v1.x.
            Please, use our conversion script. Modify the following command with your own task description:
            ```
            python lerobot/common/datasets/v2/convert_dataset_v1_to_v2.py \\
                --repo-id {repo_id} \\
                --single-task "TASK DESCRIPTION."  # <---- /!\\ Replace TASK DESCRIPTION /!\\
            ```

            A few examples to replace TASK DESCRIPTION: "Pick up the blue cube and place it into the bin.",
            "Insert the peg into the socket.", "Slide open the ziploc bag.", "Take the elevator to the 1st floor.",
            "Open the top cabinet, store the pot inside it then close the cabinet.", "Push the T-shaped block onto the T-shaped target.",
            "Grab the spray paint on the shelf and place it in the bin on top of the robot dog.", "Fold the sweatshirt.", ...

            If you encounter a problem, contact LeRobot maintainers on [Discord](https://discord.com/invite/s3KuuzsPFb)
            or open an [issue on GitHub](https://github.com/huggingface/lerobot/issues/new/choose).
        """)
        super().__init__(message)


def check_version_compatibility(
    repo_id: str,
    version_to_check: str,
    current_version: str,
    enforce_breaking_major: bool = True,
) -> None:
    current_major, _ = _get_major_minor(current_version)
    major_to_check, _ = _get_major_minor(version_to_check)
    if major_to_check < current_major and enforce_breaking_major:
        raise BackwardCompatibilityError(repo_id, version_to_check)
    elif float(version_to_check.strip("v")) < float(current_version.strip("v")):
        logging.warning(
            f"""The dataset you requested ({repo_id}) was created with a previous version ({version_to_check}) of the
            codebase. The current codebase version is {current_version}. You should be fine since
            backward compatibility is maintained. If you encounter a problem, contact LeRobot maintainers on
            Discord ('https://discord.com/invite/s3KuuzsPFb') or open an issue on github.""",
        )


def check_stats_compatibility(meta) -> bool:
    """
    check if the stats contain q99 and q01 keys, following the latest stats format.
    """
    if meta.stats is not None:
        for _, stat in meta.stats.items():
            if "q99" in stat and "q01" in stat:
                return True
    return False


def get_hub_safe_version(repo_id: str, version: str) -> str:
    api = HfApi()
    dataset_info = api.list_repo_refs(repo_id, repo_type="dataset")
    branches = [b.name for b in dataset_info.branches]
    if version not in branches:
        num_version = float(version.strip("v"))
        hub_num_versions = [float(v.strip("v")) for v in branches if v.startswith("v")]
        if num_version >= 2.0 and all(v < 2.0 for v in hub_num_versions):
            raise BackwardCompatibilityError(repo_id, version)

        logging.warning(
            f"""You are trying to load a dataset from {repo_id} created with a previous version of the
            codebase. The following versions are available: {branches}.
            The requested version ('{version}') is not found. You should be fine since
            backward compatibility is maintained. If you encounter a problem, contact LeRobot maintainers on
            Discord ('https://discord.com/invite/s3KuuzsPFb') or open an issue on github.""",
        )
        if "main" not in branches:
            raise ValueError(f"Version 'main' not found on {repo_id}")
        return "main"
    else:
        return version


def get_hf_features_from_features(features: Dict) -> datasets.Features:
    hf_features = {}
    for key, ft in features.items():
        if ft["dtype"] == "video":
            continue
        elif ft["dtype"] == "pointcloud":
            # TODO(pointcloud): add pointcloud support.
            continue
        elif ft["dtype"] == "depth":
            # Will not store in the parquet file at frame level.
            continue
        elif ft["dtype"] == "string":
            hf_features[key] = datasets.Value(dtype=ft["dtype"])
        elif ft["dtype"] == "image":
            hf_features[key] = datasets.Image()
        elif ft["shape"] == (1,):
            if "observation" in key or "action" in key:
                hf_features[key] = datasets.Sequence(
                    length=ft["shape"][0], feature=datasets.Value(dtype=ft["dtype"])
                )
            else:
                # timestamps, task_index, etc.
                hf_features[key] = datasets.Value(dtype=ft["dtype"])
        elif len(ft["shape"]) == 1:
            hf_features[key] = datasets.Sequence(
                length=ft["shape"][0], feature=datasets.Value(dtype=ft["dtype"])
            )
        elif len(ft["shape"]) == 2:  # Handle 2D arrays like camera matrices
            hf_features[key] = datasets.Sequence(
                length=ft["shape"][0],
                feature=datasets.Sequence(
                    length=ft["shape"][1], feature=datasets.Value(dtype=ft["dtype"])
                ),
            )
        elif "_camera_matrix" in key:
            # TODO: No need to store camera matrix in the parquet file.
            # Handle camera matrix data as 2D arrays
            hf_features[key] = datasets.Sequence(
                length=ft["shape"][0],
                feature=datasets.Sequence(
                    length=ft["shape"][1], feature=datasets.Value(dtype=ft["dtype"])
                ),
            )
        else:  # Handle higher dimensional arrays
            raise NotImplementedError(
                f"Feature shape with more than 2 dimensions not yet supported: {key} with shape {ft['shape']}"
            )

    return datasets.Features(hf_features)


def safe_hash(input_tuple):
    # keep 128 bits of the hash
    tuple_string = repr(input_tuple).encode("utf-8")
    sha256 = hashlib.sha256()
    sha256.update(tuple_string)

    seed = int(sha256.hexdigest(), 16)

    return seed & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF


def create_empty_dataset_info(
    codebase_version: str,
    fps: int,
    robot_type: str,
    features: Dict,
    use_videos: bool,
    use_depth: bool,
) -> Dict:
    return {
        "codebase_version": codebase_version,
        "robot_type": robot_type,
        "total_episodes": 0,
        "total_frames": 0,
        "total_tasks": 0,
        "total_videos": 0,
        "total_chunks": 0,
        "chunks_size": DEFAULT_CHUNK_SIZE,
        "fps": fps,
        "splits": {},
        "data_path": DEFAULT_PARQUET_PATH,
        "video_path": DEFAULT_VIDEO_PATH if use_videos else None,
        "depth_path": DEFAULT_DEPTH_PATH if use_depth else None,
        "features": features,
    }


def get_episode_global_index(
    episode_dicts: List[Dict], episodes: List[int] | None = None
) -> Dict[str, torch.Tensor]:
    """
    Args:
        episode_dicts: List of episode dictionaries from meta/episodes.jsonl
            that contains the meta from all the episodes.
        episodes: List of episode indices to load.

    Returns:
        Dictionary contains the start and end index of each loaded episode.
    """
    episode_lengths = {
        ep_dict["episode_index"]: ep_dict["length"] for ep_dict in episode_dicts
    }
    if episodes is not None:
        episode_lengths = {ep_idx: episode_lengths[ep_idx] for ep_idx in episodes}

    cumulative_lenghts = list(accumulate(episode_lengths.values()))
    return {
        "from": torch.LongTensor([0] + cumulative_lenghts[:-1]),
        "to": torch.LongTensor(cumulative_lenghts),
    }


def build_quality_frame_groups(
    episode_global_index: Dict[str, torch.Tensor],
    episodes: List[int],
    episode_dicts: List[Dict],
    quality_filter: List[str],
) -> Dict[str, List[int]]:
    """
    Build a mapping from quality labels to frame indices.
    This enables weighted sampling based on quality only (skill ID is not considered).

    Args:
        episode_global_index: Dictionary with 'from' and 'to' indices for each episode
        episodes: List of episode indices to process
        episode_dicts: List of episode metadata dictionaries
        quality_filter: List of quality labels to include (e.g., ["smooth", "corrected"])

    Returns:
        Dictionary mapping quality label to list of frame indices
    """
    quality_frame_groups = {quality: [] for quality in quality_filter}

    for ep_idx_loaded, ep_idx in enumerate(episodes):
        from_idx = episode_global_index["from"][ep_idx_loaded]
        to_idx = episode_global_index["to"][ep_idx_loaded]

        # Handle valid range
        if (
            "start_end" in episode_dicts[ep_idx]
            and episode_dicts[ep_idx]["start_end"] is not None
            and "start_frame" in episode_dicts[ep_idx]["start_end"]
            and "end_frame" in episode_dicts[ep_idx]["start_end"]
        ):
            valid_from_idx = episode_dicts[ep_idx]["start_end"]["start_frame"]
            valid_to_idx = episode_dicts[ep_idx]["start_end"]["end_frame"]
            from_idx = from_idx + valid_from_idx
            to_idx = from_idx + valid_to_idx

        # Load skill metadata
        try:
            skill_breakpoints = episode_dicts[ep_idx]["frame_labels"]["skill"][
                "breakpoints"
            ]
            skill_qualities = episode_dicts[ep_idx]["frame_labels"]["skill"][
                "skill_quality"
            ]
            skill_ids = episode_dicts[ep_idx]["frame_labels"]["skill"]["skill_sequence"]
        except Exception as e:
            logging.warning(
                f"Error loading skill labels for episode {ep_idx}: {e}. Skipping."
            )
            continue

        if not len(skill_qualities) == len(skill_ids) == len(skill_breakpoints) + 1:
            logging.warning(
                f"Skill qualities, ids, and breakpoints must have the same length. "
                f"Got {len(skill_qualities)}, {len(skill_ids)}, and {len(skill_breakpoints)} for episode {ep_idx}. "
                f"Skipping this episode."
            )
            continue

        skill_breakpoints = (
            [from_idx]
            + [segment + from_idx for segment in skill_breakpoints]
            + [to_idx]
        )

        for i, skill_quality in enumerate(skill_qualities):
            # Only filter by quality, not by skill ID
            if skill_quality in quality_filter:
                this_skill_start_idx = max(skill_breakpoints[i], from_idx)
                this_skill_end_idx = min(skill_breakpoints[i + 1], to_idx)

                if this_skill_start_idx < this_skill_end_idx:
                    # Add all frame indices for this skill segment to the quality group
                    frame_range = list(range(this_skill_start_idx, this_skill_end_idx))
                    quality_frame_groups[skill_quality].extend(frame_range)

    return quality_frame_groups


def filter_frame_indices(
    episode_global_index: Dict[str, torch.Tensor],
    episodes: List[int],
    episode_dicts: List[Dict],
    select_skill_ids: List[str] | None = None,
    select_skill_quality: List[str] = ["smooth", "corrected"],
) -> List[int]:
    """
    Filter the frame indices based on the select_episodes, select_skill_ids, and select_skill_quality.
    """
    frame_indices = []
    for ep_idx_loaded, ep_idx in enumerate(episodes):
        # logging.info(f"ep_idx_loaded: {ep_idx_loaded}, ep_idx: {ep_idx}")
        from_idx = episode_global_index["from"][ep_idx_loaded]
        to_idx = episode_global_index["to"][ep_idx_loaded]

        # If the episode has valid range, need to limit the range to this.
        # TODO: this is too many checks here and I think this should not be done in this level.
        if (
            "start_end" in episode_dicts[ep_idx]
            and episode_dicts[ep_idx]["start_end"] is not None
            and "start_frame" in episode_dicts[ep_idx]["start_end"]
            and "end_frame" in episode_dicts[ep_idx]["start_end"]
        ):
            valid_from_idx = episode_dicts[ep_idx]["start_end"]["start_frame"]
            valid_to_idx = episode_dicts[ep_idx]["start_end"]["end_frame"]
            from_idx = from_idx + valid_from_idx
            to_idx = from_idx + valid_to_idx

        # Relief the error of missing skill labels.
        # If the data is not satisfying the data format, we will omit this episode.
        try:
            skill_breakpoints = episode_dicts[ep_idx]["frame_labels"]["skill"][
                "breakpoints"
            ]
            skill_qualities = episode_dicts[ep_idx]["frame_labels"]["skill"][
                "skill_quality"
            ]
            skill_ids = episode_dicts[ep_idx]["frame_labels"]["skill"]["skill_sequence"]
        except Exception as e:
            logging.warning(
                f"Error loading skill labels for episode {ep_idx}: {e}. Omitting this episode."
            )
            continue

        # assert len(skill_qualities) == len(skill_ids) == len(skill_breakpoints) + 1, \
        #     f"Skill qualities, ids, and breakpoints must have the same length. " \
        #     f"Got {len(skill_qualities)}, {len(skill_ids)}, and {len(skill_breakpoints)} for episode {ep_idx}."
        if not len(skill_qualities) == len(skill_ids) == len(skill_breakpoints) + 1:
            logging.warning(
                f"Skill qualities, ids, and breakpoints must have the same length. "
                f"Got {len(skill_qualities)}, {len(skill_ids)}, and {len(skill_breakpoints)} for episode {ep_idx}. "
                f"Omitting this episode."
            )
            continue

        skill_breakpoints = (
            [from_idx]
            + [segment + from_idx for segment in skill_breakpoints]
            + [to_idx]
        )
        # logging.info(f"skill_breakpoints: {skill_breakpoints}")
        for i, (skill_id, skill_quality) in enumerate(zip(skill_ids, skill_qualities)):
            is_selected_quality = (select_skill_quality is None) or (
                skill_quality in select_skill_quality
            )
            is_selected_skill_id = (select_skill_ids is None) or (
                skill_id in select_skill_ids
            )
            if is_selected_quality and is_selected_skill_id:
                this_skill_start_idx = skill_breakpoints[i]
                this_skill_end_idx = skill_breakpoints[i + 1]
                # Check if the skill has overlap with the valid range.
                if max(this_skill_start_idx, from_idx) < min(
                    this_skill_end_idx, to_idx
                ):
                    this_skill_start_idx = max(this_skill_start_idx, from_idx)
                    this_skill_end_idx = min(this_skill_end_idx, to_idx)
                    frame_indices.extend(
                        list(range(this_skill_start_idx, this_skill_end_idx))
                    )
                    # logging.info(f"Adding range from {skill_breakpoints[i]} to {skill_breakpoints[i + 1]}")
    return frame_indices


def get_episode_global_index_long_horizon(
    episode_dicts: List[Dict], episodes: List[int] | None = None
) -> Dict[str, torch.Tensor]:
    """
    Calculates global start and end frame indices for specified episodes.
    This function behaves identically to get_episode_global_index.

    Args:
        episode_dicts: A list of dictionaries, where each dictionary contains metadata
                       for an episode (e.g., "episode_index", "length").
        episodes: An optional list of specific episode_indices to process.
                  If None, all episodes in episode_dicts are processed in their
                  original order.

    Returns:
        A dictionary containing:
        - "from": torch.LongTensor of global start frame indices for each processed episode.
        - "to": torch.LongTensor of global end frame indices (inclusive) for each processed episode.
    """
    # This implementation will be identical to get_episode_global_index
    episode_lengths = {
        ep_dict["episode_index"]: ep_dict["length"] for ep_dict in episode_dicts
    }

    if episodes is not None:
        actual_episode_lengths_to_process = []
        for ep_idx in episodes:
            breakpoints = episode_dicts[ep_idx]["breakpoints"]
            for breakpoint in breakpoints:
                actual_episode_lengths_to_process.append(breakpoint)
            episode_lengths[ep_idx] = actual_episode_lengths_to_process.max()

    cumulative_lengths = list(accumulate(episode_lengths.values()))
    return {
        "from": torch.LongTensor([0] + cumulative_lengths[:-1]),
        "to": torch.LongTensor(cumulative_lengths),
    }


def calculate_total_episode(
    hf_dataset: datasets.Dataset, raise_if_not_contiguous: bool = True
) -> Dict[str, torch.Tensor]:
    episode_indices = sorted(hf_dataset.unique("episode_index"))
    total_episodes = len(episode_indices)
    if raise_if_not_contiguous and episode_indices != list(range(total_episodes)):
        raise ValueError("episode_index values are not sorted and contiguous.")
    return total_episodes


# def calculate_episode_data_index(hf_dataset: datasets.Dataset) -> Dict[str, torch.Tensor]:
#     episode_lengths = []
#     table = hf_dataset.data.table
#     total_episodes = calculate_total_episode(hf_dataset)
#     for ep_idx in range(total_episodes):
#         ep_table = table.filter(pc.equal(table["episode_index"], ep_idx))
#         episode_lengths.insert(ep_idx, len(ep_table))

#     cumulative_lenghts = list(accumulate(episode_lengths))
#     return {
#         "from": torch.LongTensor([0] + cumulative_lenghts[:-1]),
#         "to": torch.LongTensor(cumulative_lenghts),
#     }


def check_timestamps_sync(
    hf_dataset: datasets.Dataset,
    episode_data_index: Dict[str, torch.Tensor],
    fps: int,
    tolerance_s: float,
    raise_value_error: bool = True,
) -> bool:
    """
    This check is to make sure that each timestamps is separated to the next by 1/fps +/- tolerance to
    account for possible numerical error.
    """
    # Convert HuggingFace Column to list of tensors before stacking
    timestamps = torch.stack(hf_dataset["timestamp"])
    diffs = torch.diff(timestamps)
    within_tolerance = torch.abs(diffs - 1 / fps) <= tolerance_s

    # We mask differences between the timestamp at the end of an episode
    # and the one at the start of the next episode since these are expected
    # to be outside tolerance.
    mask = torch.ones(len(diffs), dtype=torch.bool)
    ignored_diffs = episode_data_index["to"][:-1] - 1
    mask[ignored_diffs] = False
    filtered_within_tolerance = within_tolerance[mask]

    if not torch.all(filtered_within_tolerance):
        # Track original indices before masking
        original_indices = torch.arange(len(diffs))
        filtered_indices = original_indices[mask]
        outside_tolerance_filtered_indices = torch.nonzero(
            ~filtered_within_tolerance
        )  # .squeeze()
        outside_tolerance_indices = filtered_indices[outside_tolerance_filtered_indices]
        episode_indices = torch.stack(hf_dataset["episode_index"])

        outside_tolerances = []
        for idx in outside_tolerance_indices:
            entry = {
                "timestamps": [timestamps[idx], timestamps[idx + 1]],
                "diff": diffs[idx],
                "episode_index": episode_indices[idx].item(),
            }
            outside_tolerances.append(entry)

        if raise_value_error:
            raise ValueError(
                f"""One or several timestamps unexpectedly violate the tolerance inside episode range.
                This might be due to synchronization issues with timestamps during data collection.
                \n{pformat(outside_tolerances)}"""
            )
        return False

    return True


def check_delta_timestamps(
    delta_timestamps: Dict[str, List[float]],
    fps: int,
    tolerance_s: float,
    raise_value_error: bool = True,
) -> bool:
    """This will check if all the values in delta_timestamps are multiples of 1/fps +/- tolerance.
    This is to ensure that these delta_timestamps added to any timestamp from a dataset will themselves be
    actual timestamps from the dataset.
    """
    outside_tolerance = {}
    for key, delta_ts in delta_timestamps.items():
        offsets = [
            abs(ts * fps - round(ts * fps)) / fps for ts in delta_ts
        ]
        within_tolerance = [offset <= tolerance_s for offset in offsets]
        if not all(within_tolerance):
            outside_tolerance[key] = [
                ts
                for ts, is_within in zip(delta_ts, within_tolerance, strict=True)
                if not is_within
            ]
            logging.info(f"Delta timestamps {key} are outside of tolerance range. Maximum offset: {max(offsets)}")

    if len(outside_tolerance) > 0:
        if raise_value_error:
            raise ValueError(
                f"""
                The following delta_timestamps are found outside of tolerance range.
                Please make sure they are multiples of 1/{fps} +/- tolerance and adjust
                their values accordingly.
                \n{pformat(outside_tolerance)}
                """
            )
        return False

    return True


def get_delta_indices(
    delta_timestamps: Dict[str, List[float]], fps: int
) -> Dict[str, List[int]]:
    delta_indices = {}
    for key, delta_ts in delta_timestamps.items():
        delta_indices[key] = [round(d * fps) for d in delta_ts]
    return delta_indices


def cycle(iterable):
    """The equivalent of itertools.cycle, but safe for Pytorch dataloaders.

    See https://github.com/pytorch/pytorch/issues/23900 for information on why itertools.cycle is not safe.
    """
    iterator = iter(iterable)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            iterator = iter(iterable)


def create_branch(repo_id, *, branch: str, repo_type: str | None = None) -> None:
    """Create a branch on a existing Hugging Face repo. Delete the branch if it already
    exists before creating it.
    """
    api = HfApi()

    branches = api.list_repo_refs(repo_id, repo_type=repo_type).branches
    refs = [branch.ref for branch in branches]
    ref = f"refs/heads/{branch}"
    if ref in refs:
        api.delete_branch(repo_id, repo_type=repo_type, branch=branch)

    api.create_branch(repo_id, repo_type=repo_type, branch=branch)


def create_lerobot_dataset_card(
    tags: list | None = None,
    dataset_info: Dict | None = None,
    **kwargs,
) -> DatasetCard:
    """
    Keyword arguments will be used to replace values in ./lerobot/common/datasets/card_template.md.
    Note: If specified, license must be one of https://huggingface.co/docs/hub/repositories-licenses.
    """
    card_tags = ["LeRobot"]

    if tags:
        card_tags += tags
    if dataset_info:
        dataset_structure = "[meta/info.json](meta/info.json):\n"
        dataset_structure += f"```json\n{json.dumps(dataset_info, indent=4)}\n```\n"
        kwargs = {**kwargs, "dataset_structure": dataset_structure}
    card_data = DatasetCardData(
        license=kwargs.get("license"),
        tags=card_tags,
        task_categories=["robotics"],
        configs=[
            {
                "config_name": "default",
                "data_files": "data/*/*.parquet",
            }
        ],
    )

    card_template = (
        importlib.resources.files("lerobot.common.datasets") / "card_template.md"
    ).read_text()

    return DatasetCard.from_template(
        card_data=card_data,
        template_str=card_template,
        **kwargs,
    )


def clean_instruction_text(instruction: str) -> str:
    if not isinstance(instruction, str):
        instruction = str(instruction)
    return re.sub(r"<([^>]+)>", r"\1", instruction)


class IterableNamespace(SimpleNamespace):
    """
    A namespace object that supports both dictionary-like iteration and dot notation access.
    Automatically converts nested dictionaries into IterableNamespaces.

    This class extends SimpleNamespace to provide:
    - Dictionary-style iteration over keys
    - Access to items via both dot notation (obj.key) and brackets (obj["key"])
    - Dictionary-like methods: items(), keys(), values()
    - Recursive conversion of nested dictionaries

    Args:
        dictionary: Optional dictionary to initialize the namespace
        **kwargs: Additional keyword arguments passed to SimpleNamespace

    Examples:
        >>> data = {"name": "Alice", "details": {"age": 25}}
        >>> ns = IterableNamespace(data)
        >>> ns.name
        'Alice'
        >>> ns.details.age
        25
        >>> list(ns.keys())
        ['name', 'details']
        >>> for key, value in ns.items():
        ...     print(f"{key}: {value}")
        name: Alice
        details: IterableNamespace(age=25)
    """

    def __init__(self, dictionary: Dict[str, Any] = None, **kwargs):
        super().__init__(**kwargs)
        if dictionary is not None:
            for key, value in dictionary.items():
                if isinstance(value, Dict):
                    setattr(self, key, IterableNamespace(value))
                else:
                    setattr(self, key, value)

    def __iter__(self) -> Iterator[str]:
        return iter(vars(self))

    def __getitem__(self, key: str) -> Any:
        return vars(self)[key]

    def items(self):
        return vars(self).items()

    def values(self):
        return vars(self).values()

    def keys(self):
        return vars(self).keys()


def init_logging(
    log_file: Path | None = None,
    display_pid: bool = False,
    console_level: str = "INFO",
    file_level: str = "DEBUG",
):
    def custom_format(record: logging.LogRecord) -> str:
        dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        fnameline = f"{record.pathname}:{record.lineno}"

        # NOTE: Display PID is useful for multi-process logging.
        if display_pid:
            pid_str = f"[PID: {os.getpid()}]"
            message = f"{record.levelname} {pid_str} {dt} {fnameline[-15:]:>15} {record.getMessage()}"
        else:
            message = (
                f"{record.levelname} {dt} {fnameline[-15:]:>15} {record.getMessage()}"
            )
        return message

    formatter = logging.Formatter()
    formatter.format = custom_format

    logger = logging.getLogger()
    logger.setLevel(
        logging.NOTSET
    )  # Set the logger to the lowest level to capture all messages

    # Remove unused default handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Write logs to console
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(console_level.upper())
    logger.addHandler(console_handler)

    # Additionally write logs to file
    if log_file is not None:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        file_handler.setLevel(file_level.upper())
        logger.addHandler(file_handler)


T = TypeVar("T")


class Backtrackable(Generic[T]):
    """
    Wrap any iterator/iterable so you can step back up to `history` items
    and look ahead up to `lookahead` items.

    This is useful for streaming datasets where you need to access previous and future items
    but can't load the entire dataset into memory.

    Example:
    -------
    ```python
    ds = load_dataset("c4", "en", streaming=True, split="train")
    rev = Backtrackable(ds, history=3, lookahead=2)

    x0 = next(rev)  # forward
    x1 = next(rev)
    x2 = next(rev)

    # Look ahead
    x3_peek = rev.peek_ahead(1)  # next item without moving cursor
    x4_peek = rev.peek_ahead(2)  # two items ahead

    # Look back
    x1_again = rev.peek_back(1)  # previous item without moving cursor
    x0_again = rev.peek_back(2)  # two items back

    # Move backward
    x1_back = rev.prev()  # back one step
    next(rev)  # returns x2, continues forward from where we were
    ```
    """

    __slots__ = (
        "_source",
        "_back_buf",
        "_ahead_buf",
        "_cursor",
        "_history",
        "_lookahead",
    )

    def __init__(self, iterable: Iterable[T], *, history: int = 1, lookahead: int = 0):
        if history < 1:
            raise ValueError("history must be >= 1")
        if lookahead <= 0:
            raise ValueError("lookahead must be > 0")

        self._source: Iterator[T] = iter(iterable)
        self._back_buf: deque[T] = deque(maxlen=history)
        self._ahead_buf: deque[T] = (
            deque(maxlen=lookahead) if lookahead > 0 else deque()
        )
        self._cursor: int = 0
        self._history = history
        self._lookahead = lookahead

    def __iter__(self) -> "Backtrackable[T]":
        return self

    def __next__(self) -> T:
        # If we've stepped back, consume from back buffer first
        if self._cursor < 0:  # -1 means "last item", etc.
            self._cursor += 1
            return self._back_buf[self._cursor]

        # If we have items in the ahead buffer, use them first
        item = self._ahead_buf.popleft() if self._ahead_buf else next(self._source)

        # Add current item to back buffer and reset cursor
        self._back_buf.append(item)
        self._cursor = 0
        return item

    def prev(self) -> T:
        """
        Step one item back in history and return it.
        Raises IndexError if already at the oldest buffered item.
        """
        if len(self._back_buf) + self._cursor <= 1:
            raise LookBackError("At start of history")

        self._cursor -= 1
        return self._back_buf[self._cursor]

    def peek_back(self, n: int = 1) -> T:
        """
        Look `n` items back (n=1 == previous item) without moving the cursor.
        """
        if n < 0 or n + 1 > len(self._back_buf) + self._cursor:
            raise LookBackError("peek_back distance out of range")

        return self._back_buf[self._cursor - (n + 1)]

    def peek_ahead(self, n: int = 1) -> T:
        """
        Look `n` items ahead (n=1 == next item) without moving the cursor.
        Fills the ahead buffer if necessary.
        """
        if n < 1:
            raise LookAheadError("peek_ahead distance must be 1 or more")
        elif n > self._lookahead:
            raise LookAheadError("peek_ahead distance exceeds lookahead limit")

        # Fill ahead buffer if we don't have enough items
        while len(self._ahead_buf) < n:
            try:
                item = next(self._source)
                self._ahead_buf.append(item)

            except StopIteration as err:
                raise LookAheadError("peek_ahead: not enough items in source") from err

        return self._ahead_buf[n - 1]

    def history(self) -> list[T]:
        """
        Return a copy of the buffered history (most recent last).
        The list length ≤ `history` argument passed at construction.
        """
        if self._cursor == 0:
            return list(self._back_buf)

        # When cursor<0, slice so the order remains chronological
        return list(self._back_buf)[: self._cursor or None]

    def can_peek_back(self, steps: int = 1) -> bool:
        """
        Check if we can go back `steps` items without raising an IndexError.
        """
        return steps <= len(self._back_buf) + self._cursor

    def can_peek_ahead(self, steps: int = 1) -> bool:
        """
        Check if we can peek ahead `steps` items.
        This may involve trying to fill the ahead buffer.
        """
        if self._lookahead > 0 and steps > self._lookahead:
            return False

        # Try to fill ahead buffer to check if we can peek that far
        try:
            while len(self._ahead_buf) < steps:
                if self._lookahead > 0 and len(self._ahead_buf) >= self._lookahead:
                    return False
                item = next(self._source)
                self._ahead_buf.append(item)
            return True
        except StopIteration:
            return False


def item_to_torch(item: dict) -> dict:
    """Convert all items in a dictionary to PyTorch tensors where appropriate.

    This function is used to convert an item from a streaming dataset to PyTorch tensors.

    Args:
        item (dict): Dictionary of items from a dataset.

    Returns:
        dict: Dictionary with all tensor-like items converted to torch.Tensor.
    """
    for key, val in item.items():
        if isinstance(val, (np.ndarray | list)) and key not in ["task"]:
            # Convert numpy arrays and lists to torch tensors
            item[key] = torch.tensor(val)
    return item


def safe_shard(
    dataset: datasets.IterableDataset, index: int, num_shards: int
) -> datasets.Dataset:
    """
    Safe shards the dataset.
    """
    shard_idx = min(dataset.num_shards, index + 1) - 1

    return dataset.shard(num_shards, index=shard_idx)


class LookBackError(Exception):
    """
    Exception raised when trying to look back in the history of a Backtrackable object.
    """

    pass


class LookAheadError(Exception):
    """
    Exception raised when trying to look ahead in the future of a Backtrackable object.
    """

    pass


def is_float_in_list(target, float_list, threshold=1e-6):
    return any(abs(target - x) <= threshold for x in float_list)


def find_float_index(target, float_list, threshold=1e-6):
    for i, x in enumerate(float_list):
        if abs(target - x) <= threshold:
            return i
    return -1

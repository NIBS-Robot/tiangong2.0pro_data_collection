"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-12-02 13:41:04
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-12-02 14:07:23
FilePath: /rndcode/projects/robot_data_collection/umi/common/constants.py
Description:

"""

from dataclasses import dataclass, field
from typing import List, Dict, Any
from datetime import datetime
from pathlib import Path


@dataclass
class RawEpisodeContext:
    timestamp: float
    action_left: List[List[float]]
    action_right: List[List[float]]
    action_head: List[List[float]]


@dataclass
class RawEpisodeMeta:
    episode_index: int
    tasks: List[str]
    length: int
    robot_type: List[str]
    quality: str
    collector_name: str
    collection_time: str
    frame_labels: Dict[str, Any] = {
        "skill": {
            "skill_sequence": List[str],
            "skill_quality": List[str],
            "breakpoints": List[int],
        }
    }

    start_timestamp: "datetime"
    stop_timestamp: "datetime"
    breakpoints_timestamps: List["datetime"]


@dataclass
class RawDatasetContext:
    data_path: Path
    episodes: List[RawEpisodeContext]
    tasks_metadata: Dict[int, str]
    parquet_files: List[Path]


@dataclass
class EpisodeContext:
    timestamp: float
    action_left: List[List[float]]
    action_right: List[List[float]]
    action_head: List[List[float]]
    task_id: str
    skill_id: str
    frame_index: int
    episode_index: int
    index: int
    task_index: int = field(default=0)


@dataclass
class EpisodeMeta:
    episode_index: int
    tasks: List[str]
    length: int
    robot_type: str
    quality: str
    collector_name: str
    collection_time: str
    frame_labels: Dict[str, Any] = {
        "skill": {
            "skill_sequence": List[str],
            "skill_quality": List[str],
            "breakpoints": List[int],
        }
    }


@dataclass
class DatasetContext:
    data_path: Path

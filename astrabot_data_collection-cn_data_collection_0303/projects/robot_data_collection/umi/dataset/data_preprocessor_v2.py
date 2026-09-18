"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-12-05 14:58:23
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-12-05 16:29:48
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/data_preprocessor_v2.py
Description: Data preprocessor for UMI dataset
"""

from __future__ import annotations


import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, List


from robot_common.dataset.lerobot_dataset_meta import LeRobotDatasetMetadata
from robot_data_collection.umi.dataset.configs.data_preprocessor_cfg import DataPreProcessorCfg
from datetime import datetime

date_format_code = "%Y-%m-%d %H:%M:%S.%f"

@dataclass 
class EpisodeContext:
    episode_index: int
    parquet_path: Path
    task_id: str
    task_index: int
    skill_id: str
    frame_labels: Dict[str, Any]
    raw_meta: Dict[str, Any]
    start_timestamp: str | None
    stop_timestamp: str | None
    breakpoints_timestamps: List[str]
    chunk_index: int


class DataPreProcessor:
    f"""Data preprocessor for UMI dataset
    1. Convert [xyz (m), quaternion] to [xyz (mm), rotation_6d, gripper_action]
    2. Timestamp alignment
    3. update metadata
        create info.jsonl
        update episodes.jsonl
        tasks.jsonl 和 skills/*.yaml is the same as the lerobot dataset
        
    """

    def __init__(self, cfg: DataPreProcessorCfg):
        self.cfg = cfg

    def process(self, data_path: str, repo_id: str | None = None) -> None:
        data_root = Path(data_path)
        repo = repo_id or data_root.name

        meta = LeRobotDatasetMetadata(
            repo_id=repo,
            root=data_root,
            local_files_only=True,
            force_cache_sync=False,
        )
        





    

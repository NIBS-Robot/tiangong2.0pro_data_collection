'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-07-11 10:56:09
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-16 18:01:57
FilePath: /code_new/projects/policy_learning/training/sampler/lerobot_dataset_samplers.py
Description: 

TODO: Refact the samplers to be more general and reusable.

1. EpisodeLevelSampler: The label is in the episode metadata.

2. FrameLevelSampler: The label is in the parquet file on every frame.

3. ChunkLevelSampler: sample with breakpoint labels in episode metadata.
- SkillSampler: sample with skill id and quality labels.
'''

# import json
import torch
# import logging
from typing import Dict, Any, List
from policy_learning.dataset.lerobot_dataset_training import LeRobotSingleDataset


class EpisodeLabelSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
    ):
        pass

class EpisodeFrameSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
        field: str,
        filter_pattern: Dict[str, List[Any]],
    ):
        """
        Sample dataset with the 'frame_label' field in `episodes.jsonl`.

        The frame_label is a dictionary with the following keys:
        "field_labels": {
            "field_name_1": {
                "label_name_1": [label_value_1, label_value_2, ...],
                "label_name_2": [label_value_1, label_value_2, ...],
                ...
                "breakpoints": [breakpoint_1, breakpoint_2, ...]
            },
            "field_name_2": ...
        }
        """
        super().__init__(dataset)
        self.episode_meta = 
        
        

class ChunkLevelSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
        filter_pattern: Dict[str, List[Any]],
        shuffle: bool = True,
    ):
        """
        Sample chunk level breakpoint labeling.

        We can predefine some chunk label filters to our needs, 
        for example, skill filtering.

        Args:
            dataset: LeRobotSingleDataset instance.
            filter_pattern: Dictionary of chunk label filters.
                Syntax: {
                    "skill_id": ["skill_id_1", "skill_id_2"],
                    "quality": ["smooth", "medium"]
                }
            shuffle: Whether to shuffle the dataset.
        """
        pass
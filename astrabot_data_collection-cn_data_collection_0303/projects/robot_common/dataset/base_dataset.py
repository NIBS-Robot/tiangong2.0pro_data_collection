'''
Author: Si-Yuan Huang
Date: 2025-04-25 22:52:29
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-15 20:25:45
FilePath: /code_new/projects/common/datasets/base_dataset.py
Description: 
ChangeLog: 

'''
import torch
from typing import Dict


class BaseDataset(torch.utils.data.Dataset):
    def get_validation_dataset(self) -> 'BaseDataset':
        # return an empty dataset by default
        return BaseDataset()

    def get_normalizer(self, **kwargs):
        raise NotImplementedError()

    def get_all_actions(self) -> torch.Tensor:
        raise NotImplementedError()

    def get_episode(
        self,
        episode: int,
        keys = None
    ):
        return

    def get_episode_frame(
        self,
        episode: int,
        frame: int,
        keys: str=None
    ):
        return NotImplementedError()

    def __len__(self) -> int:
        raise NotImplementedError()
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        output:
            obs: 
                key: T, *
            action: T, Da
        """
        raise NotImplementedError()

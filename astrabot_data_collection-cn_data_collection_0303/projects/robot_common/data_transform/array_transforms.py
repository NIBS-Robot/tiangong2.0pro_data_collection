"""
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-12-02 16:46:26
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-02 20:43:55
FilePath: /rndcode/projects/robot_common/data_transform/array_transforms.py
Description: 

"""

import torch
import random
import numpy as np
from dataclasses import dataclass
from robot_common.data_transform.base_transforms import (
    ArrayType,
    # MaybeDict,
    DataTransform,
)


@DataTransform.register_subclass("add_noise")
@dataclass(frozen=True)
class AddNoiseTransform(DataTransform):
    """
    Add noise to the data.
    """

    noise_level: float  # Create A Gaussian Noise with this std.

    def __call__(self, data: torch.Tensor, eval_mode: bool = False, **kwargs) -> torch.Tensor:
        if eval_mode:
            return data
        data_min = torch.min(data)
        data_max = torch.max(data)
        
        noise = torch.randn_like(data) * self.noise_level
        data = torch.clamp(data + noise, data_min, data_max)
        return data


@DataTransform.register_subclass("clip_value")
@dataclass(frozen=True)
class ClipValueTransform(DataTransform):
    """
    Clip the value of the tensor to a given range.
    """
    min_value: float
    max_value: float
    
    def __call__(
        self,
        data: torch.Tensor | np.ndarray,
        *,
        eval_mode: bool = False,
        **kwargs,
    ) -> torch.Tensor | np.ndarray:
        if eval_mode:
            return data
        if isinstance(data, torch.Tensor):
            return torch.clamp(data, self.min_value, self.max_value)
        elif isinstance(data, np.ndarray):
            return np.clip(data, self.min_value, self.max_value)
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")


def random_masking(
    data: ArrayType,
    mask_ratio: float,
    random_masking_batch: bool = False,
) -> ArrayType:
    """
    Randomly mask the action to 0
    """
    # is_tensor = isinstance(data, torch.Tensor)
    if random_masking_batch:
        mask = np.random.rand(data.shape[0]) < mask_ratio
        data[mask] = 0.0
        return data
    else:
        # randomly mask the whole data as 0
        p = random.random()
        if p < mask_ratio:
            data[..., :] = 0.0
        return data


@DataTransform.register_subclass("random_masking")
@dataclass(frozen=True)
class RandomMaskingTransform(DataTransform):
    """
    Randomly mask the action.
    """
    mask_prob: float
    mask_value: float = 0.0

    def __call__(self, data: ArrayType, eval_mode: bool = False, **kwargs) -> ArrayType:
        """
        Randomly mask the action.
        """
        if eval_mode:
            return data
        mask_data = random.random() < self.mask_prob
        if mask_data:
            data[..., :] = self.mask_value
        return data

"""
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-12-02 16:42:17
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-02 20:48:20
FilePath: /rndcode/projects/robot_common/data_transform/image_transforms.py
Description: 

"""
# import copy
import torch
import random
# import draccus
import numpy as np
# from typing import Any
import torch.nn.functional as F
# from typing import Dict, List, Tuple
import torchvision.transforms.v2 as v2
from dataclasses import dataclass

from robot_common.data_transform.base_transforms import (
    ArrayType,
    DataTransform,
)


# ============================== Image Transform Config ==============================
# For image transforms, we assume the input is a tensor with shape (b,c,h,w). or (c,h,w).
@DataTransform.register_subclass("image_padding_resize")
@dataclass(frozen=True)
class ImagePaddingResize(DataTransform):
    """
    Pad an image and resize it to a given size without cropping.
    The image should be in (c,h,w) format or (b,c,h,w) format.

    Args:
        target_shape: Tuple of (height, width) for the target size
        pad_value: Value used for padding, defaults to 0
        pad_mode: How to align the image in the padded area
            - "center": Image is centered (default)
            - "top": Image is aligned to the top
            - "bottom": Image is aligned to the bottom (what pi0 uses)
    """

    target_shape: tuple[int, int] | None = None
    pad_square: bool | None = None
    pad_value: float = 0.0
    # "center", "top", "bottom" position of the image placed in the image.
    pad_mode: str = "top"

    def __post_init__(self):
        assert self.target_shape is not None or self.pad_square is not None, \
            "Either target_shape or pad_square must be provided"
        if self.pad_mode not in ["top", "center", "bottom"]:
            raise ValueError(
                f"Invalid pad_mode: {self.pad_mode}. Must be one of: center, top, bottom"
            )

    def __call__(self, data: ArrayType, **kwargs) -> ArrayType:
        # Convert numpy array to torch tensor if needed
        is_numpy = isinstance(data, np.ndarray)
        if is_numpy:
            data = torch.from_numpy(data)
        
        # # Check input dimensions
        # if data.ndim != 4:
        #     raise ValueError(f"(b,c,h,w) expected, but {data.shape}")
        try:
            cur_height, cur_width = data.shape[-2:]  # (h, w)
        except Exception as e:
            print(f"data.shape: {data.shape}")
            raise e
        # Calculate resize dimensions maintaining aspect ratio
        if self.target_shape is not None:
            target_shape = self.target_shape
            ratio = max(cur_width / self.target_shape[1], cur_height / self.target_shape[0])
            resized_height = int(cur_height / ratio)
            resized_width = int(cur_width / ratio)
            if resized_height != cur_height or resized_width != cur_width:
                resized_img = v2.functional.resize(
                    data, size=(resized_height, resized_width)
                )
            else:
                resized_img = data
        elif self.pad_square:
            target_shape = (max(cur_height, cur_width), max(cur_height, cur_width))
            resized_height = cur_height
            resized_width = cur_width
            resized_img = data

        # Calculate total padding needed
        pad_height = max(0, int(target_shape[0] - resized_height))
        pad_width = max(0, int(target_shape[1] - resized_width))

        # Calculate padding for each side based on pad_mode
        pad_left = pad_width // 2
        pad_right = pad_width - pad_left  # Handle odd padding

        if self.pad_mode == "center":
            pad_top = pad_height // 2
            pad_bottom = pad_height - pad_top  # Handle odd padding
        elif self.pad_mode == "top":
            pad_top = 0
            pad_bottom = pad_height
        else:  # bottom
            pad_top = pad_height
            pad_bottom = 0
        # print((pad_left, pad_right, pad_top, pad_bottom))
        # Pad on all sides according to the specified mode
        padded_img = F.pad(
            resized_img,
            (pad_left, pad_right, pad_top, pad_bottom),
            value=self.pad_value,
        )
        # assert padded_img.shape[-2:] == self.target_shape, \
        #     f"Padded image shape {padded_img.shape[-2:]} does not match target shape {self.target_shape}"
        # Convert back to numpy if input was numpy
        if is_numpy:
            padded_img = padded_img.numpy()
        
        return padded_img


@DataTransform.register_subclass("image_random_rotation")
@dataclass(frozen=True)
class ImageRandomRotation(DataTransform):
    """
    Random rotate an image.
    """

    degrees: tuple[float, float]
    interpolation: str = "bilinear"
    fill: float = 0.0

    def __call__(
        self,
        data: ArrayType,
        *,
        eval_mode: bool = False,
        **kwargs,
    ) -> ArrayType:
        if eval_mode:
            return data
        # Randomly sample a float between the two degrees
        angle = random.uniform(self.degrees[0], self.degrees[1])
        if abs(angle) > 0.1:
            return v2.functional.rotate(
                data,
                angle,
                v2.InterpolationMode(self.interpolation),
                expand=False,
                fill=self.fill,
            )
        else:
            return data


@DataTransform.register_subclass("image_random_crop")
@dataclass(frozen=True)
class ImageRandomCrop(DataTransform):
    """
    Random crop an image to a given size.
    The image should be in (c,h,w) format or (b,c,h,w) format.

    Args:
        target_shape: Tuple of (height, width) for the target size
        pad_value: Value used for padding, defaults to 0
        pad_mode: How to align the image in the padded area
            - "center": Image is centered (default)
            - "top": Image is aligned to the top
            - "bottom": Image is aligned to the bottom
    """

    crop_ratio: float
    # input_shape: tuple[int, int] | None = None
    output_shape: tuple[int, int] | None = None
    crop_square: bool = False
    random_crop: bool = True

    def __call__(
        self, data: ArrayType, *, eval_mode: bool = False, **kwargs
    ) -> ArrayType:
        # Convert numpy array to torch tensor if needed
        is_numpy = isinstance(data, np.ndarray)
        if is_numpy:
            data = torch.from_numpy(data)

        input_shape = tuple(data.shape[-2:])
        # Apply crop based on eval flag
        if not eval_mode and self.random_crop:
            if self.crop_square:
                # Center crop the image to square.
                square_side = min(input_shape)
                data = v2.functional.center_crop(data, (square_side, square_side))
                input_shape = (square_side, square_side)
            # Calculate crop shape once
            crop_shape = (
                int(input_shape[0] * self.crop_ratio),
                int(input_shape[1] * self.crop_ratio),
            )
            # Use functional interface instead of creating transform objects
            data = v2.functional.crop(
                data,
                top=random.randint(0, data.shape[-2] - crop_shape[0] + 1),
                left=random.randint(0, data.shape[-1] - crop_shape[1] + 1),
                height=crop_shape[0],
                width=crop_shape[1],
            )
        else:
            if self.crop_square:
                crop_shape = (
                    int(min(input_shape) * self.crop_ratio),
                    int(min(input_shape) * self.crop_ratio),
                )
            else:
                crop_shape = (
                    int(input_shape[0] * self.crop_ratio),
                    int(input_shape[1] * self.crop_ratio),
                )
            data = v2.functional.center_crop(data, crop_shape)
        # Apply resize if needed
        if self.output_shape:
            data = v2.functional.resize(data, size=self.output_shape)
        
        # Convert back to numpy if input was numpy
        if is_numpy:
            data = data.numpy()
        
        return data

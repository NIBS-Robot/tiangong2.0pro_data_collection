"""Restore camera frames flattened by Dora before they enter policy inference."""

from __future__ import annotations

import numpy as np


def normalize_camera_image(
    image: np.ndarray, height: int, width: int, channels: int = 3
) -> np.ndarray:
    array = np.asarray(image)
    hwc = (height, width, channels)
    if array.shape == hwc:
        return array
    if array.ndim == 3 and array.shape == (channels, height, width):
        return array.transpose(1, 2, 0)
    if array.ndim != 3 and array.size == height * width * channels:
        return array.reshape(hwc)
    raise ValueError(
        f"Camera frame has shape {array.shape}; expected {hwc}, "
        f"or {height * width * channels} flattened pixels"
    )

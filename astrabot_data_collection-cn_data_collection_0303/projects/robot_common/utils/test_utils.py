from robot_common.data_structs import PolicyFeatureMeta
import torch
import numpy as np


def init_dummy_features(
    features: dict[str, PolicyFeatureMeta | dict],
    is_tensor: bool = False,
    batch_size: int | None = None,
    steps: int | None = None,
    exclude_keys: list[str] = [],
):
    dummy_obs_dict = {}
    for key, feature_meta in features.items():
        if key in exclude_keys:
            continue
        shape = feature_meta["shape"]

        if steps is not None:
            shape = (steps, *shape)
        if batch_size is not None:
            shape = (batch_size, *shape)

        if feature_meta["dtype"] == "video" or feature_meta["dtype"] == "image":
            if is_tensor and feature_meta.get("names", None):
                if feature_meta["names"][-1].startswith("channel"):
                    shape = (shape[2], shape[0], shape[1])
            elif not is_tensor and feature_meta.get("names", None):
                if feature_meta["names"][0].startswith("channel"):
                    shape = (shape[1], shape[2], shape[0])
        if is_tensor:
            dummy_obs_dict[key] = torch.randn(shape)
        else:
            dummy_obs_dict[key] = np.random.randn(*shape)
    return dummy_obs_dict

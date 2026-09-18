"""
Author: Si-Yuan Huang
Date: 2025-01-25 12:11:52
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-11 16:25:28
FilePath: /code/policy_learning_pipline/robot_learning/policy/normalize/normalize_util.py
Description: Helper functions for constructing normalizers for different types of data.
"""
import torch
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any
from robot_common.data_types import (
    PoseControlRepr,
    NormalizationMode,
)
from robot_common.utils.pytorch_util import (
    dict_apply_reduce,
    dict_apply_split,
)
from robot_common.dataset.dataset_utils.utils import DEFAULT_FEATURES
from policy_learning.policy.modules.normalize.normalizer import SingleFieldLinearNormalizer


# Exclude the keys that are not meant to be normalized.
STATS_IGNORE_KEYS = [
    "env_index",
    "task_id",
    "skill_id",
    *DEFAULT_FEATURES.keys(),
]


def should_ignore_for_stats(key: str) -> bool:
    """Check if a key should be ignored for statistics calculation."""
    if key in STATS_IGNORE_KEYS:
        return True
    # Ignore camera matrix features
    if "_camera_matrix" in key:
        return True
    return False


def array_to_stats(
    arr: np.ndarray | torch.Tensor
) -> Dict[str, torch.Tensor]:
    """
    For all get_*_from_stat(stat) functions,
    this function should be used to convert the array to stats.
    """
    if isinstance(arr, np.ndarray):
        arr_numpy = arr
        arr = torch.from_numpy(arr)
    else:
        arr_numpy = arr.numpy()
    stat = {
        "mean": torch.mean(arr, axis=0, dtype=torch.float32),
        "std": torch.std(arr, axis=0).to(dtype=torch.float32),
        "min": torch.min(arr, axis=0).values.to(dtype=torch.float32),
        "max": torch.max(arr, axis=0).values.to(dtype=torch.float32),
        # "q01": torch.quantile(arr, 0.01, axis=0),  # Issue: quantile() input tensor is too large
        # "q99": torch.quantile(arr, 0.99, axis=0),
        "q01": torch.from_numpy(np.percentile(arr_numpy, q=1, axis=0)).to(dtype=torch.float32),
        "q99": torch.from_numpy(np.percentile(arr_numpy, q=99, axis=0)).to(dtype=torch.float32),
    }
    return stat


def calculate_dataset_statistics(
    parquet_paths: list[Path],
    video_keys: list[str] | None = None,
) -> dict:
    """
    Calculate the dataset statistics of all columns for a list of parquet files.
    Adapted from GR00T LeRobotDataset.
    """
    import pandas as pd
    from tqdm import tqdm

    # Dataset statistics
    all_low_dim_data_list = []
    # Collect all the data
    for parquet_path in tqdm(
        sorted(list(parquet_paths)),
        desc="Collecting all parquet files for statistics.",
    ):
        # Load the parquet file
        parquet_data = pd.read_parquet(parquet_path)
        parquet_data = parquet_data
        all_low_dim_data_list.append(parquet_data)
    all_low_dim_data = pd.concat(all_low_dim_data_list, axis=0)
    # Compute dataset statistics
    dataset_statistics = {}
    for le_modality in all_low_dim_data.columns:
        if should_ignore_for_stats(le_modality):
            continue
        try:
            np_data = np.vstack(
                [np.asarray(x, dtype=np.float32) for x in all_low_dim_data[le_modality]]
            )
            dataset_statistics[le_modality] = array_to_stats(np_data)
        except (ValueError, TypeError) as e:
            # Skip features that can't be processed (like camera matrices with shape (3,3))
            logging.warning(f"Skipping statistics calculation for {le_modality}: {e}")
            continue
    if video_keys is not None:
        # Image stats are not important.
        # We simply return a dummy value that normalizes the image
        # from [0, 1] to [-1, 1].
        for video_key in video_keys:
            dataset_statistics[video_key] = {
                "mean": torch.ones((3, 1, 1), dtype=torch.float32) * 0.5,
                "std": torch.ones((3, 1, 1), dtype=torch.float32) * 0.5,
                "min": torch.zeros((3, 1, 1), dtype=torch.float32),
                "max": torch.ones((3, 1, 1), dtype=torch.float32),
                "q01": torch.ones((3, 1, 1), dtype=torch.float32),
                "q99": torch.ones((3, 1, 1), dtype=torch.float32),
            }
    return dataset_statistics


def get_linear_normalizer_from_stat(
    stat,
    output_max=1,
    output_min=-1,
    range_eps=1e-7,
    mode=NormalizationMode.MIN_MAX,
    **kwargs,
):
    """Get range normalizer from stat for all dimensions - default implementation.

    Args:
        stat (dict): stats for all dimensions.
        output_max (int, optional): max value for normalization. Defaults to 1.
        output_min (int, optional): min value for normalization. Defaults to -1.
        range_eps (float, optional): epsilon for range. Defaults to 1e-7.
    """
    if mode == NormalizationMode.MIN_MAX or mode == NormalizationMode.Q99:
        if mode == NormalizationMode.MIN_MAX:
            max_tag = "max"
            min_tag = "min"
        elif mode == NormalizationMode.Q99:
            max_tag = "q99"
            min_tag = "q01"
        input_max = stat[max_tag]
        input_min = stat[min_tag]
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
    elif mode == NormalizationMode.MEAN_STD:
        scale = 1 / stat["std"]
        offset = -stat["mean"] * scale
    else:
        raise ValueError(
            f"[get_linear_normalizer_from_stat] Invalid normalization mode: {mode}"
        )
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, offset=offset, input_stats_dict=stat
    )


def get_image_normalizer(stats, mode: NormalizationMode, **kwargs):
    """Normalizer for normalized image in range [0, 1]

    Returns:
        _type_: _description_
    """
    match mode:
        # NOTE: normalize - scale * x + offset
        case NormalizationMode.MIN_MAX:
            scale = torch.ones_like(stats["max"], dtype=torch.float32) * 2
            offset = torch.ones_like(stats["max"], dtype=torch.float32) * -1
        case NormalizationMode.MEAN_STD:
            # stats is of size (1, 1,)
            scale = 1 / stats["std"]
            offset = -stats["mean"] * scale
        case _:
            raise NotImplementedError(
                f"Normalization mode {mode} not implemented."
            )
    # stat = {
    #     "min": np.array([0], dtype=np.float32),
    #     "max": np.array([1], dtype=np.float32),
    #     "mean": np.array([0.5], dtype=np.float32),
    #     "std": np.array([0.5], dtype=np.float32),
    #     "q01": np.array([0], dtype=np.float32),
    #     "q99": np.array([1], dtype=np.float32),
    # }
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, offset=offset, input_stats_dict=stats
    )


def get_identity_normalizer_from_stat(stat, **kwargs):
    scale = np.ones_like(stat["min"])
    offset = np.zeros_like(stat["min"])
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, offset=offset, input_stats_dict=stat
    )


# ============================ Pose Normalizer implementations ==================================
def pose_normalizer_from_stat(
    stat, mode: NormalizationMode = NormalizationMode.MIN_MAX, **kwargs
):
    """We assume the pose is in the format of (position, rotation).
        The rotation is not normalized. Suggest using rotation_6d to represent rotation.

    Args:
        stat (Dict): stats for all dimensions.

    Returns:
        SingleFieldLinearNormalizer: Normalizer for 9D pose.
    """
    result = dict_apply_split(stat, lambda x: {"pos": x[..., :3], "rot": x[..., 3:]})

    def get_pos_param_info(
        stat,
        output_max=1,
        output_min=-1,
        range_eps=1e-7,
        mode=NormalizationMode.MIN_MAX,
    ):
        # Normalize position dimension to [-1, 1]
        if mode == NormalizationMode.MIN_MAX:
            input_max = stat["max"]
            input_min = stat["min"]
        elif mode == NormalizationMode.Q99:
            input_max = stat["q99"]
            input_min = stat["q01"]
        else:
            raise ValueError(
                f"[pose_normalizer_from_stat] Invalid normalization mode: {mode}"
            )
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
        return {"scale": scale, "offset": offset}, stat

    def get_rot_param_info(stat):
        # No normalization for rotation.
        example = stat["max"]
        scale = np.ones_like(example)
        offset = np.zeros_like(example)
        info = {
            "max": np.ones_like(example),
            "min": np.full_like(example, -1),
            "mean": np.zeros_like(example),
            "std": np.ones_like(example),
            "q01": np.zeros_like(example),
            "q99": np.ones_like(example),
        }
        return {"scale": scale, "offset": offset}, info

    pos_param, pos_info = get_pos_param_info(result["pos"], mode=mode)
    other_param, other_info = get_rot_param_info(result["rot"])
    param = dict_apply_reduce(
        [pos_param, other_param], lambda x: np.concatenate(x, axis=-1, dtype=np.float32)
    )
    info = dict_apply_reduce(
        [pos_info, other_info], lambda x: np.concatenate(x, axis=-1, dtype=np.float32)
    )
    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )


# ============================ Action Normalizer implementations ==================================
# Add new action normalizer here. Need to have two inputs: stat and abs_action.
def action_normalizer_from_stat(
    stat: Dict[str, Any],
    abs_action: bool,
    rep: PoseControlRepr | str = PoseControlRepr.ROTATION_6D,
    mode: NormalizationMode = NormalizationMode.MIN_MAX,  # TODO(Siyuan): implement this.
):
    """We assume the action is in the format of (position, rotation, gripper).
        The position is normalized to [-1, 1]. The rotation is not normalized.
        If not using gripper, the normalizer reduces to position and rotation.

    Args:
        stat (_type_): _description_

    Returns:
        _type_: _description_
    """
    # print(f"[ActionNormalizer] Stat: {stat}")
    # print(f"[Action10dNormalizer] Stat: {stat}")
    result = dict_apply_split(
        stat, lambda x: {"pos": x[..., :3], "rot": x[..., 3:-1], "gripper": x[..., -1:]}
    )

    def get_pos_param_info(
        stat,
        abs_action,
        output_max=1.0,
        output_min=-1.0,
        range_eps=1e-7,
        mode=NormalizationMode.MIN_MAX,
    ):
        if mode == NormalizationMode.MIN_MAX or mode == NormalizationMode.Q99:
            if mode == NormalizationMode.MIN_MAX:
                max_tag = "max"
                min_tag = "min"
            elif mode == NormalizationMode.Q99:
                max_tag = "q99"
                min_tag = "q01"
            if not abs_action:
                # Relative action, no normalization. testing.
                # Relative action, scaling only.
                stacked = np.vstack([np.abs(stat[max_tag]), np.abs(stat[min_tag])])
                scale = np.max(stacked, axis=0)
                logging.info(
                    f"[ActionNormalizer] Relative action, Scale: {scale}, no offset."
                )
                return {"scale": 1 / scale, "offset": np.zeros_like(stat["max"])}, stat
            # Normalize position dimension to [-1, 1]
            logging.info("[ActionNormalizer] Absolute action.")
            input_max = stat[max_tag]
            input_min = stat[min_tag]
            input_range = input_max - input_min
            ignore_dim = input_range < range_eps
            input_range[ignore_dim] = output_max - output_min
            scale = (output_max - output_min) / input_range
            offset = output_min - scale * input_min
            offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
        else:
            raise ValueError(f"[ActionNormalizer] Invalid normalization mode: {mode}")
        return {"scale": scale, "offset": offset}, stat

    def get_rot_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example, dtype=np.float32)
        offset = np.zeros_like(example, dtype=np.float32)
        info = {
            "max": np.ones_like(example, dtype=np.float32),
            "min": np.full_like(example, -1, dtype=np.float32),
            "mean": np.zeros_like(example, dtype=np.float32),
            "std": np.ones_like(example, dtype=np.float32),
            "q01": np.zeros_like(example, dtype=np.float32),
            "q99": np.ones_like(example, dtype=np.float32),
        }
        return {"scale": scale, "offset": offset}, info

    def get_gripper_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example, dtype=np.float32) * 2
        offset = np.ones_like(example, dtype=np.float32) * -1
        info = {
            "max": np.ones_like(example, dtype=np.float32),
            "min": np.zeros_like(example, dtype=np.float32),
            "mean": np.ones_like(example, dtype=np.float32) * 0.5,
            "std": np.ones_like(example, dtype=np.float32) * 1 / 12,
            "q01": np.zeros_like(example, dtype=np.float32),
            "q99": np.ones_like(example, dtype=np.float32),
        }
        return {"scale": scale, "offset": offset}, info

    pos_param, pos_info = get_pos_param_info(
        stat=result["pos"], abs_action=abs_action, mode=mode
    )
    rot_param, rot_info = get_rot_param_info(stat=result["rot"])
    gripper_param, gripper_info = get_gripper_param_info(stat=result["gripper"])
    param = dict_apply_reduce(
        [pos_param, rot_param, gripper_param],
        lambda x: np.concatenate(x, axis=-1, dtype=np.float32),
    )
    info = dict_apply_reduce(
        [pos_info, rot_info, gripper_info],
        lambda x: np.concatenate(x, axis=-1, dtype=np.float32),
    )
    # print(param)
    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )


# def action3pts_normalizer_from_stat(stat, abs_action=None):
#     # TODO(Si-Yuan): Test this version from Haojie.
#     result = dict_apply_split(
#         stat, lambda x: {"pos1": x[..., :3], "pos2": x[..., 3:6], "pos3": x[..., 6:9]}
#     )

#     def get_pos_param_info(stat, output_max=1, output_min=-1, range_eps=1e-7):
#         # -1, 1 normalization
#         input_max = stat["max"]
#         input_min = stat["min"]
#         input_range = input_max - input_min
#         ignore_dim = input_range < range_eps
#         input_range[ignore_dim] = output_max - output_min
#         scale = (output_max - output_min) / input_range
#         offset = output_min - scale * input_min
#         offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
#         return {"scale": scale, "offset": offset}, stat

#     pos_param1, pos_info1 = get_pos_param_info(result["pos1"])
#     pos_param2, pos_info2 = get_pos_param_info(result["pos2"])
#     pos_param3, pos_info3 = get_pos_param_info(result["pos3"])
#     param = dict_apply_reduce(
#         [pos_param1, pos_param2, pos_param3], lambda x: np.concatenate(x, axis=-1)
#     )
#     info = dict_apply_reduce(
#         [pos_info1, pos_info2, pos_info3], lambda x: np.concatenate(x, axis=-1)
#     )
#     return SingleFieldLinearNormalizer.create_manual(
#         scale=param["scale"], offset=param["offset"], input_stats_dict=info
#     )


def action_range_normalizer_from_stat(
    stat: Dict[str, Any],
    abs_action: bool,
    # rep: PoseControlRepr | str = PoseControlRepr.ROTATION_6D,
    mode: NormalizationMode = NormalizationMode.MIN_MAX,  # TODO(Siyuan): implement this.
    output_max=1.0,
    output_min=-1.0,
    range_eps=1e-7,
):
    """
    If using relative action, we will only apply scaling, without offset to the action to retain the relativitiy.
    """
    if mode == NormalizationMode.MIN_MAX or mode == NormalizationMode.Q99:
        if mode == NormalizationMode.MIN_MAX:
            max_tag = "max"
            min_tag = "min"
        elif mode == NormalizationMode.Q99:
            max_tag = "q99"
            min_tag = "q01"
        if not abs_action:
            # Relative action, no normalization. testing.
            # Relative action, scaling only.
            stacked = np.vstack([np.abs(stat[max_tag]), np.abs(stat[min_tag])])
            scale = 1 / np.max(stacked, axis=0)
            offset = np.zeros_like(stat["max"])
            logging.info(
                f"[ActionNormalizer] Relative action, Scale: {scale}, no offset."
            )
        else:
            logging.info("[ActionNormalizer] Absolute action.")
            input_max = stat[max_tag]
            input_min = stat[min_tag]
            input_range = input_max - input_min
            ignore_dim = input_range < range_eps
            input_range[ignore_dim] = output_max - output_min
            scale = (output_max - output_min) / input_range
            offset = output_min - scale * input_min
            offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
    else:
        raise ValueError(
            f"[get_linear_normalizer_from_stat] Invalid normalization mode: {mode}"
        )
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, offset=offset, input_stats_dict=stat
    )


# ============================ Robomimic ==================================
def robomimic_abs_action_normalizer_from_stat(stat, rotation_transformer):
    result = dict_apply_split(
        stat, lambda x: {"pos": x[..., :3], "rot": x[..., 3:6], "gripper": x[..., 6:]}
    )

    def get_pos_param_info(stat, output_max=1, output_min=-1, range_eps=1e-7):
        # -1, 1 normalization
        input_max = stat["max"]
        input_min = stat["min"]
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]

        return {"scale": scale, "offset": offset}, stat

    def get_rot_param_info(stat):
        example = rotation_transformer.forward(stat["mean"])
        scale = np.ones_like(example, dtype=np.float32)
        offset = np.zeros_like(example, dtype=np.float32)
        info = {
            "max": np.ones_like(example, dtype=np.float32),
            "min": np.full_like(example, -1, dtype=np.float32),
            "mean": np.zeros_like(example, dtype=np.float32),
            "std": np.ones_like(example, dtype=np.float32),
        }
        return {"scale": scale, "offset": offset}, info

    def get_gripper_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example, dtype=np.float32)
        offset = np.zeros_like(example, dtype=np.float32)
        info = {
            "max": np.ones_like(example, dtype=np.float32),
            "min": np.full_like(example, -1, dtype=np.float32),
            "mean": np.zeros_like(example, dtype=np.float32),
            "std": np.ones_like(example, dtype=np.float32),
        }
        return {"scale": scale, "offset": offset}, info

    pos_param, pos_info = get_pos_param_info(result["pos"])
    rot_param, rot_info = get_rot_param_info(result["rot"])
    gripper_param, gripper_info = get_gripper_param_info(result["gripper"])

    param = dict_apply_reduce(
        [pos_param, rot_param, gripper_param], lambda x: np.concatenate(x, axis=-1)
    )
    info = dict_apply_reduce(
        [pos_info, rot_info, gripper_info], lambda x: np.concatenate(x, axis=-1)
    )

    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )


def robomimic_abs_action_only_normalizer_from_stat(stat):
    result = dict_apply_split(stat, lambda x: {"pos": x[..., :3], "other": x[..., 3:]})

    def get_pos_param_info(stat, output_max=1, output_min=-1, range_eps=1e-7):
        # -1, 1 normalization
        input_max = stat["max"]
        input_min = stat["min"]
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]

        return {"scale": scale, "offset": offset}, stat

    def get_other_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example, dtype=np.float32)
        offset = np.zeros_like(example, dtype=np.float32)
        info = {
            "max": np.ones_like(example, dtype=np.float32),
            "min": np.full_like(example, -1, dtype=np.float32),
            "mean": np.zeros_like(example, dtype=np.float32),
            "std": np.ones_like(example, dtype=np.float32),
        }
        return {"scale": scale, "offset": offset}, info

    pos_param, pos_info = get_pos_param_info(result["pos"])
    other_param, other_info = get_other_param_info(result["other"])

    param = dict_apply_reduce(
        [pos_param, other_param], lambda x: np.concatenate(x, axis=-1)
    )
    info = dict_apply_reduce(
        [pos_info, other_info], lambda x: np.concatenate(x, axis=-1)
    )

    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )


def robomimic_abs_action_only_dual_arm_normalizer_from_stat(stat):
    Da = stat["max"].shape[-1]
    Dah = Da // 2
    result = dict_apply_split(
        stat,
        lambda x: {
            "pos0": x[..., :3],
            "other0": x[..., 3:Dah],
            "pos1": x[..., Dah: Dah + 3],
            "other1": x[..., Dah + 3:],
        },
    )

    def get_pos_param_info(stat, output_max=1, output_min=-1, range_eps=1e-7):
        # -1, 1 normalization
        input_max = stat["max"]
        input_min = stat["min"]
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]

        return {"scale": scale, "offset": offset}, stat

    def get_other_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example, dtype=np.float32)
        offset = np.zeros_like(example, dtype=np.float32)
        info = {
            "max": np.ones_like(example, dtype=np.float32),
            "min": np.full_like(example, -1, dtype=np.float32),
            "mean": np.zeros_like(example, dtype=np.float32),
            "std": np.ones_like(example, dtype=np.float32),
        }
        return {"scale": scale, "offset": offset}, info

    pos0_param, pos0_info = get_pos_param_info(result["pos0"])
    pos1_param, pos1_info = get_pos_param_info(result["pos1"])
    other0_param, other0_info = get_other_param_info(result["other0"])
    other1_param, other1_info = get_other_param_info(result["other1"])

    param = dict_apply_reduce(
        [pos0_param, other0_param, pos1_param, other1_param],
        lambda x: np.concatenate(x, axis=-1),
    )
    info = dict_apply_reduce(
        [pos0_info, other0_info, pos1_info, other1_info],
        lambda x: np.concatenate(x, axis=-1),
    )

    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )

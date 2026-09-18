"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-08 12:19:21
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-11 17:57:03
FilePath: /code/policy_learning_pipline/robot_learning/policy/normalize/factory.py
Description:

"""

import torch
import logging
import numpy as np
from robot_common.constants import (
    OBS_NORMALIZER_KEY_PREFIX,
    ACTION_NORMALIZER_KEY_PREFIX,
)
from robot_common.data_structs import (
    FeatureType,
    PoseControlRepr,
    RotationRepr,
    PolicyFeatureMeta,
)
from robot_common.utils.pytorch_util import (
    dict_apply,
    dict_apply_reduce,
)
from robot_common.data_types import NormalizationMode
from robot_common.dataset.dataset_utils.normalize_util import (
    get_image_normalizer,
    get_linear_normalizer_from_stat,
    pose_normalizer_from_stat,
    action_normalizer_from_stat,
    action_range_normalizer_from_stat,
)
from policy_learning.policy.modules.normalize.normalizer import (
    SingleFieldLinearNormalizer,
    LinearNormalizer,
)


NORMALIZER_MAP = {
    # Image features
    OBS_NORMALIZER_KEY_PREFIX.format(
        FeatureType.VISUAL
    ): get_image_normalizer,
    OBS_NORMALIZER_KEY_PREFIX.format(
        FeatureType.IMAGE
    ): get_image_normalizer,
    OBS_NORMALIZER_KEY_PREFIX.format(
        FeatureType.VIDEO
    ): get_image_normalizer,
    # Pose-related features
    OBS_NORMALIZER_KEY_PREFIX.format(
        RotationRepr.ROTATION_6D
    ): pose_normalizer_from_stat,
    OBS_NORMALIZER_KEY_PREFIX.format(
        RotationRepr.ROT_VEC
    ): pose_normalizer_from_stat,
    # Action normalizers
    ACTION_NORMALIZER_KEY_PREFIX.format(
        PoseControlRepr.ROTATION_6D
    ): action_normalizer_from_stat,
    ACTION_NORMALIZER_KEY_PREFIX.format(
        PoseControlRepr.POINTS_3
    ): action_range_normalizer_from_stat,
    ACTION_NORMALIZER_KEY_PREFIX.format(
        PoseControlRepr.POINTS_4
    ): action_range_normalizer_from_stat,
}
_DEFAULT_NORMALIZER = get_linear_normalizer_from_stat


def make_normalizer(
    input_features: dict[str, PolicyFeatureMeta],
    output_features: dict[str, PolicyFeatureMeta],
    dataset_stats: dict[str, dict[str, torch.Tensor]],
    use_relative_action: bool,
    normalization_mapping: dict[str, NormalizationMode] = None,
) -> LinearNormalizer:
    """
    TODO(siyuan): this is a very very ungly implementation, refactor it.

    How can we handle the composition of noramlizer more elegantly?
    """
    # if not dataset_stats:
    #     return None
    normalizer = LinearNormalizer()
    # Query the stats for the input features.
    for key, meta in input_features.items():
        this_normalizer = make_feature_normalizer(
            key,
            meta,
            dataset_stats,
            normalization_mapping,
            OBS_NORMALIZER_KEY_PREFIX
        )
        if this_normalizer is None:
            logging.warning(
                f"No normalizer created for key {key}, assuming no normalization is needed."
            )
            continue
        normalizer[key] = this_normalizer
    # Query the stats for the output features.
    # output_normalizers = []
    for key, meta in output_features.items():
        # If the feature is composed of multiple keys, query the stats for all of them.
        this_normalizer = make_feature_normalizer(
            key,
            meta,
            dataset_stats,
            normalization_mapping,
            ACTION_NORMALIZER_KEY_PREFIX,
            abs_action=not use_relative_action,
        )
        if this_normalizer is None:
            logging.warning(f"No normalizer created for key {key}, assuming no normalization is needed.")
            continue
        normalizer[key] = this_normalizer
    return normalizer


def make_feature_normalizer(
    key: str,
    meta: PolicyFeatureMeta,
    dataset_stats: dict[str, dict[str, torch.Tensor]],
    normalization_mapping: dict[str, NormalizationMode],
    normalizer_key_prefix: str,
    **kwargs,
):
    composed_metas = meta.compose
    if composed_metas:
        # If this feature is composed of multiple features,
        # we need to query the stats for all of them.
        this_normalizers = []
        for sub_key, sub_meta in composed_metas.items():
            # print(f"sub_key: {su[pb_key}, sub_meta: {sub_meta}")
            stats = dataset_stats.get(sub_key, None)
            if stats is None:
                raise ValueError(f"Stats for key {sub_key} not found.")
            try:
                rep = sub_meta.get("rep", None)  # Determine if the feature is pose-related
                if rep:
                    normalizer_type = normalizer_key_prefix.format(rep)
                else:
                    normalizer_type = normalizer_key_prefix.format(sub_meta["dtype"])
                mode = normalization_mapping.get(
                    sub_meta.dtype, NormalizationMode.MIN_MAX
                )
                logging.info(
                    f"{key}: {sub_key} of {sub_meta.dtype} mode: {mode}, normalizer_type: {normalizer_type}"
                )
                this_normalizers.append(
                    make_single_key_normalizer(
                        normalizer_type,
                        stats,
                        mode=mode,
                        **kwargs
                    )
                )
            except Exception as e:
                logging.error(
                    f"Error creating normalizer for key {key}: {sub_key}, meta: {sub_meta}, stats: {stats}."
                )
                raise e
        return compose_normalizers(this_normalizers)
    else:
        stats = dataset_stats.get(key, None)
        if stats is None:
            # raise ValueError(f"Stats for key {key} not found.")
            logging.warning(f"Stats for key {key} not found.")
            return None
        try:
            # If this feature is not composed of multiple features,
            # we can directly query the stats for it.
            rep = meta.get("rep", None)  # Determine if the feature is pose-related
            if rep:
                normalizer_type = normalizer_key_prefix.format(rep)
            else:
                normalizer_type = normalizer_key_prefix.format(meta["dtype"])
            mode = normalization_mapping.get(meta.dtype, NormalizationMode.MIN_MAX)

            logging.info(
                f"{key} of {meta.dtype} mode: {mode}, normalizer_type: {normalizer_type}"
            )
        except Exception as e:
            logging.error(
                f"Error creating normalizer for key {key}, meta: {meta}, stats: {stats}."
            )
            raise e
        return make_single_key_normalizer(normalizer_type, stats, mode=mode, **kwargs)


def make_single_key_normalizer(
    normalizer_type, stats, mode: NormalizationMode, **kwargs
):
    if normalizer_type in NORMALIZER_MAP:
        return NORMALIZER_MAP[normalizer_type](stats, mode=mode, **kwargs)
    else:
        return _DEFAULT_NORMALIZER(stats, mode=mode, **kwargs)


def compose_normalizers(normalizer_list: list[SingleFieldLinearNormalizer]):
    assert isinstance(normalizer_list, list), "Normalizer list must be a list."
    if len(normalizer_list) == 1:
        return normalizer_list[0]
    params_list = []
    info_list = []
    for normalizer in normalizer_list:
        this_info_dict = dict(normalizer.params_dict.pop("input_stats"))
        this_info_dict = dict_apply(this_info_dict, lambda x: x.detach().cpu().numpy())
        this_params = dict(normalizer.params_dict)
        this_params = dict_apply(this_params, lambda x: x.detach().cpu().numpy())
        params_list.append(this_params)
        info_list.append(this_info_dict)
    params_list = dict_apply_reduce(params_list, lambda x: np.concatenate(x, axis=-1))
    info_list = dict_apply_reduce(info_list, lambda x: np.concatenate(x, axis=-1))
    return SingleFieldLinearNormalizer.create_manual(
        scale=params_list["scale"],
        offset=params_list["offset"],
        input_stats_dict=info_list,
    )

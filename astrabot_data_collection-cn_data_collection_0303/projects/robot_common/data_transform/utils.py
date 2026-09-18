"""
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-14 16:25:52
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-11 01:46:23
FilePath: /rndcode/projects/robot_common/data_transform/utils.py
Description: Utilities for data transform for feature meta.
"""

import logging
from typing import Dict, List, Any
from collections import OrderedDict
import torch
import numpy as np

from robot_common.data_transform.base_transforms import (
    DataTransform,
    DictMatchedTransform,
    DictSharedTransform,
    RepackDictTransform,
    CompositeDataTransform,
)
from robot_common.data_transform.robot_transforms import (
    PoseConversionTransform,
    ActionConversionTransform,
    EEFActionOutputTransform,
)
from robot_common.data_transform.array_transforms import (
    AddNoiseTransform,
)

from robot_common.data_structs import PolicyFeatureMeta
from robot_common.constants import RotationRepr, PoseControlRepr

# from robot_common.utils.dict_util import dict_getattr_nested
from robot_common.constants import (
    ACTION,
    OBS_STATE_POSE,
    OBS_STATE_PREFIX,
)
from robot_common.utils.pytorch_util import dict_getattr_nested
from robot_common.data_types import FeatureType, ActionType
from robot_common.dataset.dataset_utils.utils import DEFAULT_FEATURES


DictTransformType = DictMatchedTransform | DictSharedTransform


def keys_affected_after_transform(
    dataset_postprocessor: DataTransform
) -> List[str]:
    """
    Used to resolve if the dataset_postprocessor is applied on any low-dim state keys,
    which will affect the data distribution
    and hence the normalization stats need to be updated in LeRobot Training Dataset.

    This function would look for the transforms that are applied on the low-dim state keys,
    i.e., the keys with the `OBS_STATE_PREFIX` prefix.

    Returns:
        List[str]: The list of low-dim state keys that are affected by the dataset_postprocessor.
    """
    if not isinstance(dataset_postprocessor, DictTransformType):
        # Only the two types of dictionary transforms are supported.
        return []
    keys_affected = []
    # Exclude transforms that does not affect the data distribution.
    excluded_transforms = [
        AddNoiseTransform,
    ]
    for keys, tfs in dataset_postprocessor.transform_fn.items():
        if isinstance(keys, str):
            keys = (keys,)
        for this_key in keys:
            if this_key.startswith(OBS_STATE_PREFIX):
                # Resolve the tfs
                if not isinstance(tfs, list):
                    tfs = [tfs]
                for tf in tfs:
                    if tf.__class__ not in excluded_transforms:
                        # Determine that the tf will affect the data distribution.
                        keys_affected.append(this_key)
                        break
    return keys_affected


def resolve_output_repr(
    transform: DataTransform | list[DataTransform],
    features: Dict[str, PolicyFeatureMeta],
) -> Dict[str, PolicyFeatureMeta]:
    """
    Resolve the output repr of pose and action keys after transforms.
    """
    if isinstance(transform, list):
        update_reps = {}
        for tf in transform:
            update_reps.update(resolve_updated_key_repr(tf))
    else:
        update_reps = resolve_updated_key_repr(transform)
    for key, new_repr in update_reps.items():
        if key in features:
            features[key]["rep"] = new_repr
        else:
            logging.warning(f"Key {key} not found in the features, assuming it's explicitly excluded.")
    return features


def resolve_updated_key_repr(
    transform: DataTransform,
) -> Dict[str, RotationRepr | PoseControlRepr]:
    """
    Resolve the output repr of pose and action keys after one transform,
    packed by dictionary transfroms.
    """
    update_reps = {}
    if isinstance(transform, DictMatchedTransform | DictSharedTransform):
        for applied_key, tfs in transform.transform_fn.items():
            this_to_repr = None
            if isinstance(tfs, list):
                for tf in tfs:
                    if isinstance(
                        tf,
                        PoseConversionTransform
                        | ActionConversionTransform
                        | EEFActionOutputTransform,
                    ):
                        this_to_repr = tf.to_repr
            else:
                if isinstance(
                    tfs,
                    PoseConversionTransform
                    | ActionConversionTransform
                    | EEFActionOutputTransform,
                ):
                    this_to_repr = tfs.to_repr
            if this_to_repr is not None:
                if isinstance(applied_key, str):
                    update_reps[applied_key] = this_to_repr
                elif isinstance(applied_key, tuple):
                    for key in applied_key:
                        update_reps[key] = this_to_repr
    return update_reps


def resolve_composed_keys(
    transform: RepackDictTransform | CompositeDataTransform,
) -> Dict[str, tuple[str, ...]]:
    """
    Resolve the composed keys and their corresponding tuples in the data dictionary.
    We have an assumption here that there is only one RepackDictTransform in the transform chain.
    """

    def exclude_any(pattern: tuple | str, exclude_keys: tuple) -> tuple:
        if isinstance(pattern, str):
            pattern = (pattern, -1)
        banned = set(exclude_keys)  # O(m)
        return tuple(x for x in pattern if x not in banned)  # O(n)

    composed_keys = {}
    exclude_keys = None
    if isinstance(transform, RepackDictTransform):
        composed_keys = transform.get_composed_keys().copy()
        # print(f"repack dict transform composed keys: {composed_keys}")
        exclude_keys = transform.exclude
    elif isinstance(transform, CompositeDataTransform):
        for tf in transform.transforms:
            if isinstance(tf, RepackDictTransform):
                composed_keys = tf.get_composed_keys().copy()
                exclude_keys = tf.exclude
                break
    if exclude_keys is not None and len(exclude_keys) > 0:
        # Iterate over a list copy to avoid "dictionary changed size during iteration" error
        for output_key, pattern in list(composed_keys.items()):
            filtered_pattern = exclude_any(pattern, exclude_keys)
            if len(filtered_pattern) == 0 or (
                len(filtered_pattern) == 1
                and isinstance(filtered_pattern[0], int | float)
            ):
                # This is the only key exists in the pattern, hence remove the output key.
                composed_keys.pop(output_key)
            else:
                composed_keys[output_key] = filtered_pattern
    return composed_keys


def transform_feature_meta(
    features: Dict[str, PolicyFeatureMeta],
    data_transform: DataTransform | List[DataTransform],
    is_tensor: bool = False,
    steps: int | None = None,
    batch_size: int | None = None,
):
    """
    Added: convert our config features to lerobot feature meta.

    Note: What we get from task_config.feature is the raw feature from the robot and task env,
    which might be different from the feature we want to save in the dataset because of the
    pre-dataset data transform.

    Hence, we will need to figure out the feature meta after the data transform.
    """
    if not isinstance(data_transform, list):
        data_transform = [data_transform]
    processed_obs_dict = update_feature_meta_after_transform(
        features,
        data_transform,
        is_tensor=is_tensor,
        steps=steps,
        batch_size=batch_size,
    )[-1]

    features = resolve_output_repr(
        transform=data_transform,
        features=processed_obs_dict,
    )
    # logging.info(f"Resolved dataset features: {features}")
    return features


def dataset_to_policy_features(
    post_dataset_features: Dict[str, Dict],
    model_preprocessor: DataTransform | List[DataTransform],
):
    """
    convert dataset features to policy inputs and outputs.

    Returns:
        input_features: Dict[str, PolicyFeatureMeta]
        output_features: Dict[str, PolicyFeatureMeta]
    """
    policy_feature_shapes = transform_feature_meta(
        post_dataset_features,
        model_preprocessor,
        is_tensor=True,
        steps=1,
    )
    # Update the composed keys:
    composed_keys = resolve_composed_keys(model_preprocessor)

    for composed_key, component_keys in composed_keys.items():
        component_meta = OrderedDict()
        if isinstance(component_keys, str):
            dtype = post_dataset_features[component_keys]["dtype"]
        else:
            dtype = None
            for i in range(len(component_keys) - 1):
                component_meta[component_keys[i]] = post_dataset_features[
                    component_keys[i]
                ]
                if hasattr(component_meta[component_keys[i]], "rep"):
                    action_repr = component_meta[component_keys[i]].rep
                if dtype is None:
                    dtype = component_meta[component_keys[i]].dtype
            policy_feature_shapes[composed_key].compose = component_meta
            # HACK: We need more careful handling of the dtype, but it's not a big deal for now.
            # dtype = next(iter(component_meta.values()))["dtype"]
        policy_feature_shapes[composed_key].dtype = dtype
    if ACTION in policy_feature_shapes:
        action_meta = policy_feature_shapes.pop(ACTION)
        action_meta["rep"] = action_repr  # TODO: This is not needed to be honest.
        action_feature_shapes = {ACTION: action_meta}
    else:
        # TODO: Output features
        action_feature_shapes = {
            k: v for k, v in policy_feature_shapes.items()
            if k.startswith(ACTION)
        }
    return policy_feature_shapes, action_feature_shapes


def init_dummy_features(
    features: Dict[str, PolicyFeatureMeta | Dict],
    is_tensor: bool = False,
    batch_size: int | None = None,
    steps: int | None = None,
):
    dummy_obs_dict = {}
    for key, feature_meta in features.items():
        if key in DEFAULT_FEATURES:
            continue
        shape = feature_meta["shape"]
        if shape == ():
            # TODO: Temporary solution to handle the case that the feature is not defined.
            continue

        if steps is not None:
            shape = (steps, *shape)
        if batch_size is not None:
            shape = (batch_size, *shape)

        if (
            feature_meta["dtype"] == "video"
            or feature_meta["dtype"] == "image"
            or feature_meta["dtype"] == "visual"
        ):
            if is_tensor:
                if len(shape) == 3 and (shape[-1] == 3 or shape[-1] == 1):
                    shape = (shape[-1], shape[0], shape[1])
                elif len(shape) == 4 and (shape[-1] == 3 or shape[-1] == 1):
                    shape = (shape[0], shape[-1], shape[1], shape[2])
                elif len(shape) not in [3, 4]:
                    raise NotImplementedError(f"Unsupported video shape: {shape}")
                # else:
                #     raise NotImplementedError(f"Unsupported video shape: {shape}")
            elif not is_tensor and feature_meta.get("names", None):
                if len(shape) == 3 and (shape[0] == 3 or shape[0] == 1):
                    shape = (shape[1], shape[2], shape[0])
                elif len(shape) == 4 and (shape[0] == 3 or shape[0] == 1):
                    shape = (shape[1], shape[2], shape[0], shape[3])
                elif len(shape) not in [3, 4]:
                    raise NotImplementedError(f"Unsupported video shape: {shape}")
                # else:
                #     raise NotImplementedError(f"Unsupported video shape: {shape}")
        if is_tensor:
            dummy_obs_dict[key] = torch.rand(shape)
        else:
            dummy_obs_dict[key] = np.random.rand(*shape)
    return dummy_obs_dict


def update_feature_meta_after_transform(
    features: Dict[str, PolicyFeatureMeta | Dict],
    data_transform: List[DataTransform],
    is_tensor: bool = False,
    batch_size: int | None = None,
    steps: int | None = None,
) -> List[Dict[str, PolicyFeatureMeta]]:
    """
    Update the feature meta after the data transform.
    """
    # logging.info(f"Dataset postprocessor: {features}")
    dummy_obs_dict = init_dummy_features(features, is_tensor, batch_size, steps)
    feature_metas = []

    for tf in data_transform:
        processed_obs_dict = tf(dummy_obs_dict)

        shape_start_index = 0
        if steps is not None:
            shape_start_index += 1
        if batch_size is not None:
            shape_start_index += 1

        def _get_dict_of_shape(
            data: Dict[str, Any],
            keys: List[str] = [],
            feature_meta: Dict[str, PolicyFeatureMeta] = {},
            outmost_dict: bool = True,
        ) -> Dict[str, tuple]:
            if isinstance(data, np.ndarray | torch.Tensor):
                # HACK(refact): This is a temporary solution.
                try:
                    this_original_meta = dict_getattr_nested(feature_meta, keys)
                    if this_original_meta is None:
                        this_original_meta = {}
                    data_ndim = len(data.shape)
                    if data_ndim == shape_start_index and data.shape[-1] == steps:
                        this_shape = (1,)
                    else:
                        this_shape = tuple(data.shape[shape_start_index:])
                    return PolicyFeatureMeta(
                        dtype=this_original_meta.get("dtype", None),
                        shape=this_shape,
                        rep=this_original_meta.get("rep", None),
                        compose=this_original_meta.get("compose", None),
                    )
                except Exception:
                    # logging.warning(f"The sha {keys}: {str(e)}")
                    return PolicyFeatureMeta(
                        shape=tuple(data.shape[shape_start_index:]),
                    )
            elif isinstance(data, Dict) and outmost_dict:
                # TODO: what if the feature is a dict?
                return {
                    k: _get_dict_of_shape(
                        v, keys + [k], feature_meta, outmost_dict=False
                    )
                    for k, v in data.items()
                }
            else:
                logging.warning(
                    f"[data_transform_parser] Unsupported data type: {type(data)}"
                )
                return PolicyFeatureMeta(shape=())

        shape_meta = _get_dict_of_shape(
            processed_obs_dict, keys=[], feature_meta=features, outmost_dict=True
        )
        # # TODO: This is a temp solution to handle repacked features.
        # repack_tf = None
        # if isinstance(data_transform, RepackDictTransform):
        #     repack_tf = data_transform
        # elif isinstance(data_transform, list) and isinstance(data_transform[-1], RepackDictTransform):
        #     repack_tf = data_transform[-1]
        # if repack_tf:
        #     pattern = repack_tf.pattern
        #     for key, repack_pattern in pattern.items():
        #         shape_meta[key] = ()
        feature_metas.append(shape_meta)
        dummy_obs_dict = processed_obs_dict
    return feature_metas


def convert_feature_meta_to_lerobot_features(
    cfg_features: Dict[str, PolicyFeatureMeta],
) -> Dict[str, Dict[str, Any]]:
    features = {}
    for key, feature_meta in cfg_features.items():
        match feature_meta.dtype:
            # TODO(refactor): Can use PolicyFeatureMeta to replace this.
            case FeatureType.VISUAL:
                if len(feature_meta.shape) == 3 and (
                    feature_meta.shape[0] == 3 or feature_meta.shape[0] == 1
                ):
                    # Convert from (3, H, W) to (H, W, 3)
                    image_shape = (
                        feature_meta.shape[1],
                        feature_meta.shape[2],
                        feature_meta.shape[0],
                    )
                else:
                    image_shape = feature_meta.shape
                features[key] = {
                    "dtype": "video",  # We don't use image dtype.
                    "shape": image_shape,
                    "names": ["height", "width", "channel"],
                }
            case FeatureType.STATE:
                if feature_meta.rep is None:
                    if key.startswith(OBS_STATE_POSE):
                        raise ValueError(
                            f"Pose feature {key} has no representation specified."
                        )
                    features[key] = {
                        "dtype": "float32",
                        "shape": feature_meta.shape,
                        "names": None,
                    }
                else:
                    # if convert_to_dataset_meta:
                    features[key] = {
                        "dtype": "float32",
                        "rep": feature_meta.rep.value,
                        "shape": feature_meta.shape,
                        "names": None,
                    }
            case ActionType.POSE_GRIPPER | ActionType.POSE:
                features[key] = {
                    "dtype": "float32",
                    "shape": feature_meta.shape,
                    "rep": feature_meta.rep.value,
                    "names": None,
                }
            case ActionType.JOINT:
                # Joint action: relative joint angle deltas + gripper.
                # Store "joint" as rep marker for round-trip reconstruction.
                features[key] = {
                    "dtype": "float32",
                    "shape": feature_meta.shape,
                    "rep": "joint",
                    "names": None,
                }
            case _:
                features[key] = {
                    "dtype": "float32",
                    "shape": feature_meta.shape,
                    "names": None,
                }
    return features


def convert_lerobot_features_to_policy_features(
    lerobot_features: Dict[str, Dict[str, Any]],
) -> Dict[str, PolicyFeatureMeta]:
    """
    TODO: This is not tested thoroughly.
    Convert lerobot dataset features to policy feature meta.
    This is the inverse of convert_feature_meta_to_lerobot_features.
    """
    cfg_features = {}
    for key, feature_dict in lerobot_features.items():
        dtype = feature_dict.get("dtype", "float32")
        shape = feature_dict.get("shape", ())
        rep = feature_dict.get("rep", None)

        # Determine the feature type based on dtype and other properties
        if dtype in ["video", "image"]:
            # Convert from (H, W, C) to (C, H, W) for visual features
            if len(shape) == 3 and (shape[-1] == 3 or shape[-1] == 1):
                # Convert from (H, W, 3) to (3, H, W)
                feature_shape = (shape[2], shape[0], shape[1])
            else:
                feature_shape = shape

            cfg_features[key] = PolicyFeatureMeta(
                dtype=FeatureType.VISUAL,
                shape=feature_shape,
                rep=None,
                compose=None,
            )
        elif rep is not None:
            # Feature with representation (pose or action)
            if key.startswith(OBS_STATE_POSE):
                feature_dtype = FeatureType.STATE
            elif rep == "joint":
                # Joint action: relative joint angle deltas
                feature_dtype = ActionType.JOINT
            elif key == ACTION or key.startswith("action"):
                # Determine if it's POSE or POSE_GRIPPER based on representation
                feature_dtype = (
                    ActionType.POSE_GRIPPER
                )  # TODO: this is hardcoded for now.
            else:
                feature_dtype = FeatureType.STATE

            # Convert rep from string to enum if needed
            if isinstance(rep, str):
                # Try to convert to RotationRepr or PoseControlRepr
                try:
                    rep_enum = RotationRepr(rep)
                except ValueError:
                    try:
                        rep_enum = PoseControlRepr(rep)
                    except ValueError:
                        rep_enum = rep
            else:
                rep_enum = rep

            cfg_features[key] = PolicyFeatureMeta(
                dtype=feature_dtype,
                shape=shape,
                rep=rep_enum,
                compose=None,
            )
        else:
            # Default to float32 state feature
            cfg_features[key] = PolicyFeatureMeta(
                dtype=FeatureType.STATE if dtype == "float32" else dtype,
                shape=shape,
                rep=None,
                compose=None,
            )

    return cfg_features

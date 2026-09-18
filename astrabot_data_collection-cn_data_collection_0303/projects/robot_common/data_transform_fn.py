"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-11 16:29:16
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-11 17:50:35
FilePath: /code/projects/robot_learning/robot_learning/common/data_transform_fn.py
Description:
1.  Unified data transform interface for all kinds of data.
2.  All the transforms should be frozen dataclasses that can be serialized;
    Can also be called as functions.
"""
import copy
import torch
import random
import draccus
import numpy as np
from typing import Any
import torch.nn.functional as F
from typing import Dict, List, Tuple
import torchvision.transforms.v2 as v2
from dataclasses import dataclass, field
from robot_common.constants import ACTION_PREFIX
from robot_common.data_types import RotationRepr
from robot_common.utils.transform_util import Transform
from robot_common.data_structs import PoseGripperAction

ArrayType = np.ndarray | torch.Tensor
MaybeDict = Dict | None

# ============================== Base Data Transform Interface ==============================
@dataclass(frozen=True)
class DataTransform(draccus.ChoiceRegistry):
    """
    Very general data transform.

    If defining a costomized transform, you should inherit from this class.
    """
    # _exclude_from_meta: bool = False

    def __call__(self, data: Dict, metadata: MaybeDict = None, **kwargs) -> Dict | Tuple[Dict, MaybeDict]:
        raise NotImplementedError("Subclass must implement __call__")

@DataTransform.register_subclass("none")
@dataclass(frozen=True)
class EmptyDataTransform(DataTransform):
    """
    Empty data transform.

    If defining a costomized transform, you should inherit from this class.
    """

    def __call__(
        self, data: ArrayType | Dict[str, Any], **kwargs
    ) -> ArrayType | Dict[str, Any]:
        return data


@DataTransform.register_subclass("composite")
@dataclass(frozen=True)
class CompositeDataTransform(DataTransform):
    """
    A composite transform that applies a sequence of transforms in order.

    Defaults to empty transform.
    """

    transforms: list[DataTransform] = field(default_factory=list)

    def __call__(self, data: Dict, **kwargs) -> Dict:
        for transform in self.transforms:
            data = transform(data, **kwargs)
        return data


# def compose_dict_transforms(transforms: list[DataTransform | DictDataTransform]) -> CompositeDataTransform:
#     """
#     Compose a sequence of transforms into a single transform.
#     """
#     return CompositeDataTransform(transforms)


# @DataTransform.register_subclass("Dict")
# @dataclass(frozen=True)
# class DictDataTransform(DataTransform):
#     """
#     Declaration that the transform is applied to the dictionary.
#     """
#     transform_fn: Dict[str, list[DataTransform] | DataTransform] = field(default_factory=dict)


@DataTransform.register_subclass("dict_matched")
@dataclass(frozen=True)
class DictMatchedTransform(DataTransform):
    """
    Key-specific transforms are stored in a dictionary.
    Apply to the corresponding key in the dictionary.

    Strict mapping from key to transform.
    """
    transform_fn: Dict[str, List[DataTransform]] = field(default_factory=dict)
    # If True, will not raise error if the key is not found in the data.
    tolerant_missing_keys: bool = True

    def __call__(self, data: Dict, **kwargs) -> Dict:
        for key, fn_list in self.transform_fn.items():
            if key not in data:
                if not self.tolerant_missing_keys:
                    raise ValueError(f"Key {key} not found in the data.")
                else:
                    continue

            for fn in fn_list:
                data[key] = fn(data[key], **kwargs)
        return data


@DataTransform.register_subclass("dict_shared")
@dataclass(frozen=True)
class DictSharedTransform(DataTransform):
    """
    Key-specific transforms are stored in a dictionary.
    and apply to the corresponding key in the dictionary.

    Single transfrom may be shared by multiple keys.
    """

    transform_fn: Dict[tuple[str, ...], List[DataTransform]] = field(
        default_factory=dict
    )
    # If True, will not raise error if the key is not found in the data.
    tolerant_missing_keys: bool = True

    def __call__(self, data: Dict, **kwargs) -> Dict:
        for keys, fn_list in self.transform_fn.items():
            if isinstance(keys, Tuple | List):
                for key in keys:
                    if key not in data:
                        if not self.tolerant_missing_keys:
                            raise ValueError(f"Key {key} not found in the data.")
                        else:
                            continue
                    if isinstance(fn_list, List):
                        for fn in fn_list:
                            data[key] = fn(data[key], **kwargs)
                    else:
                        raise ValueError(f"Unsupported fn_list type: {type(fn_list)}")
            elif isinstance(keys, str):
                if isinstance(fn_list, List):
                    if key not in data:
                        if not self.tolerant_missing_keys:
                            raise ValueError(f"Key {key} not found in the data.")
                        else:
                            continue
                    for fn in fn_list:
                        data[keys] = fn(data[keys], **kwargs)
                else:
                    raise ValueError(f"Unsupported fn_list type: {type(fn_list)}")
            else:
                raise ValueError(f"Unsupported keys type: {type(keys)}")
        return data


@DataTransform.register_subclass("dict_modality")
@dataclass(frozen=True)
class DictModalityTransform(DataTransform):
    """
    TODO: This is experimental. Slow implementation.

    Usage:
    transform: {
        "MODALITY_PREFIX": [
            "transform_fn_1",
            "transform_fn_2",
            ...
        ]
    }
    """

    transform_fn: Dict[str, List[DataTransform]] = field(
        default_factory=dict
    )
    # If True, will not raise error if the key is not found in the data.
    tolerant_missing_keys: bool = True

    def __call__(
        self,
        data: Dict[str, ArrayType],
        **kwargs
    ) -> Dict[str, ArrayType]:
        
        for modality, fn_list in self.transform_fn.items():
            for key in data.keys():
                if key.startswith(modality):
                    for fn in fn_list:
                        data[key] = fn(data[key], **kwargs)
        return data

# ============================== Pose conversion Transform ==============================
# Provide a unified interface for pose conversion by wrapping the Transform.convert.
# @DataTransform.register_subclass("pose")
# @dataclass(frozen=True)
# class PoseTransform(DataTransform):
#     """
#     Pose conversion related abstract class.
#     """


@DataTransform.register_subclass("pose_conversion")
@dataclass(frozen=True)
class PoseConversionTransform(DataTransform):
    """
    Convert the pose to the desired representation.
    """

    from_repr: RotationRepr | str | None = None
    to_repr: RotationRepr | str | None = None
    from_kwargs: Dict = field(default_factory=dict)
    to_kwargs: Dict = field(default_factory=dict)
    # Additional kwargs for the conversion.
    kwargs: Dict = field(default_factory=dict)  # TODO: deprecate this

    def __call__(self, data: ArrayType, **kwargs):
        to_tensor = isinstance(data, torch.Tensor)
        if not to_tensor:
            data = np.asarray(data)
        
        # Handle batched quaternion input (e.g. shape (4, 2, 4))
        if len(data.shape) > 2:
            # Process each batch separately
            batch_size = data.shape[0]
            converted_batches = []
            for i in range(batch_size):
                # Convert each batch
                cpu_data = data[i].cpu()
                converted = Transform.convert(
                    cpu_data,
                    from_rep=self.from_repr,
                    to_rep=self.to_repr,
                    from_kwargs=self.from_kwargs,
                    to_kwargs=self.to_kwargs,
                    **self.kwargs,  # TODO: deprecate this
                )
                converted_torch = torch.from_numpy(converted).to(data.device)
                converted_batches.append(converted_torch)
            
            # Stack the converted batches
            if to_tensor:
                return torch.stack(converted_batches)
            else:
                return np.stack(converted_batches)
        else:
            # Original behavior for non-batched input
            if not to_tensor:
                return Transform.convert(
                    data,
                    from_rep=self.from_repr,
                    to_rep=self.to_repr,
                    from_kwargs=self.from_kwargs,
                    to_kwargs=self.to_kwargs,
                    **self.kwargs,  # TODO: deprecate this
                )
            else:
                # Move tensor to CPU before conversion
                cpu_data = data.cpu()
                converted = Transform.convert(
                    cpu_data,
                    from_rep=self.from_repr,
                    to_rep=self.to_repr,
                    from_kwargs=self.from_kwargs,
                    to_kwargs=self.to_kwargs,
                    **self.kwargs,  # TODO: deprecate this
                )
                # Move back to original device if needed
                if to_tensor:
                    return torch.from_numpy(converted).to(data.device)
                return converted


@DataTransform.register_subclass("action_conversion")
@dataclass(frozen=True)
class ActionConversionTransform(DataTransform):
    """
    Convert the action to the desired representation.
    TODO: Need to be renamed - indicate that its for pose control action.
    """

    # Additional kwargs for the conversion.
    from_repr: RotationRepr | str
    to_repr: RotationRepr | str | None = None
    from_kwargs: Dict = field(default_factory=dict)
    to_kwargs: Dict = field(default_factory=dict)
    kwargs: Dict = field(default_factory=dict)  # TODO: deprecate this

    def __call__(self, data: ArrayType, **kwargs):
        to_tensor = isinstance(data, torch.Tensor)
        result = PoseGripperAction.convert(
            data,
            from_rep=self.from_repr,
            to_rep=self.to_repr,
            from_kwargs=self.from_kwargs,
            to_kwargs=self.to_kwargs,
            **self.kwargs,  # TODO: deprecate this
        )
        return torch.from_numpy(result) if to_tensor else result


# @dataclass(frozen=True)
# class ActionRelativityTransform(DataTransform):
#     """
#     Acts on dictionary as we need both pose and action in the dictionary.
#     """

#     from_repr: RotationRepr | str
#     to_repr: RotationRepr | str | None = None
#     relativity: ActionRelativity = ActionRelativity.RELATIVE
#     # TODO(refector): is there a better way to do this?
#     action_pose_mapping: Dict[str, str] = field(default_factory=dict)
#     pose_kwargs: Dict = field(default_factory=dict)
#     action_kwargs: Dict = field(default_factory=dict)

#     def __post_init__(self):
#         if self.to_repr is None:
#             object.__setattr__(self, "to_repr", self.from_repr)

#     def __call__(self, data: Dict[str, Any], **kwargs) -> Dict[str, Any]:

#         match self.relativity:
#             case ActionRelativity.RELATIVE:
#                 for action_key, pose_key in self.action_pose_mapping.items():
#                     pose_tf = Transform.from_rep(data[pose_key], **self.pose_kwargs)
#                     to_tensor = isinstance(data[action_key], torch.Tensor)
#                     action_tf = PoseGripperAction.from_rep(
#                         data[action_key], **self.action_kwargs
#                     )
#                     action_tf.to_relative(pose_tf)
#                     if to_tensor:
#                         data[action_key] = torch.from_numpy(
#                             action_tf.to_rep(to_rep=self.to_repr, **self.action_kwargs)
#                         )
#                     else:
#                         data[action_key] = action_tf.to_rep(
#                             to_rep=self.to_repr, **self.action_kwargs
#                         )
#             case ActionRelativity.ABSOLUTE:
#                 for action_key, pose_key in self.action_pose_mapping.items():
#                     pose_tf = Transform.from_rep(data[pose_key], **self.pose_kwargs)
#                     to_tensor = isinstance(data[action_key], torch.Tensor)
#                     action_tf = PoseGripperAction.from_rep(
#                         data[action_key], **self.action_kwargs
#                     )
#                     action_tf.to_absolute(pose_tf)
#                     if to_tensor:
#                         data[action_key] = torch.from_numpy(
#                             action_tf.to_rep(to_rep=self.to_repr, **self.action_kwargs)
#                         )
#                     else:
#                         data[action_key] = action_tf.to_rep(
#                             to_rep=self.to_repr, **self.action_kwargs
#                         )
#         return data


# TODO We need a universal action output transform that can be used for all the robots.
# Include stuffs like - joint control.
# class ActionOutputTransform(DataTransform):
#     """
#     This transform is used to convert the action output to the desired representation for robot to execute.
#     """

#     def __call__(self, data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
#         pass


@DataTransform.register_subclass("eef_action_output")
@dataclass(frozen=True)
class EEFActionOutputTransform(DataTransform):
    """
    TODO(refactor): Experimental transform that compose repr conversion and relativity.

    As they basically initialize a Transform class and then convert the action,
    we can aviod initializing the Transform class twice.
    """
    from_repr: RotationRepr | str
    from_kwargs: Dict = field(default_factory=dict)
    to_repr: RotationRepr | str | None = None
    to_kwargs: Dict = field(default_factory=dict)
    split_pattern: Dict[str, Dict[str, Tuple[int, int]]] | None = None

    def __post_init__(self):
        if self.to_repr is None:
            object.__setattr__(self, "to_repr", self.from_repr)

    def __call__(
        self,
        data: Dict[str, np.ndarray],
        action_pose_mapping: Dict[str, Transform] | None = None,
        interpolation_num: int | None = None,
        action_slice: tuple[int, int] | None = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        This transform is used to convert the action output to the desired representation for robot to execute.
        Procedure:
        - Create action instance from the action tensor.
        (- convert relativity, if desired)
        (- Interpolate the action, if desired)
        - Convert action to array in the desired representation.
        (- slice the action steps, if desired.)

        Args:
            data (Dict[str, Any]): _description_
            action_pose_mapping (Dict[str, str] | None, optional): _description_. Defaults to None.
            interpolation_num (int | None, optional): _description_. Defaults to None.
            action_slice (tuple[int, int] | None, optional): _description_. Defaults to None.

        Returns:
            Dict[str, Any]: _description_
        """
        if self.split_pattern is not None:
            for action_key_to_slice, pattern in self.split_pattern.items():
                original_action = data.pop(action_key_to_slice)
                assert len(original_action.shape) == 2, \
                    "Action should be two dimensional of shape (steps, action_dim)"
                for action_key, slice_range in pattern.items():
                    data[action_key] = original_action[:, slice_range[0]:slice_range[1]]
        for action_key in list(data.keys()):
            if not action_key.startswith(ACTION_PREFIX):
                continue
            this_action = data.pop(action_key)
            # to_tensor = isinstance(this_action, torch.Tensor)
            action_instance = PoseGripperAction.from_rep(
                this_action, from_rep=self.from_repr, **self.from_kwargs
            )
            if action_pose_mapping is not None:
                pose_tf = action_pose_mapping.get(action_key, None)
                # print("pose_tf", pose_tf)
                if pose_tf is not None:
                    # Indicates that the action is relative to pose.
                    action_instance.to_absolute(parent_transform=pose_tf)
            if interpolation_num is not None:
                action_array_processed = action_instance.interpolate(
                    interpolation_num=interpolation_num,
                    to_rep=self.to_repr,
                    **self.to_kwargs,
                )
            else:
                action_array_processed = action_instance.to_rep(
                    to_rep=self.to_repr,
                    **self.to_kwargs,
                )

            if action_slice is not None:
                action_array_processed = action_array_processed[action_slice[0]:action_slice[1]]

            data[action_key] = action_array_processed
        return data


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

    def __call__(self, data: ArrayType, eval_mode: bool = False) -> ArrayType:
        """
        Randomly mask the action.
        """
        if eval_mode:
            return data
        mask_data = random.random() < self.mask_prob
        if mask_data:
            data[..., :] = self.mask_value
        return data


# ============================== Repack Dictionary Transform ==============================
@DataTransform.register_subclass("map_dict")
@dataclass(frozen=True)
class MapDictTransform(DataTransform):
    """
    Repack the dictionary into a new dictionary.
    TODO: Currently it only supports single level to single / nested level.

    E.g.: The original dictionary is:
    data = {
        "observation_states_joint": ...,
        "observation_states_ee_pose": ...,
        "action": ...,
        "termination": ...,
    }

    we can specify the repacking pattern as:
    {
        "obs": {
            "ee_pose": "observation_states_ee_pose",
            "joint": "observation_states_joint",
        },
        "action": ("action", "termination"),
    }

    The output will be:
    {
        "obs": {
            "ee_pose": data["observation_states_ee_pose"],
            "joint": data["observation_states_joint"],
        },
        "action": concat([data["action"], data["termination"]], axis=-1),
    }
    """

    pattern: Dict
    concat_axis: Dict = field(default_factory=dict)  # Axis for concatenation

    def _process_value(
            self, pattern_value: str | tuple | Dict | bool | np.bool_, data: Dict, prefix: str = ""
            ) -> Any:
        if isinstance(pattern_value, str):
            if pattern_value not in data:
                return None  # Return None for missing keys
            return data[pattern_value]
        elif isinstance(pattern_value, tuple):
            # Handle tuples that may contain concatenation axis information
            # If the last element is an integer, treat it as the concatenation axis
            if len(pattern_value) > 1 and isinstance(pattern_value[-1], int):
                keys_to_concat = pattern_value[:-1]
                concat_axis = pattern_value[-1]
            else:
                # If no axis specified, use all elements as keys and default to -1
                keys_to_concat = pattern_value
                concat_axis = -1
            
            # Convert all values to numpy arrays for consistent concatenation
            # Skip missing keys
            arrays = []
            for key in keys_to_concat:
                if key in data:
                    arrays.append(np.asarray(data[key]))
            
            if len(arrays) == 0:
                return None  # Return None if no valid keys found
            
            return np.concatenate(arrays, axis=concat_axis)
        elif isinstance(pattern_value, Dict):
            result = {}
            for k, v in pattern_value.items():
                processed_value = self._process_value(v, data, prefix=prefix + "/" + k)
                if processed_value is not None:
                    result[k] = processed_value
            return result if result else None
        elif isinstance(pattern_value, (bool, np.bool_)):
            return pattern_value
        else:
            raise ValueError(f"Unsupported pattern value type: {type(pattern_value)}")

    def __call__(self, data: Dict, **kwargs) -> Dict:
        result = {}
        for k, v in self.pattern.items():
            processed_value = self._process_value(v, data, prefix=k)
            if processed_value is not None:
                result[k] = processed_value
        return result

    def get_composed_keys(self) -> Dict[str, tuple[str, ...]]:
        """
        Get the composed keys and their corresponding tuples in the data dictionary.
        Returns a dictionary mapping the leaf-level keys to their corresponding tuples.

        Example:
        pattern = {
            "obs": {
                "ee_pose": "observation_states_ee_pose",
                "joint": ("joint1", "joint2")
            },
            "action": ("action1", "action2")
        }

        Returns:
        {
            "obs/joint": ("joint1", "joint2"),
            "action": ("action1", "action2")
        }
        """

        def _find_tuples(
            pattern_value: Any, current_path: str
        ) -> Dict[str, tuple[str, ...]]:
            if isinstance(pattern_value, (tuple, list)):
                return {current_path: tuple(pattern_value)}
            elif isinstance(pattern_value, Dict):
                result = {}
                for key, value in pattern_value.items():
                    new_path = f"{current_path}/{key}" if current_path else key
                    result.update(_find_tuples(value, new_path))
                return result
            return {}

        return _find_tuples(self.pattern, "")


@DataTransform.register_subclass("repack_dict")
@dataclass(frozen=True)
class RepackDictTransform(DataTransform):
    """
    Repack the dictionary into a new dictionary.
    TODO: Support tolerant_missing_keys.

    Pattern: Specify the keys to compose.
    Exclude: Specify the keys to exclude.

    Pattern example:
    Ouput_key: (keys_to_concat, ..., concat_axis)
    {
        "action": ("action1", "action2", -1),
        "d455": ("d455_image", "d455_mask", -3),
        "wrist": "gopro_image",
    }

    Input data:
    {
        "action1": ...,
        "action2": ...,
        "d455": ...,
        "d455_mask": ...,
        "gopro_image": ...,
    }
    Output data:
    {
        "action": concat([action1, action2], axis=-1),
        "d455": concat([d455, d455_mask], axis=-3),
        "wrist": [gopro_image],
    }
    """

    pattern: Dict[str, tuple | str]
    exclude: List[str] | Tuple[str, ...] | None = None  # Record missing keys.
    transform_fn: Dict = field(default_factory=dict)

    tolerant_missing_keys: bool = True

    def __call__(
        self,
        data: Dict[str, ArrayType],
        *,
        eval_mode: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        output = {}
        popped_data_backup = {}  # In case a key is needed multiple times.
        for output_key, pattern in self.pattern.items():
            if isinstance(pattern, str):
                # The case of mapping a single key to a single key.
                if pattern not in popped_data_backup:
                    # This is a hack to avoid popping the same key multiple times.
                    if pattern not in data:
                        if not self.tolerant_missing_keys:
                            raise ValueError(f"Key {pattern} not found in data, data keys: {data.keys()}")
                        else:
                            continue
                    popped_data_backup[pattern] = data.pop(pattern)
                output[output_key] = copy.deepcopy(popped_data_backup[pattern])
                continue

            concat_axis = int(pattern[-1])
            keys_to_concat = pattern[:-1]

            # Collect arrays to concatenate
            arrays = []
            if self.exclude is None:
                excluded_keys = set()

            for key in keys_to_concat:
                # Convert to numpy array if needed
                if key not in popped_data_backup:
                    if key not in data:
                        # TODO: This handle - add to exclude list.
                        if not self.tolerant_missing_keys:
                            raise ValueError(f"Key {key} not found in data, data keys: {data.keys()}")
                        else:
                            if self.exclude is None:
                                excluded_keys.add(key)
                            continue
                    popped_data_backup[key] = data.pop(key)
                value = copy.deepcopy(popped_data_backup[key])
                if isinstance(value, torch.Tensor):
                    arrays.append(value)
                else:
                    # # handle lists
                    arrays.append(np.asarray(value))  # TODO: This is weird.

            if self.exclude is None:
                # logging.debug(f"excluded_state_keys: {excluded_keys}")
                object.__setattr__(self, "exclude", excluded_keys)

            if len(arrays) == 0:
                continue
            # Concatenate arrays
            if isinstance(arrays[0], torch.Tensor):
                output[output_key] = torch.cat(arrays, dim=concat_axis)
            else:
                output[output_key] = np.concatenate(arrays, axis=concat_axis)
        output = {**data, **output}  # output must be after data to update keys with the same name.
        return output

    def get_composed_keys(self) -> Dict[str, tuple[str, ...]]:
        return self.pattern


@DataTransform.register_subclass("split_dict")
@dataclass(frozen=True)
class SplitDictTransform(DataTransform):
    """
    Repack the dictionary into a new dictionary.
    Typically used for splitting the action into multiple actions.

    Usage example:
    output_processor: DictMatchedTransform = field(
        default_factory=lambda: SplitDictTransform(pattern={
            "action": {
                "action_left": "0:10",
                "action_right": "10:20"
            }
        })
    )

    this should take in a dictionary with:
    {
        "action": array with shape (..., 20)
    }
    and output a dictionary with:
    {
        "action_left": action[0:10],
        "action_right": action[10:20],
    }
    """

    pattern: Dict[str, Dict[str, str]] = field(default_factory=dict)
    transform_fn: Dict = field(default_factory=dict)
    

    def _parse_slice(self, slice_str: str) -> slice:
        """Convert string slice representation 'start:end' to slice object"""
        start, end = map(int, slice_str.split(":"))
        return slice(start, end)

    def _split_array(
        self, array: ArrayType, splits: Dict[str, str]
    ) -> Dict:
        result = {}
        for new_key, slice_str in splits.items():
            slice_obj = self._parse_slice(slice_str)
            result[new_key] = array[..., slice_obj]
        return result

    def __call__(self, data: Dict, **kwargs) -> Dict:
        for source_key, splits in self.pattern.items():
            # Get the array to split
            source_array = data.pop(source_key)
            # Get the split results
            split_results = self._split_array(source_array, splits)
            # update with split results
            data.update(split_results)
        return data


@DataTransform.register_subclass("split_array")
@dataclass(frozen=True)
class SplitArrayTransform(DataTransform):
    """
    Repack the dictionary into a new dictionary.
    Typically used for splitting the action into multiple actions.

    Usage example:
    output_processor: DictMatchedTransform = field(
        default_factory=lambda: SplitArrayTransform(pattern={
            "action_left": "0:10",
            "action_right": "10:20"
        })
    )

    Input data:
    np.array with shape (..., 20)
    Output data:
    {
        "action_left": np.array with shape (..., 10),
        "action_right": np.array with shape (..., 10),
    }
    """

    pattern: Dict[str, str] = field(default_factory=dict)
    dim: int = -1
    transform_fn: Dict = field(default_factory=dict)

    def _parse_slice(self, slice_str: str) -> slice:
        """Convert string slice representation 'start:end' to slice object"""
        start, end = map(int, slice_str.split(":"))
        return slice(start, end)

    def _split_array(
        self, array: ArrayType, splits: Dict[str, str]
    ) -> Dict:
        result = {}
        for new_key, slice_str in splits.items():
            slice_obj = self._parse_slice(slice_str)
            result[new_key] = array[..., slice_obj]
        return result

    def __call__(self, data: ArrayType, **kwargs) -> Dict:
        return self._split_array(data, self.pattern)


@DataTransform.register_subclass("inject_default_prompt")
@dataclass(frozen=True)
class InjectDefaultPrompt(DataTransform):
    """
    Inject a default prompt into the data dictionary.
    """

    prompt: str | None

    def __call__(self, data: Dict, **kwargs) -> Dict:
        if self.prompt is not None and "prompt" not in data:
            data["default_prompt"] = np.asarray(self.prompt)
        return data


@DataTransform.register_subclass("dict_to_tensor")
@dataclass(frozen=True)
class DictToTensorTransform(DataTransform):
    """
    Convert the dictionary to a tensor.
    TODO: test this.
    """

    def __call__(self, data: Dict, **kwargs) -> Dict:
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                data[key] = torch.from_numpy(value)
            # Handle nested dictionaries
            elif isinstance(value, Dict):
                data[key] = self.__call__(value)
        return data


@DataTransform.register_subclass("to_numpy")
@dataclass(frozen=True)
class ToNumpyTransform(DataTransform):
    """
    Convert the dictionary to a numpy array.
    TODO: test this.
    """

    def __call__(self, data: Dict, **kwargs) -> Dict:
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                data[key] = value.numpy()
            # Handle nested dictionaries
            elif isinstance(value, Dict):
                data[key] = self.__call__(value)
        return data

# ============================== Noise Data Augmentation ==============================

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

    def __call__(self, img: ArrayType, **kwargs) -> ArrayType:
        # Convert numpy array to torch tensor if needed
        is_numpy = isinstance(img, np.ndarray)
        if is_numpy:
            img = torch.from_numpy(img)
        
        # # Check input dimensions
        # if img.ndim != 4:
        #     raise ValueError(f"(b,c,h,w) expected, but {img.shape}")
        try:
            cur_height, cur_width = img.shape[-2:]  # (h, w)
        except Exception as e:
            print(f"img.shape: {img.shape}")
            raise e
        # Calculate resize dimensions maintaining aspect ratio
        if self.target_shape is not None:
            target_shape = self.target_shape
            ratio = max(cur_width / self.target_shape[1], cur_height / self.target_shape[0])
            resized_height = int(cur_height / ratio)
            resized_width = int(cur_width / ratio)
            if resized_height != cur_height or resized_width != cur_width:
                resized_img = v2.functional.resize(
                    img, size=(resized_height, resized_width)
                )
            else:
                resized_img = img
        elif self.pad_square:
            target_shape = (max(cur_height, cur_width), max(cur_height, cur_width))
            resized_height = cur_height
            resized_width = cur_width
            resized_img = img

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
        img: ArrayType,
        *,
        eval_mode: bool = False,
        **kwargs,
    ) -> ArrayType:
        if eval_mode:
            return img
        # Randomly sample a float between the two degrees
        angle = random.uniform(self.degrees[0], self.degrees[1])
        if abs(angle) > 0.1:
            return v2.functional.rotate(
                img,
                angle,
                v2.InterpolationMode(self.interpolation),
                expand=False,
                fill=self.fill,
            )
        else:
            return img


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
        self, img: ArrayType, *, eval_mode: bool = False, **kwargs
    ) -> ArrayType:
        # Convert numpy array to torch tensor if needed
        is_numpy = isinstance(img, np.ndarray)
        if is_numpy:
            img = torch.from_numpy(img)

        input_shape = tuple(img.shape[-2:])
        # Apply crop based on eval flag
        if not eval_mode and self.random_crop:
            if self.crop_square:
                # Center crop the image to square.
                square_side = min(input_shape)
                img = v2.functional.center_crop(img, (square_side, square_side))
                input_shape = (square_side, square_side)
            # Calculate crop shape once
            crop_shape = (
                int(input_shape[0] * self.crop_ratio),
                int(input_shape[1] * self.crop_ratio),
            )
            # Use functional interface instead of creating transform objects
            img = v2.functional.crop(
                img,
                top=random.randint(0, img.shape[-2] - crop_shape[0] + 1),
                left=random.randint(0, img.shape[-1] - crop_shape[1] + 1),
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
            img = v2.functional.center_crop(img, crop_shape)
        # Apply resize if needed
        if self.output_shape:
            img = v2.functional.resize(img, size=self.output_shape)
        
        # Convert back to numpy if input was numpy
        if is_numpy:
            img = img.numpy()
        
        return img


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

# @dataclass(frozen=True)
# class ImageCroppingResize(DataTransform):
#     """
#     Resize and crop an image to a given size.
#     TODO: Not implemented yet.
#     """
#     target_shape: tuple[int, int]
#     scale: float | tuple[float, float] = 0.9
#     eval_mode: bool = True

#     def __call__(self, img: torch.Tensor) -> torch.Tensor:
#         return v2.functional.resized_crop()


@DataTransform.register_subclass("add_fields")
@dataclass(frozen=True)
class AddFieldsTransform(DataTransform):
    """
    Add new fields to the data dictionary.
    
    This transform allows adding constant values or computed values to the data dictionary.
    
    Example:
        # Add constant fields
        transform = AddFieldsTransform(
            fields={
                "image_mask": {
                    "left_wrist_0_rgb": np.True_,
                    "right_wrist_0_rgb": np.True_,
                    "base_0_rgb": np.True_,
                }
            }
        )
        
        # Add computed fields using functions
        transform = AddFieldsTransform(
            fields={
                "timestamp": lambda data: time.time(),
                "image_count": lambda data: len([k for k in data.keys() if "image" in k])
            }
        )
    """
    fields: Dict[str, Any]
    
    def __call__(self, data: Dict, **kwargs) -> Dict:
        # Create a copy of the data to avoid modifying the original
        result = copy.copy(data)
        
        # Add new fields
        for key, value in self.fields.items():
            if callable(value):
                # If value is a function, call it with the data
                result[key] = value(data)
            else:
                # Otherwise use the value directly
                result[key] = value
            
        return result


@dataclass
class DataTransformConfig(draccus.ChoiceRegistry):
    """
    This is the data processing pipeline that defines the data processing
    for a specific robot-task, that will be shared by training and deployment.
    Defaults to empty transform.

    All the transforms are applied to dictionary.

    Ideally:
    - training pipeline will use the (dataset_postprocessor + model_preprocessor)
    - deployment pipeline will use the (sensor_preprocessor + model_preprocessor) + output_processor
    - record pipeline will use the (sensor_preprocessor)
    """

    # 1. Sensor Preprocessor
    # Process the raw sensor data, including:
    #   - Rotation Repr conversion, if applicable.
    sensor_preprocessor: DataTransform | None = field(default_factory=EmptyDataTransform)
    # 2. Dataset Postprocessor
    # Process the data coming out of LeRobot Dataset.
    # Should not change the structure of the data struct.
    #   - Image Resizing, cropping, etc. Augmentations are applied in dataset, not here.
    #   - repr conversion, if applicable.
    #   - action relativity processing, if applicable.
    dataset_postprocessor: DataTransform | None = field(default_factory=EmptyDataTransform)
    # 3. Model Preprocessor
    # Process the data coming inside of Model.
    #   - Repacking the observation dictionary.
    model_preprocessor: DataTransform | None = field(default_factory=EmptyDataTransform)
    # 4. Action Postprocessor
    # Process the action coming out of Model.
    # For instance, if the action needs repr conversion, relativity processing, split of multi-robot action, etc.
    output_processor: DataTransform | None = field(default_factory=EmptyDataTransform)

    def update(self, other: "DataTransformConfig"):
        """
        Override the current transform with another transform.
        Used for policy-specific data transform.
        """
        if other.sensor_preprocessor is not None:
            self.sensor_preprocessor = other.sensor_preprocessor
        if other.dataset_postprocessor is not None:
            self.dataset_postprocessor = other.dataset_postprocessor
        if other.model_preprocessor is not None:
            self.model_preprocessor = other.model_preprocessor
        if other.output_processor is not None:
            self.output_processor = other.output_processor

    # @classmethod
    # def create_override_config(
    #     self,
    #     *,
    #     sensor_preprocessor: DataTransform | None = None,
    #     dataset_postprocessor: DataTransform | None = None,
    #     model_preprocessor: DataTransform | None = None,
    #     output_processor: DataTransform | None = None,
    # ) -> "DataTransformConfig":
    #     """
    #     Create a new data transform config for overriding the current transform.
    #     We have an assumption that override happens only if the transform is not None.
    #     """
    #     return DataTransformConfig(
    #         sensor_preprocessor=sensor_preprocessor,
    #         dataset_postprocessor=dataset_postprocessor,
    #         model_preprocessor=model_preprocessor,
    #         output_processor=output_processor,
    #     )


@DataTransformConfig.register_subclass("override")
@dataclass
class OverrideDataTransformConfig(DataTransformConfig):
    """
    Override the current transform with another transform.
    """
    sensor_preprocessor: DataTransform | None = None
    dataset_postprocessor: DataTransform | None = None
    model_preprocessor: DataTransform | None = None
    output_processor: DataTransform | None = None

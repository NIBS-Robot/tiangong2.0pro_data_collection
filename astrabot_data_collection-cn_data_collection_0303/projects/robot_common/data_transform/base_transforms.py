"""
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-12-02 16:47:28
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-11 01:31:57
FilePath: /rndcode/projects/robot_common/data_transform/base_transforms.py
Description: 

"""

import copy
import torch
# import random
import draccus
import numpy as np
from typing import Any
# import torch.nn.functional as F
from typing import Dict, List, Tuple
# import torchvision.transforms.v2 as v2
from dataclasses import dataclass, field
# from robot_common.constants import ACTION_PREFIX
# from robot_common.data_types import RotationRepr
# from robot_common.utils.transform_util import Transform
# from robot_common.action_structs import PoseGripperAction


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
    # TODO: Let's add input keys here.
    # So the Dict transforms can be applied to the corresponding keys in the data dictionary.
    # input_keys: List[str] = field(default_factory=list)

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
                data[key] = fn(data=data.get(key), data_dict=data, **kwargs)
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
                            data[key] = fn(data=data.get(key), data_dict=data, **kwargs)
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
                        data[keys] = fn(data=data.get(keys), data_dict=data, **kwargs)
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
                        data[key] = fn(data=data[key], **kwargs)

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
class DictToNumpyTransform(DataTransform):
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
    exclude: List[str] | None = None  # Record missing keys.
    transform_fn: Dict = field(default_factory=dict)

    tolerant_missing_keys: bool = True

    def __call__(
        self,
        data: Dict[str, ArrayType],
        *,
        eval_mode: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        # # data = copy.copy(data)  # Shallow copy to avoid modifying the original dict.
        # output = {}
        # popped_data_backup = {}  # In case a key is needed multiple times.
        # for output_key, pattern in self.pattern.items():
        #     if isinstance(pattern, str):
        #         # The case of mapping a single key to a single key.
        #         if pattern not in popped_data_backup:
        #             # This is a hack to avoid popping the same key multiple times.
        #             if pattern not in data:
        #                 if not self.tolerant_missing_keys:
        #                     raise ValueError(f"Key {pattern} not found in data, data keys: {data.keys()}")
        #                 else:
        #                     continue
        #             popped_data_backup[pattern] = data.pop(pattern)
        #         output[output_key] = copy.deepcopy(popped_data_backup[pattern])
        #         continue

        #     concat_axis = int(pattern[-1])
        #     keys_to_concat = pattern[:-1]

        #     # Collect arrays to concatenate
        #     arrays = []
        #     if self.exclude is None:
        #         excluded_keys = set()

        #     for key in keys_to_concat:
        #         # Convert to numpy array if needed
        #         if key not in popped_data_backup:
        #             if key not in data:
        #                 # TODO: This handle - add to exclude list.
        #                 if not self.tolerant_missing_keys:
        #                     raise ValueError(f"Key {key} not found in data, data keys: {data.keys()}")
        #                 else:
        #                     if self.exclude is None:
        #                         excluded_keys.add(key)
        #                     continue
        #             popped_data_backup[key] = data.pop(key)
        #         value = copy.deepcopy(popped_data_backup[key])
        #         if isinstance(value, torch.Tensor):
        #             arrays.append(value)
        #         else:
        #             # # handle lists
        #             arrays.append(np.asarray(value))  # TODO: This is weird.

        #     if self.exclude is None:
        #         # logging.debug(f"excluded_state_keys: {excluded_keys}")
        #         object.__setattr__(self, "exclude", excluded_keys)

        #     if len(arrays) == 0:
        #         continue
        #     # Concatenate arrays
        #     if isinstance(arrays[0], torch.Tensor):
        #         output[output_key] = torch.cat(arrays, dim=concat_axis)
        #     else:
        #         output[output_key] = np.concatenate(arrays, axis=concat_axis)
        # output = {**data, **output}  # output must be after data to update keys with the same name.
        # # data = copy.copy(data)  # Shallow copy to avoid modifying the original dict.
        output = {}
        used_original_keys = set()

        for output_key, pattern in self.pattern.items():
            if isinstance(pattern, str):
                # The case of mapping a single key to a single key.
                # if pattern not in popped_data_backup:
                #     # This is a hack to avoid popping the same key multiple times.
                #     if pattern not in data:
                #         if not self.tolerant_missing_keys:
                #             raise ValueError(f"Key {pattern} not found in data, data keys: {data.keys()}")
                #         else:
                #             continue
                #     popped_data_backup[pattern] = data.pop(pattern)
                output[output_key] = data[pattern]
                used_original_keys.add(pattern)
                continue

            concat_axis = int(pattern[-1])
            keys_to_concat = pattern[:-1]

            # Collect arrays to concatenate
            arrays = []
            if self.exclude is None:
                excluded_keys = set()
            else:
                excluded_keys = self.exclude

            for key in keys_to_concat:
                # Convert to numpy array if needed
                # if key not in popped_data_backup:
                used_original_keys.add(key)
                if key in excluded_keys:
                    continue
                if key not in data:
                    # TODO: This handle - add to exclude list.
                    if not self.tolerant_missing_keys:
                        raise ValueError(f"Key {key} not found in data, data keys: {data.keys()}")
                    else:
                        if self.exclude is None:
                            excluded_keys.add(key)
                        continue
                # popped_data_backup[key] = data.pop(key)
                # value = copy.deepcopy(popped_data_backup[key])
                value = data[key]
                if isinstance(value, torch.Tensor):
                    arrays.append(value)
                else:
                    # # handle lists
                    arrays.append(torch.asarray(value))  # TODO: This is weird.

            if self.exclude is None:
                # logging.debug(f"excluded_state_keys: {excluded_keys}")
                object.__setattr__(self, "exclude", list(excluded_keys))

            if not arrays:
                continue
            # Concatenate arrays
            if isinstance(arrays[0], torch.Tensor):
                output[output_key] = torch.cat(arrays, dim=concat_axis)
            else:
                output[output_key] = np.concatenate(arrays, axis=concat_axis)
        # Fill the ones that are not used in the pattern.
        for data_key in data.keys():
            if data_key not in output and data_key not in used_original_keys:
                output[data_key] = data[data_key]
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

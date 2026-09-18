"""
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-12-02 16:42:32
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-03 09:03:59
FilePath: /rndcode/projects/robot_common/data_transform/robot_transforms.py
Description: 

"""
# import copy
import torch
# import random
# import draccus
import numpy as np
from typing import Any
# import torch.nn.functional as F
from typing import Dict, Tuple
# import torchvision.transforms.v2 as v2
from dataclasses import dataclass, field
from robot_common.constants import ACTION_PREFIX
from robot_common.data_types import RotationRepr
from robot_common.utils.transform_util import Transform
from robot_common.action_structs import PoseGripperAction
from robot_common.data_transform.base_transforms import (
    ArrayType,
    DataTransform,
)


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
    # kwargs: Dict = field(default_factory=dict)  # TODO: deprecate this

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
                    # **self.kwargs,  # TODO: deprecate this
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
                    # **self.kwargs,  # TODO: deprecate this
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
                    # **self.kwargs,  # TODO: deprecate this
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
    # kwargs: Dict = field(default_factory=dict)  # TODO: deprecate this

    def __call__(self, data: ArrayType, **kwargs):
        to_tensor = isinstance(data, torch.Tensor)
        result = PoseGripperAction.convert(
            data,
            from_rep=self.from_repr,
            to_rep=self.to_repr,
            from_kwargs=self.from_kwargs,
            to_kwargs=self.to_kwargs,
            # **self.kwargs,  # TODO: deprecate this
        )
        return torch.from_numpy(result) if to_tensor else result


@DataTransform.register_subclass("to_relative_pose")
@dataclass(frozen=True)
class ToRelativePoseTransform(DataTransform):
    """
    Convert the pose to the relative pose.

    Args:
        data (Dict[str, ArrayType]): The data dictionary containing the pose and parent pose to convert.
        **kwargs: Additional arguments.

    Returns:
        Dict[str, ArrayType]: The converted data.
    """
    pose: str
    parent_pose: str
    from_repr: RotationRepr | str
    stepwise_relative: bool = False
    # to_repr: RotationRepr | str | None = None
    from_kwargs: Dict = field(default_factory=dict)
    # to_kwargs: Dict = field(default_factory=dict)

    def __call__(self, data_dict: Dict[str, ArrayType], **kwargs):
        # HACK: We assume that the parent pose is the last step of observation pose
        # and the rotation only takes one dimension.
        this_pose_array = data_dict[self.pose]
        is_tensor = isinstance(this_pose_array, torch.Tensor)
        is_batched = this_pose_array.ndim > 2
        if not self.stepwise_relative:
            # Relative to the latest timestep of the parent pose. (Default)
            parent_pose_array = data_dict[self.parent_pose][..., [-1], :]  # (B, 1, tf_dim)

            if is_batched:
                if is_tensor:
                    # (B, 1, tf_dim) -> (B, n_steps, tf_dim)
                    parent_pose_array = parent_pose_array.repeat(1, this_pose_array.shape[-2], 1)
                else:
                    # is numpy
                    parent_pose_array = np.repeat(parent_pose_array, this_pose_array.shape[-2], axis=-2)
        else:
            # Relative to the corresponding timestep of the parent pose.
            parent_pose_array = data_dict[self.parent_pose]  # (B, n_steps, tf_dim) or (n_steps, tf_dim)
        relative_pose_array = (
            Transform.from_rep(
                this_pose_array,  # (B, n_steps, tf_dim)
                from_rep=self.from_repr,
                **self.from_kwargs
            )
            .to_relative(
                Transform.from_rep(
                    parent_pose_array,  # (B, n_steps, tf_dim)
                    from_rep=self.from_repr,
                    **self.from_kwargs
                )
            )
            .to_rep(
                self.from_repr,
                **self.from_kwargs
            )
        )
        if is_tensor:
            return torch.from_numpy(relative_pose_array)
        else:
            return relative_pose_array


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
        # Here: raw output dictionary from the model.
        # The action can be a composite action, or action that is already split into multiple actions.
        if self.split_pattern is not None:
            for action_key_to_slice, pattern in self.split_pattern.items():
                original_action = data.pop(action_key_to_slice)
                assert len(original_action.shape) == 2, \
                    "Action should be two dimensional of shape (steps, action_dim)"
                for action_key, slice_range in pattern.items():
                    data[action_key] = original_action[:, slice_range[0]:slice_range[1]]
        
        # Here: The action shuold have been split into multiple actions.
        for action_key in list(data.keys()):
            # TODO: What if the action is not a pose-gripper action?
            # Expand this afterwards.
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

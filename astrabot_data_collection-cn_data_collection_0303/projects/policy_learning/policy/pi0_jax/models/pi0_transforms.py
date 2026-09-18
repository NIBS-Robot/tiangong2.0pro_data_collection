'''
Author: Jihai Zhao
Date: 2025-05-04 10:03:12
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-16 17:48:06
FilePath: /code_new/projects/policy_learning/policy/pi0_jax/models/pi0_transforms.py
Description: PI0 batch pre-processing transform
following the PI0-JAX pipeline and our data transform interface.
'''
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, TypeAlias
import numpy as np
import random
# import logging

from robot_common.data_transform_fn import DataTransform
from robot_common.constants import (
    PROMPT_PREFIX,
)
from policy_learning.policy.pi0_jax.transforms import (
    Normalize, 
    InjectDefaultPrompt,
    # RepackTransform,
    # DeltaActions,
    # flatten_dict,
    # unflatten_dict,
    # make_bool_mask,
    pad_to_dim,
)
from policy_learning.policy.pi0_jax.shared.normalize import NormStats
from policy_learning.policy.pi0_jax.shared import array_typing as at
import einops
DataDict: TypeAlias = at.PyTree

_LANGUAGE_KEY: str = PROMPT_PREFIX
DEFAULT_SYSTEM_MESSAGE = "You are a helpful assistant."

def _parse_image(image) -> np.ndarray:
    try:
        image = np.asarray(image)
        if np.issubdtype(image.dtype, np.floating):
            image = (255 * image).astype(np.uint8)
        if image.shape[0] == 3:
            image = einops.rearrange(image, "c h w -> h w c")
        return image
    except Exception as e:
        print(f"Error parsing image: {e}")
        print(f"Image type: {type(image)}")
        print(f"Image shape: {getattr(image, 'shape', None)}")
        raise

@DataTransform.register_subclass("pi0_preprocessing")
@dataclass(frozen=True)
class PI0PreprocessingTransform(DataTransform):
    """
    Transform that prepares data for PI0 model by applying necessary preprocessing steps.
    This transform bridges between our data transform framework and PI0's JAX-based transforms.
    """
    language_dropout_prob: float = field(
        default=0.0,
    )
    _language_key: str = field(default=_LANGUAGE_KEY)
    default_instruction: str = field(default="Perform the default behavior.")
    
    # PI0-specific configuration
    norm_stats: Optional[Dict[str, NormStats]] = field(default=None)
    use_quantiles: bool = field(default=False)
    delta_mask: Optional[Sequence[bool]] = field(default=None)
    repack_structure: Dict[str, tuple | str] = field(default_factory=dict)
    relative_actions: bool = field(default=False)
    
    # LeRobot task mapping
    tasks: Optional[Dict[int, str]] = field(default=None)
    
    def __call__(self, data: dict, eval_mode: bool = False) -> dict:
        """
        Apply PI0 preprocessing to the data.
        
        Args:
            data: Dictionary containing the data to process
            eval_mode: Whether to run in evaluation mode (affects data augmentation)
            
        Returns:
            Processed data dictionary
        """
        # Extract prompt from task if tasks are provided
        if self.tasks is not None and "task_index" in data:
            task_index = int(data["task_index"])
            if task_index in self.tasks:
                data["prompt"] = self.tasks[task_index]
        
        # Process language/prompt
        data = self._process_language(data, eval_mode)
        
        # check if the data already contains the required keys
        required_keys = ["state", "image", "image_mask"]
        if all(key in data for key in required_keys):
            # if the data already contains the required keys, skip repacking
            pass
        elif self.repack_structure:
            # if repacking is needed, repack the data
            data = self._repack_data(data)
        
        # Process images to ensure they work with both PIL and JAX
        if "image" in data:
            for key in data["image"]:
                # 1. If it's a JAX array, convert to NumPy
                try:
                    if hasattr(data["image"][key], "device_buffer"):
                        data["image"][key] = np.array(data["image"][key])
                    
                    # 2. Fix dimensions - first ensure we have the right number of dimensions
                    if data["image"][key].ndim > 4:
                        data["image"][key] = data["image"][key].squeeze(axis=1)
                    
                    # 3. Ensure the image is in correct [B, H, W, C] format with RGB channels
                    img = data["image"][key]
                    
                    # If batch dimension is missing, add it
                    if img.ndim == 3:  # [H, W, C]
                        img = img[np.newaxis, ...]  # Add batch dimension
                    
                    # Make sure the channel dimension is correct (last dimension should be 3 for RGB)
                    if img.shape[-1] != 3:
                        # If channels are first dimension (like [B, C, H, W]), transpose to [B, H, W, C]
                        if img.shape[1] == 3:
                            img = np.transpose(img, (0, 2, 3, 1))
                    
                    # 4. Ensure the dtype is correct - uint8 for PIL to work properly
                    if img.dtype != np.uint8 and img.max() <= 1.0:
                        img = (img * 255).astype(np.uint8)
                    elif img.dtype != np.uint8:
                        img = img.astype(np.uint8)

                    data["image"][key] = img
                    
                except Exception as e:
                    print(f"Error processing image {key}: {e}")
                    print(f"Image type: {type(data['image'][key])}")
                    print(f"Image shape: {getattr(data['image'][key], 'shape', None)}")
        
        
        # Apply normalization if stats are provided
        if self.norm_stats is not None:
            normalizer = Normalize(self.norm_stats, self.use_quantiles)
            data = normalizer(data)
        
        return data

    def _repack_data(self, data):
        # check if the data already contains the required keys
        required_keys = ["state", "image", "image_mask"]
        if all(key in data for key in required_keys):
            print("Data already contains required keys, skipping repack")
            # if the data already contains the required keys, return the data
            return data
        
        # repack the data
        repacked_data = {}
        
        # try to get the state from different keys
        if "observation_states_ee_pose_left" in data:
            # the original repacking logic
            state_components = [
                data["observation_states_ee_pose_left"],
                data["observation_states_gripper_position_left"],
                data["observation_states_ee_pose_right"],
                data["observation_states_gripper_position_right"]
            ]
            state = np.concatenate(state_components, axis=-1)
            state = pad_to_dim(state, 32)
        elif "state" in data:
            # if the data already contains the state key, use it
            state = data["state"]
        else:
            # if no state information is found, create an empty state
            print("Warning: No state information found, creating empty state")
            state = np.zeros(32)
        
        # try to get the image from different keys
        if "observation_images_head" in data:
            base_image = _parse_image(data["observation_images_head"])
            left_wrist_image = _parse_image(data["observation_images_left_wrist"])
            right_wrist_image = _parse_image(data["observation_images_right_wrist"])
        elif "image" in data:
            # if the data already contains the image key, use it
            return data
        elif "observation_images_right_eye" in data:
            base_image = _parse_image(data["observation_images_right_eye"])
            chest_image = _parse_image(data["observation_images_chest"])
            left_wrist_image = _parse_image(data["observation_images_left_wrist"])
            right_wrist_image = _parse_image(data["observation_images_right_wrist"])
        else:
            # if no image information is found, create empty images
            print("Warning: No images found, creating empty images")
            base_image = np.zeros((224, 224, 3), dtype=np.uint8)
            left_wrist_image = np.zeros((224, 224, 3), dtype=np.uint8)
            right_wrist_image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        repacked_data = {
            "state": state,
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist_image,
                "right_wrist_0_rgb": right_wrist_image,
                # "chest_0_rgb": chest_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
                # "chest_0_rgb": np.True_,
            }
        }
        
        if "prompt" in data:
            repacked_data["prompt"] = data["prompt"]
        
        if "action_left" in data:
            repacked_data["action_left"] = np.asarray(data["action_left"])
            # print(f"action_left min: {np.min(data['action_left'])}, max: {np.max(data['action_left'])}")
        
        if "action_right" in data:
            repacked_data["action_right"] = np.asarray(data["action_right"])
            # print(f"action_right min: {np.min(data['action_right'])}, max: {np.max(data['action_right'])}")
        
        return repacked_data
    
    def _process_language(self, data: dict, eval_mode: bool) -> dict:
        """Process language/prompt data."""
        # Extract language from data
        raw_language = data.pop(self._language_key, None) if self._language_key in data else None
        
        if raw_language is None:
            prompt = self.default_instruction
        elif isinstance(raw_language, list):
            prompt = raw_language[0]
        else:
            prompt = raw_language
            
        # Apply language dropout in training mode
        if not eval_mode and self.language_dropout_prob > 1e-9:
            if random.random() < self.language_dropout_prob:
                prompt = self.default_instruction
        
        # Add prompt to data
        prompt_injector = InjectDefaultPrompt(prompt=prompt)
        return prompt_injector(data)
    
    def apply_single(self, data: dict, eval_mode: bool = False) -> dict:
        """Apply transform to a single (unbatched) data item."""
        return self.__call__(data, eval_mode)
    
    def apply_batch(self, data: dict, batch_size: int, eval_mode: bool = False) -> dict:
        """Apply transform to a batch of data."""
        # For simplicity, we process each item in the batch separately
        # This could be optimized in the future
        results = []
        
        # Extract batch items
        batch_data = {}
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                batch_data[key] = [value[i] for i in range(batch_size)]
            elif isinstance(value, list) and len(value) == batch_size:
                batch_data[key] = value
            else:
                # Handle non-batched data
                batch_data[key] = [value] * batch_size
        
        # Process each item
        for i in range(batch_size):
            item = {k: v[i] for k, v in batch_data.items()}
            results.append(self.apply_single(item, eval_mode))
        
        # Recombine into batch
        output = {}
        for key in results[0].keys():
            if isinstance(results[0][key], np.ndarray):
                output[key] = np.stack([r[key] for r in results])
            elif isinstance(results[0][key], (list, tuple)):
                output[key] = [r[key] for r in results]
            else:
                output[key] = results[0][key]  # Assume all items have the same value
                
        return output
    
    def apply(self, data: dict, eval_mode: bool = False) -> dict:
        """Main entry point for the transform."""
        # Check if data is batched
        is_batched = False
        batch_size = 1
        
        # Try to determine if data is batched by checking the first tensor
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                is_batched = True
                batch_size = value.shape[0]
                break
        
        if is_batched and batch_size > 1:
            return self.apply_batch(data, batch_size, eval_mode)
        else:
            return self.apply_single(data, eval_mode)


class PromptFromLeRobotTask(DataTransform):
    """Extracts a prompt from the current LeRobot dataset task."""

    def __init__(self, tasks):
        # 调用父类的 __init__ 方法
        super().__init__()
        self.tasks = tasks

    def __call__(self, data: DataDict) -> DataDict:
        if "task_index" not in data:
            raise ValueError('Cannot extract prompt without "task_index"')

        task_index = int(data["task_index"])
        if (prompt := self.tasks.get(task_index)) is None:
            raise ValueError(f"{task_index=} not found in task mapping: {self.tasks}")

        return {**data, "prompt": prompt}
    
    
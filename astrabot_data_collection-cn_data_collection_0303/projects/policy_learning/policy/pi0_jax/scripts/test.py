"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-16 16:22:05
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-07-30 14:20:17
FilePath: /rndcode/projects/policy_learning/policy/pi0_jax/scripts/test.py
Description:
"""

import os
import jax.numpy as jnp
import numpy as np
import pathlib
from PIL import Image

import policy_learning.policy.pi0_jax.models.tokenizer as _tokenizer
import policy_learning.policy.pi0_jax.models.model as _model
import policy_learning.policy.pi0_jax.pi0_jax_config as _pi0_jax_config
from policy_learning.policy.pi0_jax.training import checkpoints as _checkpoints
from policy_learning.policy.pi0_jax.pi0_base_policy import Pi0JaxPolicy
from policy_learning.policy.pi0_jax import transforms
from robot_common.robot_setups.xarm.xarm_setup_configs import (
    XarmMobileDualPI0JaxSetupConfig,
)
import time

# Disable XLA autotuning that causes precision issues
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"


def make_xarm_example() -> dict:
    """Creates a random input example for the Xarm policy."""
    return {
        "observation_images_right_eye": np.random.randint(
            256, size=(3, 224, 224), dtype=np.uint8
        ),
        "observation_images_chest": np.random.randint(
            256, size=(3, 224, 224), dtype=np.uint8
        ),
        "observation_images_left_wrist": np.random.randint(
            256, size=(3, 224, 224), dtype=np.uint8
        ),
        "observation_images_right_wrist": np.random.randint(
            256, size=(3, 224, 224), dtype=np.uint8
        ),
        "observation_states_ee_pose_left": np.concatenate(
            [500 * np.random.rand(3), np.random.rand(6)]
        ),
        "observation_states_ee_pose_right": np.concatenate(
            [500 * np.random.rand(3), np.random.rand(6)]
        ),
        "observation_states_joint_angle_left": np.random.rand(7),  # joint angles
        "observation_states_joint_angle_right": np.random.rand(7),  # joint angles
        "observation_states_gripper_position_left": np.random.rand(
            1
        ),  # gripper position
        "observation_states_gripper_position_right": np.random.rand(
            1
        ),  # gripper position
    }


# Helper functions
def pad_to_dim(array, target_dim):
    current_dim = array.shape[-1]
    if current_dim >= target_dim:
        return array[..., :target_dim]
    padding = np.zeros(
        array.shape[:-1] + (target_dim - current_dim,), dtype=array.dtype
    )
    return np.concatenate([array, padding], axis=-1)


def parse_image(image_data):
    if isinstance(image_data, str):
        # If it's a file path, load the image
        return np.array(Image.open(image_data).convert("RGB"))
    elif isinstance(image_data, np.ndarray):
        # If it's already an array, ensure correct format
        if (
            image_data.dtype == np.uint8
            and image_data.ndim == 3
            and image_data.shape[2] == 3
        ):
            return image_data
    # Default to returning a random image
    return np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)


# Main code
# checkpoint_dir = pathlib.Path("/scratch/jihai/workspace/code/projects/robot_learning/outputs/train/2025-06-21/09-39-25_scoop_0620/checkpoints/90000")
checkpoint_dir = pathlib.Path("/media/qtus/T7/checkpoints/play_chess/pi0_bbx/190000")

default_prompt = "unstack green_bowl and place it on left of red_bowl"

policy = Pi0JaxPolicy(model=None, config=_pi0_jax_config.Pi0JaxConfig())
# Use float32 instead of bfloat16 to avoid precision issues
model_instance = policy.load(
    _model.restore_params(checkpoint_dir / "params", dtype=jnp.float16)
)

norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", "assets")

task_cfg = XarmMobileDualPI0JaxSetupConfig()
# tokenizer = _tokenizer.PaligemmaTokenizer(48)

policy = Pi0JaxPolicy(
    model_instance,
    transforms=[
        transforms.Normalize(norm_stats, use_quantiles=False),
        transforms.InjectDefaultPrompt(default_prompt),
        transforms.ResizeImages(224, 224),
        transforms.TokenizePrompt(
            _tokenizer.PaligemmaTokenizer(48),
        ),
    ],
    output_transforms=[
        transforms.Unnormalize(norm_stats, use_quantiles=False),
    ],
    config=_pi0_jax_config.Pi0JaxConfig(),
    task=task_cfg,  # Pass the instantiated task config object
)

sensor_preprocessor = task_cfg.data_transform.sensor_preprocessor
dataset_postprocessor = task_cfg.data_transform.dataset_postprocessor
model_preprocessor = task_cfg.data_transform.model_preprocessor

# Get example data
example = make_xarm_example()

# Use PROMPT_PREFIX instead of "prompt" and make it a list for batch processing
example["prompt"] = default_prompt

# if "prompt" in example:
#     # Tokenize the prompt
#     tokens, masks = tokenizer.tokenize(example["prompt"])

#     # Stack into batch tensors and ensure correct data types
#     example["tokenized_prompt"] = jnp.array(np.stack(tokens), dtype=jnp.int32)
#     example["tokenized_prompt_mask"] = jnp.array(np.stack(masks), dtype=jnp.bool_)

#     # Remove the original prompt key to avoid JAX processing string data
#     del example["prompt"]

# normalizer = transforms.Normalize(norm_stats, use_quantiles=False)
# # example = sensor_preprocessor(example, eval_mode=True)
# example = normalizer(example)
# example = dataset_postprocessor(example, eval_mode=True)
# example = model_preprocessor(example)
# # Process images - ensure correct format
# if "image" in example:
#     for key in example["image"]:
#         # example["image"][key] = example["image"][key].squeeze(
#         #     axis=1
#         # )
#         # Check the shape of the image
#         img = example["image"][key]
#         print("img shape: ", img.shape)
#         if len(img.shape) == 3 and img.shape[0] == 3:  # (C, H, W) -> (H, W, C)
#             example["image"][key] = jnp.transpose(img, (1, 2, 0))
# if "state" in example:
#     example["state"] = pad_to_dim(example["state"], 32)

# If example data doesn't contain necessary fields, manually create a complete example
if "state" not in example:
    print("Creating a complete example with required fields...")

    # Create image data
    example["image"] = {
        "base_0_rgb": parse_image(example["observation_images_right_eye"]),
        "left_wrist_0_rgb": parse_image(example["observation_images_left_wrist"]),
        "right_wrist_0_rgb": parse_image(example["observation_images_right_wrist"]),
        "chest_0_rgb": parse_image(example["observation_images_chest"]),
    }

    # Create image masks with correct shape
    example["image_mask"] = {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.True_,
        "right_wrist_0_rgb": np.True_,
        "chest_0_rgb": np.True_,
    }

    state_components = [
        example["observation_states_ee_pose_left"],
        example["observation_states_gripper_position_left"],
        example["observation_states_ee_pose_right"],
        example["observation_states_gripper_position_right"],
    ]
    example["state"] = np.concatenate(state_components, axis=-1)
    example["state"] = pad_to_dim(example["state"], 32)

# Run inference
start_time = time.time()

# Debug: print what's in the example dictionary
print("Keys in example before inference:")
for key, value in example.items():
    if isinstance(value, str):
        print(f"  {key}: (string) '{value}'")
    elif isinstance(value, dict):
        print(f"  {key}: (dict with keys: {list(value.keys())})")
    else:
        print(f"  {key}: {type(value)} shape={getattr(value, 'shape', 'N/A')}")

result, _ = policy.infer(example)

end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
print("result", result["actions"][0])
del policy

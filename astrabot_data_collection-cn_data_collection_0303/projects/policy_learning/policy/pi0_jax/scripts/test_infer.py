"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-05-02 11:28:18
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-07-09 13:27:20
FilePath: /code/projects/robot_learning/robot_learning/policy/pi0_jax/scripts/test_infer.py
Description:
"""

import os

# Disable XLA autotuning that causes precision issues
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"

import jax.numpy as jnp
import numpy as np
import pathlib
from PIL import Image

from policy_learning.policy.pi0_jax.policies import xarm_dual_policy
import policy_learning.policy.pi0_jax.models.tokenizer as _tokenizer
import policy_learning.policy.pi0_jax.models.model as _model
import policy_learning.policy.pi0_jax.pi0_jax_config as _pi0_jax_config
from policy_learning.policy.pi0_jax.training import checkpoints as _checkpoints
from policy_learning.policy.pi0_jax.pi0_base_policy import Pi0JaxPolicy
from policy_learning.policy.pi0_jax import transforms
from policy_learning.policy.pi0_jax.models import tokenizer
from robot_common.utils.transform_util import Transform
from robot_common.robot_setups.xarm.xarm_task_configs import XarmMobileDualPI0JaxTaskConfig

import time


# Helper functions
def pad_to_dim(array, target_dim):
    current_dim = array.shape[-1]
    if current_dim >= target_dim:
        return array[..., :target_dim]
    padding = np.zeros(
        array.shape[:-1] + (target_dim - current_dim,), dtype=array.dtype
    )
    return np.concatenate([array, padding], axis=-1)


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
checkpoint_dir = pathlib.Path(
    "/media/qtus/T7/checkpoints/pi0_jax/scoop_new_set_up/both_bowl/105000"
)

default_prompt = "unstack green_bowl and place it on left of red_bowl"

policy = Pi0JaxPolicy(model=None, config=_pi0_jax_config.Pi0JaxConfig())
# Use float32 instead of bfloat16 to avoid precision issues
model_instance = policy.load(
    _model.restore_params(checkpoint_dir / "params", dtype=jnp.float16)
)

norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", "assets")

task_cfg = XarmMobileDualPI0JaxTaskConfig()

policy = Pi0JaxPolicy(
    model_instance,
    transforms=[
        transforms.Normalize(norm_stats, use_quantiles=False),
        transforms.InjectDefaultPrompt(default_prompt),
        transforms.ResizeImages(224, 224),
        transforms.TokenizePrompt(
            tokenizer.PaligemmaTokenizer(48),
        ),
    ],
    output_transforms=[
        transforms.Unnormalize(norm_stats, use_quantiles=False),
    ],
    config=_pi0_jax_config.Pi0JaxConfig(),
    task=task_cfg,  # Pass the instantiated task config object
)

tokenizer = _tokenizer.PaligemmaTokenizer(48)
model_preprocessor = task_cfg.data_transform.model_preprocessor

# Get example data
example = make_xarm_example()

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

result, action_without_normalization = policy.infer_unified(
    example,
    past_action_chunk=None,
    num_steps=10,
    inference_delay=10,
    prefix_attention_horizon=10,
    prefix_attention_schedule="exp",
    max_guidance_weight=5.0,
    use_rtc=False,
    warm_up=True,
)

end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
past_action_chunk = action_without_normalization
print(f"past_action_chunk first 5: {past_action_chunk[:5]}")
# Run inference
start_time = time.time()
result, action_without_normalization = policy.infer_unified(
    example,
    past_action_chunk=None,
    num_steps=10,
    inference_delay=10,
    prefix_attention_horizon=10,
    prefix_attention_schedule="exp",
    max_guidance_weight=5.0,
    use_rtc=False,
    warm_up=False,
)
end_time = time.time()
print(f"Time 2 ken: {end_time - start_time} seconds")

past_action_chunk = action_without_normalization
print(f"past_action_chunk first 5: {past_action_chunk[:5]}")
# For RTC, we need the actions in the same format as model expects
# The policy.infer() output is already unnormalized, so we can use it directly
past_action_chunk = pad_to_dim(past_action_chunk, 32)
past_action_chunk = np.expand_dims(past_action_chunk, axis=0)
num_steps = 10
inference_delay = 10
prefix_attention_horizon = 10
prefix_attention_schedule = "exp"
max_guidance_weight = 5.0
# Define schedule mapping dictionary
schedule_map = {"linear": 0, "exp": 1, "ones": 2, "zeros": 3}
# Convert string schedule to integer using dictionary
schedule_int = schedule_map.get(prefix_attention_schedule, 1)  #

start_time = time.time()
result, action_without_normalization = policy.infer_unified(
    example,
    past_action_chunk,
    num_steps,  # Add num_steps parameter
    inference_delay,
    prefix_attention_horizon,
    schedule_int,  # Use integer instead of string
    max_guidance_weight,
    use_rtc=True,
    warm_up=False,
)
end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
past_action_chunk = action_without_normalization
print(f"past_action_chunk first 5: {past_action_chunk[:5]}")
# # print("result actions", result["actions"][0])
# pose_left = result["state"][:9]
# gripper_left = result["state"][9:10]
# pose_right = result["state"][10:19]
# gripper_right = result["state"][19:20]

# pose_left_tf = Transform.from_rep(pose_left, from_rep="rotation_6d")
# pose_right_tf = Transform.from_rep(pose_right, from_rep="rotation_6d")

# relative_pose_tf_left = Transform.from_rep(
#     result["actions"][..., :9],
#     from_rep="rotation_6d",
# )
# relative_pose_tf_right = Transform.from_rep(
#     result["actions"][..., 10:19],
#     from_rep="rotation_6d",
# )

# # target_pose_left = result["actions"][..., :9] + pose_left
# # target_pose_right = result["actions"][..., 10:19] + pose_right
# # target_pose_tf_left = Transform.from_rep(target_pose_left, from_rep="rotation_6d")
# # target_pose_tf_right = Transform.from_rep(target_pose_right, from_rep="rotation_6d")
# target_pose_tf_left = relative_pose_tf_left.to_absolute(pose_left_tf)
# target_pose_left = target_pose_tf_left.to_rep(
#     "euler", seq="ZYX", degrees=False, euler_in_rpy=True
# )
# target_pose_tf_right = relative_pose_tf_right.to_absolute(pose_right_tf)
# target_pose_right = target_pose_tf_right.to_rep(
#     "euler", seq="ZYX", degrees=False, euler_in_rpy=True
# )
# print("Target pose left:", target_pose_left[0])
# print("Target pose right:", target_pose_right[0])

# Free up memory
del policy

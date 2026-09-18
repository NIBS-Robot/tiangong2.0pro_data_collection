"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-30 14:58:36
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-07-30 18:43:28
FilePath: /rndcode/projects/policy_learning/policy/pi0_jax/scripts/test_wrapper.py
Description:
"""

import os
import numpy as np
import pathlib

import policy_learning.policy.pi0_jax.pi0_jax_config as _pi0_jax_config
from robot_common.robot_setups.xarm.xarm_setup_configs import (
    XarmMobileDualPI0JaxSetupConfig,
)
import time
from robot_policy_deploy.common.policy.deploy_policy_pi0 import Pi0DeployPolicyWrapper

# Disable XLA autotuning that causes precision issues
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"


def make_xarm_example() -> dict:
    """Creates a random input example for the Xarm policy."""
    return {
        "observation_images_right_eye": np.random.randint(
            256, size=(3, 480, 640), dtype=np.uint8
        ),
        "observation_images_chest": np.random.randint(
            256, size=(3, 480, 640), dtype=np.uint8
        ),
        # "observation_images_left_wrist": np.random.randint(
        #     256, size=(3, 480, 640), dtype=np.uint8
        # ),
        "observation_images_right_wrist": np.random.randint(
            256, size=(3, 480, 640), dtype=np.uint8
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


# Main code
# checkpoint_dir = pathlib.Path("/scratch/jihai/workspace/code/projects/robot_learning/outputs/train/2025-06-21/09-39-25_scoop_0620/checkpoints/90000")
checkpoint_dir = pathlib.Path("/media/qtus/T7/checkpoints/play_chess/pi0_bbx/190000")

default_prompt = "unstack green_bowl and place it on left of red_bowl"

policy_wrapper = Pi0DeployPolicyWrapper(
    _pi0_jax_config.Pi0JaxConfig(),
    checkpoint_dir,
    XarmMobileDualPI0JaxSetupConfig(),
    default_prompt,
)

# Get example data
example = make_xarm_example()

# Use PROMPT_PREFIX instead of "prompt" and make it a list for batch processing
# example["prompt"] = default_prompt

start_time = time.time()
result = policy_wrapper.predict_action(example, default_prompt)

end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
# print("result", result)

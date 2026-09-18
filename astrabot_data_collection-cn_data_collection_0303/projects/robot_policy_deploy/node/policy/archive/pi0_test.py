"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-05-02 14:12:40
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-06-24 17:47:25
FilePath: /code/projects/robot_learning/robot_learning/deployment/node/policy/pi0_test.py
Description:
"""

import logging
import os
import time
from typing import Dict, Any, Optional
import jax.numpy as jnp
import numpy as np
import pathlib
import json

import policy_learning.policy.pi0_jax.models.model as _model
import policy_learning.policy.pi0_jax.pi0_jax_config as _pi0_jax_config
from policy_learning.policy.pi0_jax.training import checkpoints as _checkpoints
from policy_learning.policy.pi0_jax.pi0_base_policy import Pi0JaxPolicy
from policy_learning.policy.pi0_jax import transforms
from policy_learning.policy.pi0_jax.models import tokenizer
from robot_common.robot_setups.xarm.xarm_setup_configs import (
    XarmMobileDualPI0JaxSetupConfig,
)
import dora
import pyarrow as pa
from robot_common.utils.transform_util import Transform

logger = logging.getLogger(__name__)


# Helper functions
def pad_to_dim(array, target_dim):
    current_dim = array.shape[-1]
    if current_dim >= target_dim:
        return array[..., :target_dim]
    padding = np.zeros(
        array.shape[:-1] + (target_dim - current_dim,), dtype=array.dtype
    )
    return np.concatenate([array, padding], axis=-1)


def initialize_policy(ckpt_path, config_name, default_prompt):
    """Initialize the policy with the given config and checkpoint."""

    logger.info(f"Initializing policy with config {config_name} from {ckpt_path}")

    # # Initialize JAX
    # jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
    checkpoint_dir = pathlib.Path(ckpt_path)
    policy = Pi0JaxPolicy(model=None, config=_pi0_jax_config.Pi0JaxConfig())
    model_instance = policy.load(
        _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    )
    norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", "assets")

    task_cfg = XarmMobileDualPI0JaxSetupConfig()

    # Initialize policy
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

    logger.info(f"Initialized policy: {policy.metadata}")

    return policy, norm_stats


def process_observation(
    policy, norm_stats, obs_dict: Dict[str, Any], prompt: Optional[str]
) -> Optional[np.ndarray]:
    """
    Process the observation through the policy.

    Args:
        obs_dict: The observation data dictionary

    Returns:
        The predicted action or None if processing failed
    """
    if not obs_dict or not policy:
        return None

    try:
        # Make sure the images are properly reshaped and processed before passing to the model
        head_img = np.array(obs_dict["observation_images_right_eye"]).reshape(
            480, 640, 3
        )
        chest_img = np.array(obs_dict["observation_images_chest"]).reshape(480, 640, 3)
        left_wrist_img = np.array(obs_dict["observation_images_left_wrist"]).reshape(
            480, 640, 3
        )
        right_wrist_img = np.array(obs_dict["observation_images_right_wrist"]).reshape(
            480, 640, 3
        )
        # Format observation with the resized images
        observation = {
            "image": {
                "base_0_rgb": head_img,
                "left_wrist_0_rgb": left_wrist_img,
                "right_wrist_0_rgb": right_wrist_img,
                "chest_0_rgb": chest_img,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
                "chest_0_rgb": np.True_,
            },
            "observation_states_ee_pose_left": np.array(
                obs_dict["observation_states_ee_pose_left"]
            ),
            "observation_states_joint_angle_left": np.array(
                obs_dict["observation_states_joint_angle_left"]
            ),
            "observation_states_gripper_position_left": np.array(
                obs_dict["observation_states_gripper_position_left"]
            ),
            "observation_states_ee_pose_right": np.array(
                obs_dict["observation_states_ee_pose_right"]
            ),
            "observation_states_joint_angle_right": np.array(
                obs_dict["observation_states_joint_angle_right"]
            ),
            "observation_states_gripper_position_right": np.array(
                obs_dict["observation_states_gripper_position_right"]
            ),
        }

        # # observation["prompt"] = "Pour the breans from the cup to the target, and place the cup on the holder"
        # # Verify all images are properly formatted
        # for key in observation["image"]:
        #     print(f"observation[{key}] shape: {observation['image'][key].shape}")
        #     print(f"observation[{key}] dtype: {observation['image'][key].dtype}")
        if prompt:
            observation["prompt"] = prompt

        # Run policy inference
        print("!!Running policy inference...")
        result, _ = policy.infer(observation)
        action_pred = result["actions"]

        # Prepare state vector as expected by the model
        state_components = [
            observation["observation_states_ee_pose_left"],
            observation["observation_states_gripper_position_left"],
            observation["observation_states_ee_pose_right"],
            observation["observation_states_gripper_position_right"],
        ]
        state = np.concatenate(state_components, axis=-1)

        # print(f"action_pred type: {type(action_pred)}")
        # print(f"action_pred shape: {action_pred.shape}")
        logger.info(f"Action predicted shape: {action_pred.shape}")
        logger.debug(f"Action predicted: {action_pred}")

        # state = result["state"]

        return action_pred, state

    except Exception as e:
        logger.error(f"Error processing observation: {e}")
        import traceback

        logger.error(traceback.format_exc())
        return None


def process_action(action_pred, state, relative_pose: bool = False):
    """
    Process the action predicted by the policy.
    If relative_pose is True, the action is processed as relative pose.
    """
    if relative_pose:
        pose_left = state[:9]
        pose_right = state[10:19]
        pose_left_tf = Transform.from_rep(pose_left, from_rep="rotation_6d")
        pose_right_tf = Transform.from_rep(pose_right, from_rep="rotation_6d")

    action_pred_left = action_pred[..., :10]
    action_pred_right = action_pred[..., 10:]
    pose_tf_left = Transform.from_rep(
        action_pred_left[..., :9],
        from_rep="rotation_6d",
    )
    pose_tf_right = Transform.from_rep(
        action_pred_right[..., :9],
        from_rep="rotation_6d",
    )

    if relative_pose:
        pose_tf_left = pose_tf_left.to_absolute(pose_left_tf)
        pose_tf_right = pose_tf_right.to_absolute(pose_right_tf)

    target_pose_left = pose_tf_left.to_rep(
        "euler", seq="ZYX", degrees=False, euler_in_rpy=True
    )
    target_pose_right = pose_tf_right.to_rep(
        "euler", seq="ZYX", degrees=False, euler_in_rpy=True
    )
    action_pred_euler = np.hstack(
        [
            target_pose_left,
            action_pred_left[..., -1:],
            target_pose_right,
            action_pred_right[..., -1:],
        ]
    )
    return action_pred_euler


def main():
    """Main entry point of the script."""
    ckpt_path = str(os.getenv("CKPT_PATH"))
    config_name = str(os.getenv("CONFIG_NAME"))
    default_prompt = str(os.getenv("DEFAULT_PROMPT"))
    N_ACTION_STEPS = int(os.getenv("N_ACTION_STEPS"))
    policy, norm_stats = initialize_policy(ckpt_path, config_name, default_prompt)
    print("finish init policy")
    # ================Initialize dora.===============
    node = dora.Node()
    prompt = None
    uv_data = []
    # print("[Policy Node] Spinning.")
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            match dora_id:
                case "uv_data":
                    print("[Policy Node] receive uv_data")
                    # Parse the JSON string to extract coordinates
                    uv_json_str = event["value"].to_numpy(zero_copy_only=False)[0]
                    logger.info(f"Received uv_data: {uv_json_str}")
                    try:
                        uv_parsed = json.loads(uv_json_str)
                        coordinates = (
                            uv_parsed["intersectionPoint"]["x"],
                            uv_parsed["intersectionPoint"]["y"],
                        )
                        print(f"[Policy Node] uv_parsed: {uv_parsed}")
                        action_type = uv_parsed.get("action_type")
                        if action_type is not None:
                            if uv_parsed["action_type"] == "pick":
                                coordinates = (coordinates[0], coordinates[1])
                                prompt = (
                                    f"pick up bounding_box_object"
                                    + f"at point {coordinates}"
                                )
                            elif uv_parsed["action_type"] == "place":
                                prompt = (
                                    f"place object on bounding_box"
                                    + f"at point {coordinates}"
                                )
                        else:
                            uv_data.append(coordinates)
                            if len(uv_data) == 1:
                                print(f"uv_data: {uv_data}")
                                prompt = (
                                    f"pick up bounding_box_object"
                                    + f"at point {uv_data}"
                                )
                            elif len(uv_data) == 2:
                                prompt = (
                                    f"place object on bounding_box"
                                    + f"at point {uv_data[1]}"
                                )
                                uv_data = []
                    except (json.JSONDecodeError, KeyError) as e:
                        print(f"Error parsing uv_data: {e}")
                        print(f"Received data: {uv_json_str}")
                case "obs_dict":
                    obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                    time_start = time.time()
                    action_pred, state = process_observation(
                        policy, norm_stats, obs_dict, prompt
                    )
                    time_end = time.time()
                    print(f"time cost: {time_end - time_start}")

                    # print(f"action_pred shape: {action_pred.shape}")
                    # TODO: transfrom rotation6d to euler
                    event["metadata"]["action_step"] = N_ACTION_STEPS
                    action_pred = action_pred[:N_ACTION_STEPS, ...]
                    # print(f"action_pred shape: {action_pred.shape}")
                    action_pred_euler = process_action(
                        action_pred, state, relative_pose=True
                    )
                    # print(f"gripper: {action_pred_euler[:, 6], action_pred_euler[:, 13]}")
                    print(f"action_pred_euler: {action_pred_euler[0]}")

                    node.send_output(
                        "action_pred",
                        pa.array(action_pred_euler.ravel()),
                        metadata=event["metadata"],
                    )
                # =================Buffer Observation===============
                case "stop":
                    break
                case "language_input":
                    prompt = event["value"].to_numpy(zero_copy_only=False)[0]
                    print(f"[Policy Node] Updating prompt to: {prompt}")
                case "voice_input":
                    prompt = event["value"].to_numpy(zero_copy_only=False)[0]
                    print(f"[Policy Node] Updating prompt to: {prompt}")

    print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()

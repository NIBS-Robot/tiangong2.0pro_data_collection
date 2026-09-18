import logging
import os
import time
from typing import Dict, Any, Optional
import jax.numpy as jnp
import numpy as np
import pathlib

import policy_learning.policy.pi0_jax.models.model as _model
import policy_learning.policy.pi0_jax.pi0_jax_config as _pi0_jax_config
from policy_learning.policy.pi0_jax.training import checkpoints as _checkpoints
from policy_learning.policy.pi0_jax.pi0_base_policy import Pi0JaxPolicy
from policy_learning.policy.pi0_jax import transforms
from policy_learning.policy.pi0_jax.models import tokenizer
from robot_common.robot_setups.xarm.xarm_task_configs import XarmDualPI0JaxTaskConfig
import dora
import pyarrow as pa
from robot_common.utils.transform_util import Transform
from policy_learning.policy.pi0_jax.transforms import Normalize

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


def initialize_policy(ckpt_path, default_prompt):
    """Initialize the policy with the given config and checkpoint."""

    logger.info(f"Initializing policy from {ckpt_path}")

    # # Initialize JAX
    # jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
    checkpoint_dir = pathlib.Path(ckpt_path)
    policy = Pi0JaxPolicy(model=None, config=_pi0_jax_config.Pi0JaxConfig())
    model_instance = policy.load(
        _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    )
    # import jax
    # rng, model_rng = jax.random.split(jax.random.key(0))
    # model_instance = policy.create(rng=model_rng)
    norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", "assets")

    task_cfg = XarmDualPI0JaxTaskConfig()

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
    policy,
    norm_stats,
    obs_dict: Dict[str, Any],
    prompt: Optional[str],
    past_action_chunk: Optional[np.ndarray],
    inference_delay: int,
    prefix_attention_horizon: int,
    prefix_attention_schedule: str,
    max_guidance_weight: int,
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

        if prompt:
            observation["prompt"] = prompt

        # Run policy inference
        print("!!Running policy inference...")

        # Define schedule mapping dictionary
        schedule_map = {"linear": 0, "exp": 1, "ones": 2, "zeros": 3}
        num_steps = 10

        if past_action_chunk is None:
            print("past_action_chunk is None")
            # result, _ = policy.infer(observation)
            result, action_without_normalization = policy.infer_unified(
                observation,
                past_action_chunk=None,
                num_steps=num_steps,
                inference_delay=inference_delay,
                prefix_attention_horizon=prefix_attention_horizon,
                prefix_attention_schedule=prefix_attention_schedule,
                max_guidance_weight=max_guidance_weight,
                use_rtc=False,
                warm_up=True,
            )

        else:
            # result, _ = policy.infer(observation)
            print("Attempting to use infer_rtc")
            try:
                # Convert string schedule to integer using dictionary
                schedule_int = schedule_map.get(
                    prefix_attention_schedule, 1
                )  # Default to "exp" = 1
                print(
                    f"Converting schedule '{prefix_attention_schedule}' to {schedule_int}"
                )

                # result, _ = policy.infer_rtc(
                #     observation,
                #     past_action_chunk,
                #     num_steps,
                #     inference_delay,
                #     prefix_attention_horizon,
                #     schedule_int,  # Use integer instead of string
                #     max_guidance_weight,
                # )
                result, action_without_normalization = policy.infer_unified(
                    observation,
                    past_action_chunk,
                    num_steps,  # Add num_steps parameter
                    inference_delay,
                    prefix_attention_horizon,
                    schedule_int,  # Use integer instead of string
                    max_guidance_weight,
                    use_rtc=True,
                    warm_up=False,
                )
            except Exception as e:
                print(f"Error in infer_rtc: {e}")
                print("Falling back to regular infer")
                result = policy.infer(observation)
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
    default_prompt = str(os.getenv("DEFAULT_PROMPT"))
    # num_steps = int(os.getenv("NUM_STEPS"))
    inference_delay = int(os.getenv("INFERENCE_DELAY"))
    prefix_attention_horizon = int(os.getenv("PREFIX_ATTENTION_HORIZON"))
    prefix_attention_schedule = str(os.getenv("PREFIX_ATTENTION_SCHEDULE"))
    max_guidance_weight = int(os.getenv("MAX_GUIDANCE_WEIGHT"))
    print(f"max_guidance_weight: {max_guidance_weight}")

    policy, norm_stats = initialize_policy(ckpt_path, default_prompt)
    print("finish init policy")
    # ================Initialize dora.===============
    node = dora.Node()
    prompt = None
    past_action_chunk = None
    # print("[Policy Node] Spinning.")
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            match dora_id:
                case "obs_dict":
                    print("!!Received obs_dict")
                    obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                    time_start = time.time()
                    action_pred, state = process_observation(
                        policy,
                        norm_stats,
                        obs_dict,
                        prompt,
                        past_action_chunk,
                        inference_delay,
                        prefix_attention_horizon,
                        prefix_attention_schedule,
                        max_guidance_weight,
                    )
                    time_end = time.time()
                    print(f"time cost: {time_end - time_start}")

                    # print(f"action_pred shape: {action_pred.shape}")
                    # TODO: transfrom rotation6d to euler
                    event["metadata"]["action_step"] = action_pred.shape[0]
                    # action_pred = action_pred[:num_steps, ...]
                    print(f"action_pred shape: {action_pred.shape}")
                    print(f"action_pred: {action_pred[0]}")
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
                case "past_action_chunk":
                    flattened_chunk = event["value"].to_numpy(zero_copy_only=False)
                    original_shape = event["metadata"].get("shape")

                    if original_shape:
                        past_action_chunk = flattened_chunk.reshape(original_shape)
                        print(f"past_action_chunk: {past_action_chunk[0]}")
                    else:
                        past_action_chunk = flattened_chunk

                    normalizer = Normalize(norm_stats, use_quantiles=False)
                    action_left = past_action_chunk[:, :10]
                    action_right = past_action_chunk[:, 10:]

                    # Structure data as dictionary for the normalizer
                    action_dict = {
                        "action_left": action_left,
                        "action_right": action_right,
                        # Add any other keys the normalizer expects
                    }

                    # Apply normalizer to the dictionary
                    normalized_dict = normalizer(action_dict)

                    # Extract normalized actions back
                    action_left = normalized_dict["action_left"]
                    action_right = normalized_dict["action_right"]

                    past_action_chunk = np.concatenate(
                        [action_left, action_right], axis=-1
                    )
                    # Pad action dimension to 32 if needed
                    past_action_chunk = pad_to_dim(past_action_chunk, 32)

                    # Get the action horizon from the policy
                    action_horizon = 50

                    # Handle temporal dimension padding/truncation
                    if past_action_chunk.shape[0] < action_horizon:
                        # Pad by repeating the last action instead of zeros
                        pad_amount = action_horizon - past_action_chunk.shape[0]
                        last_action = past_action_chunk[
                            -1:, :
                        ]  # Get the last action, keep dims
                        repeated_last_action = np.repeat(
                            last_action, pad_amount, axis=0
                        )
                        past_action_chunk = np.concatenate(
                            [past_action_chunk, repeated_last_action], axis=0
                        )

                    # Add batch dimension: shape becomes (1, action_horizon, 32)
                    past_action_chunk = np.expand_dims(past_action_chunk, axis=0)

                    print(
                        f"Processed past_action_chunk shape: {past_action_chunk.shape}"
                    )

    print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()

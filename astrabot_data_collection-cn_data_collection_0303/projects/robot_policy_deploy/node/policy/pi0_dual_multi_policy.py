"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-28 16:44:23
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-07-28 18:52:32
FilePath: /code/projects/robot_policy_deploy/node/policy/pi0_dual_multi_policy.py
Description:
"""

import os
import time
import numpy as np

import dora
import pyarrow as pa
from robot_common.utils.transform_util import Transform
from robot_policy_deploy.common.policy.multi_policy_manager_jax import JaxVlaPolicyManager, process_observation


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
    # In this case the ckpt path is to a folder that contains multiple checkpoints.
    ckpt_path = str(os.getenv("CKPT_PATH"))
    default_prompt = str(os.getenv("DEFAULT_PROMPT"))
    start_policy_index = int(os.getenv("START_POLICY_INDEX"))
    N_ACTION_STEPS = int(os.getenv("N_ACTION_STEPS"))

    # Create policy manager
    jax_policy_manager = JaxVlaPolicyManager(ckpt_path, default_prompt)

    # Initialize the first policy
    print(f"🔄 Initializing first policy (index {start_policy_index})...")
    success = jax_policy_manager.sync_load_policy(start_policy_index)
    if not success:
        print("❌ Failed to initialize first policy")
        return

    print("✅ Finish init policy")

    # ================Initialize dora.===============
    node = dora.Node()
    prompt = None
    # print("[Policy Node] Spinning.")
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            match dora_id:
                case "obs_dict":
                    obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                    policy, norm_stats = jax_policy_manager.get_current_policy()
                    if policy is None:
                        print("❌ No policy available")
                        continue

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
                    if isinstance(prompt, dict):
                        prompt = prompt["skill_instruction"]
                    print(f"[Policy Node] Updating prompt to: {prompt}")
                case "voice_input":
                    prompt = event["value"].to_numpy(zero_copy_only=False)[0]
                    print(f"[Policy Node] Updating prompt to: {prompt}")
                case "next_policy":
                    start_policy_index += 1
                    if start_policy_index >= jax_policy_manager.total_policies:
                        start_policy_index = 0
                    print(
                        f"[Policy Node] Updating start_policy_index to: {start_policy_index}"
                    )
                    success = jax_policy_manager.switch_to_policy(start_policy_index)
                    if success:
                        print(f"[Policy Node] Switched to policy {start_policy_index}")
                    else:
                        print(
                            f"[Policy Node] Failed to switch to policy {start_policy_index}"
                        )

    print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()

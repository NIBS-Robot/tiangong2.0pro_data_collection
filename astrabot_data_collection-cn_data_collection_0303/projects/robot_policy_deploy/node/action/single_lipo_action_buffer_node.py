"""
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-27 23:42:03
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-06-30 16:32:52
FilePath: /code/projects/robot_learning/robot_learning/deployment/node/action/single_lipo_action_buffer_node.py
Description: Single arm action buffer node with LiPo optimization
"""

import dora
import numpy as np
import pyarrow as pa
from robot_policy_deploy.common.action.action_stamped_buffer import SingleActionLiPoBuffer
import os
# from robot_learning.common.transform import Transform


def main():
    # Basic buffer parameters
    sample_fps = float(os.getenv("SAMPLE_FPS", "15.0"))
    control_fps = float(os.getenv("CONTROL_FPS", "200.0"))
    replan_threshold = int(os.getenv("REPLAN_THRESHOLD", "10"))
    action_exec_offset = int(os.getenv("ACTION_EXEC_OFFSET", "0"))
    interpolate_safe_redundancy = int(os.getenv("INTERPOLATE_SAFE_REDUNDANCY", "5"))

    # LiPo specific parameters
    chunk_size = int(os.getenv("LIPO_CHUNK_SIZE", "50"))
    blending_horizon = int(os.getenv("LIPO_BLENDING_HORIZON", "10"))
    action_dim = int(os.getenv("LIPO_ACTION_DIM", "7"))
    len_time_delay = int(os.getenv("LIPO_TIME_DELAY", "3"))
    dt = float(os.getenv("LIPO_DT", "0.0333"))
    epsilon_blending = float(os.getenv("LIPO_EPSILON_BLENDING", "0.02"))
    epsilon_path = float(os.getenv("LIPO_EPSILON_PATH", "0.003"))
    solver = os.getenv("LIPO_SOLVER", "CLARABEL")

    # Initialize LiPo buffer
    action_buffer = SingleActionLiPoBuffer(
        sample_fps=sample_fps,
        control_fps=control_fps,
        replan_threshold=replan_threshold,
        action_exec_offset=action_exec_offset,
        interpolate_safe_redundancy=interpolate_safe_redundancy,
        # LiPo parameters
        chunk_size=chunk_size,
        blending_horizon=blending_horizon,
        action_dim=action_dim,
        len_time_delay=len_time_delay,
        dt=dt,
        epsilon_blending=epsilon_blending,
        epsilon_path=epsilon_path,
        solver=solver,
    )

    last_action = np.zeros((7,))
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False

    # Performance monitoring
    lipo_stats_counter = 0
    lipo_stats_interval = 100  # Print stats every 100 actions

    for event in node:
        if event["type"] == "INPUT":
            match event["id"]:
                case "rollout_toggle":
                    rollout_toggle = not rollout_toggle
                    # node.send_output("recording", pa.array([rollout_toggle]))
                    print("Rolling out..." if rollout_toggle else "Stopped!")
                case "rollout_ctrl":
                    rollout_toggle = (
                        event["value"].to_numpy(zero_copy_only=False).item()
                    )
                    print("Rolling out..." if rollout_toggle else "Stopped!")
                case "action_popping_tick":
                    if rollout_toggle:
                        action = action_buffer.pop()
                        if action is None:
                            # print("Action buffer is empty.")
                            action = last_action
                            is_valid = False
                        else:
                            is_valid = True
                            last_action = action

                            # Performance monitoring
                            lipo_stats_counter += 1
                            if lipo_stats_counter % lipo_stats_interval == 0:
                                print(f"LiPo stats after {lipo_stats_counter} actions:")
                                action_buffer.print_lipo_times()

                        metadata = {"is_valid": is_valid}
                        replanning_needed = action_buffer.replanning_needed
                        if replanning_needed and not is_replan_trigger_sent:
                            # ensure that the replanning trigger is sent only once
                            node.send_output("replan_trigger", pa.array([True]))
                            print("!!Replanning triggered.")
                            is_replan_trigger_sent = True
                        elif not replanning_needed and is_replan_trigger_sent:
                            # ensure that the replanning trigger is not sent if replanning is not needed
                            is_replan_trigger_sent = False
                        # print(f"!!Action shape from buffer: {action.shape}")
                        node.send_output(
                            "action_exec",
                            pa.array(action),
                            metadata=metadata,
                        )
                        # print("!!Action exec: ", action)
                case "action_pred":
                    # print("!!Updating action buffer...")
                    action_step = event["metadata"]["action_step"]
                    # action_step = 25
                    action_pred = event["value"].to_numpy().reshape(action_step, -1)

                    # Validate action dimensions
                    expected_dim = 7  # Single arm action dimension
                    if action_pred.shape[-1] != expected_dim:
                        print(
                            f"Warning: Expected action dimension {expected_dim}, got {action_pred.shape[-1]}"
                        )
                        # Pad or truncate if necessary
                        if action_pred.shape[-1] < expected_dim:
                            padding = np.zeros(
                                (
                                    action_pred.shape[0],
                                    expected_dim - action_pred.shape[-1],
                                )
                            )
                            action_pred = np.concatenate(
                                [action_pred, padding], axis=-1
                            )
                        else:
                            action_pred = action_pred[..., :expected_dim]

                    action_buffer.update_action(action_pred)
                    # assert not action_buffer.replanning_needed
                    # print("!!Action buffer updated: ", len(action_buffer.action_buffer))
                    # is_replan_trigger_sent = False
                case "stop_rollout":
                    rollout_toggle = False
                case "start_rollout":
                    rollout_toggle = True
                case "reset":
                    rollout_toggle = False
                    action_buffer.reset()
                    lipo_stats_counter = 0
                    print("!!Reset action buffer and LiPo statistics.")
                case "get_lipo_stats":
                    # Return LiPo statistics
                    lipo_logs = action_buffer.get_lipo_log()

                    # Calculate statistics
                    if lipo_logs:
                        times = [entry["time"] for entry in lipo_logs]
                        avg_time = np.mean(times)
                        std_time = np.std(times)
                        num_optimizations = len(lipo_logs)
                    else:
                        avg_time = 0.0
                        std_time = 0.0
                        num_optimizations = 0

                    stats_data = {
                        "avg_time": avg_time,
                        "std_time": std_time,
                        "num_optimizations": num_optimizations,
                        "total_actions_processed": lipo_stats_counter,
                    }

                    node.send_output("lipo_stats", pa.array([stats_data]))
                    print("!!LiPo statistics sent.")
                case "stop":
                    break
    return


if __name__ == "__main__":
    main()

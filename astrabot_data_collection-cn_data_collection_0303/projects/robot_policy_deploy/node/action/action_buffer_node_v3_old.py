'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-06 12:17:34
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-07 19:47:36
FilePath: /rndcode/projects/robot_policy_deploy/node/action/action_buffer_node_v3.py
Description: action buffer node v3:
- Initialize the action buffer based on the registered setup name.
- Dynamically initialize the number of action buffers based on the action meta.
- This deprecates the so-called `dual_action_buffer_node.py` hardcoded for dual arm.
- The action interpolation is now handled inside of the policy node, not here.

Node inputs:
- rollout_toggle: Boolean
- action_popping_tick: Boolean
- action_pred: Action prediction from the policy node.
- reset: Boolean
- stop: Boolean

Node outputs:
- action_*: Multiple action outputs.
- replan_trigger: Boolean
- deploy_stats: Deployment latency stats.
'''

import os
import dora
import pyarrow as pa
from robot_common.robot_setups import RobotConfig
from robot_policy_deploy.common.action.action_buffers_v3 import (
    ActionBufferMode,
    MultiActionBuffer,
    DeployLatencyStats,
)


def main():
    # ENV variables
    control_fps = float(os.getenv("CONTROL_FPS", 200.0))
    buffer_update_mode = os.getenv("BUFFER_UPDATE_MODE", "replace")
    replan_threshold = int(os.getenv("REPLAN_THRESHOLD", -1))  # If -1, determine by delay.
    inference_delay_time_preset = float(os.getenv("INFERENCE_DELAY_TIME_PRESET", 0.0))
    robot_type = os.getenv("ROBOT_TYPE")
    # replan_timeout = float(os.getenv("REPLAN_TIMEOUT", 5.0))

    assert robot_type is not None, "ROBOT_TYPE is not set."

    # Get action meta from the registered robot config.
    robot_config = RobotConfig.get_config_from_name(robot_type)
    action_buffer = MultiActionBuffer(
        action_keys=list(robot_config.actions.keys()),
        update_mode=ActionBufferMode(buffer_update_mode),
        deployment_latency_preset=DeployLatencyStats(
            _inference_interval_in_steps=0,
            _inference_delay_in_steps=int(control_fps * inference_delay_time_preset),
        ),
        replan_threshold=replan_threshold,
        compute_stats=True,
    )

    # Rollout status control.
    rollout_status = False

    # Main loop.
    node = dora.Node()
    for event in node:
        if event["type"] != "INPUT":
            continue
        match event["id"]:
            case "rollout_toggle":
                # Controls rollout.
                rollout_status = not rollout_status
            case "action_popping_tick" if rollout_status:
                # Pop action from the action buffer.
                action, send_replan_trigger = action_buffer.pop()
                # Check if replanning is needed.
                if send_replan_trigger:
                    print(f"[ActionBufferNode] Sending replan trigger.")
                    node.send_output("replan_trigger", pa.array([True]))
                    deploy_stats = action_buffer.get_deployment_latency_stats()
                    node.send_output(
                        "deploy_stats",
                        pa.array([deploy_stats.as_dict()]),
                    )

                for action_name, action_value in action.items():
                    print(f"[ActionBufferNode] Sending action: {action_name}, shape: {action_value.shape}.")
                    node.send_output(
                        f"{action_name}",
                        pa.array(action_value),
                        metadata={"is_valid": True},
                    )
            case "action_pred":
                # Update action buffer with the new action prediction.
                # Recover the shape of the action.
                # action_step = event["metadata"]["action_step"]
                action_pred_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                # Update action buffer and update the deployment latency stats.
                action_buffer.update_action(action_pred_dict)
                deploy_stats = action_buffer.get_deployment_latency_stats()
                node.send_output(
                    "deploy_stats",
                    pa.array([deploy_stats]),
                )
                assert not action_buffer.replanning_needed, \
                    "Replanning is not properly implemented."
            case "reset":
                # Reset everything.
                rollout_status = False
                action_buffer.reset()
            case "stop":
                # Stop the node.
                rollout_status = False
                action_buffer.reset()
                break
    print("[ActionBufferNode] Node stopped.")
    return


if __name__ == "__main__":
    main()

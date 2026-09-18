"""
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-27 23:42:03
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-06-30 16:32:52
FilePath: /code/projects/robot_learning/robot_learning/deployment/node/action/dual_async_action_buffer_node.py
Description:
"""

import dora
import numpy as np
import pyarrow as pa
from robot_policy_deploy.common.action.action_stamped_buffer import DualActionAsyncBuffer
import os
# from robot_learning.common.transform import Transform


def main():
    sample_fps = float(os.getenv("SAMPLE_FPS"))
    control_fps = float(os.getenv("CONTROL_FPS"))
    replan_threshold = int(os.getenv("REPLAN_THRESHOLD"))
    action_exec_offset = int(os.getenv("ACTION_EXEC_OFFSET"))
    interpolate_safe_redundancy = int(os.getenv("INTERPOLATE_SAFE_REDUNDANCY"))
    action_buffer = DualActionAsyncBuffer(
        sample_fps=sample_fps,
        control_fps=control_fps,
        replan_threshold=replan_threshold,
        action_exec_offset=action_exec_offset,
        interpolate_safe_redundancy=interpolate_safe_redundancy,
    )

    last_action = np.zeros((14,))
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False

    for event in node:
        if event["type"] == "INPUT":
            match event["id"]:
                case "rollout_toggle":
                    rollout_toggle = not rollout_toggle
                    # node.send_output("recording", pa.array([rollout_toggle]))
                    print("Rolling out..." if rollout_toggle else "Stopped!")
                case "rollout_ctrl":
                    print("!!Rollout ctrl received: ")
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
                            "action_left_exec",
                            pa.array(action[..., :7]),
                            metadata=metadata,
                        )
                        node.send_output(
                            "action_right_exec",
                            pa.array(action[..., 7:]),
                            metadata=metadata,
                        )
                        # print("!!Action left exec: ", action[..., :7])
                        # print("!!Action right exec: ", action[..., 7:])
                case "action_pred":
                    # print("!!Updating action buffer...")
                    action_step = event["metadata"]["action_step"]
                    # action_step = 25
                    action_pred = event["value"].to_numpy().reshape(action_step, -1)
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
                    print("!!Reset action buffer.")
                # case "replan_policy_trigger_left":
                #     if event["value"][0].as_py():
                #         print("!!Replanning left arm.")
                #         rollout_toggle = False
                #         action_buffer.reset()
                # case "replan_policy_trigger_right":
                #     if event["value"][0].as_py():
                #         print("!!Replanning right arm.")
                #         rollout_toggle = False
                #         action_buffer.reset()
                case "stop":
                    break
    return


if __name__ == "__main__":
    main()

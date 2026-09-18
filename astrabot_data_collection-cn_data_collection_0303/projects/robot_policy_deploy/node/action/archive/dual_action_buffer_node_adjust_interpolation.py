"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-20 12:10:53
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-20 13:20:53
FilePath: /code/projects/robot_learning/robot_learning/deployment/node/action/dual_action_buffer_node_adjust_interpolation.py
Description: read the interpolation number as a dora input. Allow the interpolation number to be changed during runtime.
"""

import dora
import numpy as np
import pyarrow as pa
from robot_learning.deployment.common.action_stamped_buffer import DualActionBuffer
import os
# from robot_learning.common.transform import Transform


def main():
    # Default interpolation number read from environment variable.
    interpolation_num = int(os.getenv("INTERPOLATION_NUM"))
    action_buffer = DualActionBuffer(interpolation_num=interpolation_num)
    last_action = np.zeros((14,))
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False
    for event in node:
        if event["type"] == "INPUT":
            match event["id"]:
                case "interpolation_num":
                    interpolation_num = event["value"].to_numpy(zero_copy_only=False)[0]
                    print(f"!!Interpolation number updated to: {interpolation_num}")
                    action_buffer.interpolation_num = interpolation_num
                case "rollout_toggle":
                    rollout_toggle = not rollout_toggle
                    node.send_output("recording", pa.array([rollout_toggle]))
                    # print("Rolling out..." if rollout_toggle else "Stopped!")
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
                        if (
                            action_buffer.replanning_needed
                            and not is_replan_trigger_sent
                        ):
                            node.send_output("replan_trigger", pa.array([True]))
                            is_replan_trigger_sent = True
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
                    action_pred = event["value"].to_numpy().reshape(action_step, -1)
                    action_buffer.update_action(action_pred)
                    assert not action_buffer.replanning_needed
                    # print("!!Action buffer updated: ", len(action_buffer.action_buffer))
                    is_replan_trigger_sent = False
                case "stop_rollout":
                    rollout_toggle = False
                case "start_rollout":
                    rollout_toggle = True
                case "reset":
                    rollout_toggle = False
                    action_buffer.reset()
                    # print("!!Reset action buffer.")
                case "replan_policy_trigger_left":
                    if event["value"][0].as_py():
                        print("!!Replanning left arm.")
                        rollout_toggle = False
                        action_buffer.reset()
                case "replan_policy_trigger_right":
                    if event["value"][0].as_py():
                        print("!!Replanning right arm.")
                        rollout_toggle = False
                        action_buffer.reset()
                case "stop":
                    break
    return


if __name__ == "__main__":
    main()

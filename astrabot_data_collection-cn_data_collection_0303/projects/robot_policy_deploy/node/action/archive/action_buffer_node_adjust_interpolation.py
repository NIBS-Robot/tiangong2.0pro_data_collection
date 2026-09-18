"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-20 16:36:39
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-20 16:36:41
FilePath: /code/projects/robot_learning/robot_learning/deployment/node/action/action_buffer_node_adjust_interpolation.py
Description: read the interpolation number as a dora input. Allow the interpolation number to be changed during runtime.
"""

import dora

# import numpy as np
import pyarrow as pa
from robot_learning.deployment.common.action_stamped_buffer import SingleActionBuffer
import os
# from robot_learning.common.transform import Transform


def main():
    interpolation_num = int(os.getenv("INTERPOLATION_NUM"))
    action_buffer = SingleActionBuffer(interpolation_num=interpolation_num)
    # null_action = np.zeros((7,))
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False
    replan_trigger_timeout = 200
    replan_accumulated_time = 0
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
                        # print(f"action: {action}")
                        # if action is None:
                        #     # print("Action buffer is empty.")
                        #     action = null_action
                        #     is_valid = False
                        # else:
                        if action is not None:
                            is_valid = True
                            metadata = {"is_valid": is_valid}
                            node.send_output(
                                "action_exec", pa.array(action), metadata=metadata
                            )
                        if action_buffer.replanning_needed:
                            if (
                                not is_replan_trigger_sent
                                or replan_accumulated_time > replan_trigger_timeout
                            ):
                                node.send_output("replan_trigger", pa.array([True]))
                                is_replan_trigger_sent = True
                                replan_accumulated_time = 1
                            else:
                                replan_accumulated_time += 1
                case "action_pred":
                    print("!!Updating action buffer...")
                    action_step = event["metadata"]["action_step"]
                    action_pred = event["value"].to_numpy().reshape(action_step, -1)
                    # print(f"action_pred: {action_pred}")
                    # print("!!Action pred: ", action_pred.shape)
                    action_buffer.update_action(action_pred)
                    assert not action_buffer.replanning_needed
                    # print("!!Action buffer updated: ", len(action_buffer.action_buffer))
                    is_replan_trigger_sent = False
                    replan_accumulated_time = 0
                case "stop":
                    rollout_toggle = False
                    break
                case "reset":
                    rollout_toggle = False
                    action_buffer.reset()
                    # print("!!Reset action buffer.")
    return


if __name__ == "__main__":
    main()

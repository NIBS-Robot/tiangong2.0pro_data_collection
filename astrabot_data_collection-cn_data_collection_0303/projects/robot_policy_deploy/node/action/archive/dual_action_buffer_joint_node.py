'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-04-01 18:32:30
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-04-24 14:07:38
FilePath: /code/projects/robot_learning/robot_learning/deployment/node/action/dual_action_buffer_joint_node.py
Description: 

'''
import dora
# import numpy as np
import pyarrow as pa
from robot_learning.deployment.common.action_stamped_buffer import DualActionBufferJoint
import os
import numpy as np
# from robot_learning.common.transform import Transform


def main():
    interpolation_num = int(os.getenv("INTERPOLATION_NUM"))
    smoothing_added = os.getenv("SMOOTHING_ADDED")
    action_buffer = DualActionBufferJoint(
        interpolation_num=interpolation_num, smoothing_added=smoothing_added
    )
    last_action = np.zeros((14,))
    # null_action = np.zeros((7,))
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False
    # replan_trigger_timeout = 200
    # replan_accumulated_time = 0
    for event in node:
        if event["type"] == "INPUT":
            match event["id"]:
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
                        if action_buffer.replanning_needed and not is_replan_trigger_sent:
                            node.send_output("replan_trigger", pa.array([True]))
                            is_replan_trigger_sent = True
                        node.send_output("action_left_exec", pa.array(action[..., :8]), metadata=metadata)
                        node.send_output("action_right_exec", pa.array(action[..., 8:]), metadata=metadata)
                        # print("!!Action left exec: ", action[..., :7])
                        # print("!!Action right exec: ", action[..., 7:])
                case "action_pred":
                    # print("!!Updating action buffer...")
                    action_step = event["metadata"]["action_step"]
                    action_step = 25
                    action_pred = event["value"].to_numpy().reshape(action_step, -1)
                    # print("!!Action pred: ", action_pred.shape)
                    action_buffer.update_action(action_pred)
                    assert not action_buffer.replanning_needed
                    # print("!!Action buffer updated: ", len(action_buffer.action_buffer))
                    is_replan_trigger_sent = False
                    # replan_accumulated_time = 0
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
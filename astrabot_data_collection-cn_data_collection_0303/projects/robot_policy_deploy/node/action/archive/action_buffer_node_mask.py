'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-03-20 12:04:03
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-14 17:06:44
FilePath: /code/policy_learning_pipline/robot_learning/deployment/node/action/action_buffer_node_mask.py
Description: 
'''
import dora
import numpy as np
import pyarrow as pa
from robot_learning.deployment.common.action_stamped_buffer import SingleActionBuffer
import os

def main():
    interpolation_num = int(os.getenv("INTERPOLATION_NUM"))
    action_buffer = SingleActionBuffer(
        interpolation_num=interpolation_num
    )
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False
    replan_trigger_timeout = 200
    replan_accumulated_time = 0

    # description: the prompt for the current stage
    prompt = [
        "pick up the cup with the handle",
        "open the coffee machine with the gripper",
        "pick up the coffee capsule",
        "place the coffee capsule into the coffee machine",
        "close the coffee machine with the gripper",
    ]
    current_stage = 0
    prompt_sent = False  # Track if prompt has been sent
    last_action = None  # Track last action to detect significant changes

    def detect_stage_change(current_action, last_action):
        if last_action is None:
            return False
            
        # Calculate position changes (first 6 elements are position)
        pos_change = np.linalg.norm(current_action[:6] - last_action[:6])
        
        # Define threshold for significant movement
        movement_threshold = 0.5  # Adjust based on your action space
        
        # Detect stage changes based on significant movement patterns
        if current_stage == 0:  # During pickup
            return current_action[6] == 1 and pos_change < movement_threshold
        elif current_stage == 1:  # During pouring
            # Detect when pouring motion is complete (arm relatively stable)
            return pos_change < movement_threshold
            
        return False

    for event in node:
        if event["type"] == "INPUT":
            match event["id"]:
                case "rollout_toggle":
                    rollout_toggle = not rollout_toggle
                    print("Rolling out..." if rollout_toggle else "Stopped!")
                    if not prompt_sent:  # Only send if not already sent for current stage
                        node.send_output("text_input", pa.array([prompt[current_stage]]))
                        prompt_sent = True
                case "action_popping_tick":
                    if rollout_toggle:
                        action = action_buffer.pop()
                        if action:
                            is_valid = True
                            metadata = {"is_valid": is_valid}
                            node.send_output("action_exec", pa.array(action), metadata=metadata)

                            # Detect stage changes based on action sequence
                            if detect_stage_change(action, last_action):
                                current_stage += 1
                                prompt_sent = False  # Reset the flag when moving to next stage
                                if current_stage < len(prompt):
                                    node.send_output("text_input", pa.array([prompt[current_stage]]))
                                    prompt_sent = True
                            
                            last_action = action.copy()  # Update last action

                        if action_buffer.replanning_needed:
                            if (not is_replan_trigger_sent or replan_accumulated_time > replan_trigger_timeout):
                                node.send_output("replan_trigger", pa.array([True]))
                                is_replan_trigger_sent = True
                                replan_accumulated_time = 1
                            else:
                                replan_accumulated_time += 1
                case "action_pred":
                    action_step = event["metadata"]["action_step"]
                    action_pred = event["value"].to_numpy().reshape(action_step, -1)
                    action_buffer.update_action(action_pred)
                    assert not action_buffer.replanning_needed
                    is_replan_trigger_sent = False
                    replan_accumulated_time = 0
                case "stop":
                    rollout_toggle = False
                    break
                case "reset":
                    rollout_toggle = False
                    action_buffer.reset()
                    current_stage = 0
                    prompt_sent = False
                    last_action = None
                    print("Reset action buffer and stage.")
    return

if __name__ == "__main__":
    main()
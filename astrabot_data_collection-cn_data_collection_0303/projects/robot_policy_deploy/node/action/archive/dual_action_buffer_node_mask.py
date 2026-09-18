"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-03-20 10:19:59
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-03-20 10:48:39
FilePath: /code/policy_learning_pipline/bos_learning/deployment/node/action/dual_action_buffer_node_mask.py
Description: 
"""

import dora
import numpy as np
import pyarrow as pa
from robot_learning.deployment.common.action_stamped_buffer import DualActionBuffer
import os


def main():
    interpolation_num = int(os.getenv("INTERPOLATION_NUM"))
    action_buffer = DualActionBuffer(interpolation_num=interpolation_num)
    last_action = np.zeros((14,))
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False
    
    # description: the prompt for the current stage
    prompt = [
        "pick up the cup with the handle",
        "pick up the transparent cup with the handle",
        "the cup with the handle and the transparent cup with the handle are both been picked up and robot arm is rotating the transparent cup to pull over the bean inside to the cup with handle",
        "place the cup with the handle on the table and place the transparent cup with the handle on the table",
    ]
    current_stage = 0
    prompt_sent = False  # New flag to track if prompt has been sent
    last_action = None  # Track last action to detect significant changes

    def detect_stage_change(current_action, last_action):
        if last_action is None:
            return False
            
        # Get arm positions (first 6 elements for each arm)
        current_left_pos = current_action[:6]
        current_right_pos = current_action[7:13]
        last_left_pos = last_action[:6]
        last_right_pos = last_action[7:13]
        
        # Calculate position changes
        left_change = np.linalg.norm(current_left_pos - last_left_pos)
        right_change = np.linalg.norm(current_right_pos - last_right_pos)
        
        # Define thresholds for significant movement
        movement_threshold = 0.5  # Adjust based on your action space
        
        # Detect stage changes based on significant movement patterns
        if current_stage == 0:  # During first pickup
            return current_action[6] == 1 and left_change < movement_threshold
        elif current_stage == 1:  # During second pickup
            return current_action[13] == 1 and right_change < movement_threshold
        elif current_stage == 2:  # During pouring
            # Detect when pouring motion is complete (both arms relatively stable)
            return left_change < movement_threshold and right_change < movement_threshold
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

                        # Detect stage changes based on action sequence
                        if detect_stage_change(action, last_action):
                            current_stage += 1
                            prompt_sent = False  # Reset the flag when moving to next stage
                            if current_stage < len(prompt):
                                node.send_output("text_input", pa.array([prompt[current_stage]]))
                                prompt_sent = True
                        
                        last_action = action.copy()  # Update last action

                case "action_pred":
                    action_step = event["metadata"]["action_step"]
                    action_pred = event["value"].to_numpy().reshape(action_step, -1)
                    action_buffer.update_action(action_pred)
                    assert not action_buffer.replanning_needed
                    is_replan_trigger_sent = False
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

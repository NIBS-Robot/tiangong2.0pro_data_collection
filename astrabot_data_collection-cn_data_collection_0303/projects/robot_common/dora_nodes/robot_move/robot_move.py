"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-06 11:51:47
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-17 20:09:47
FilePath: /code/projects/robot_learning/robot_learning/dora_node/robot_move/robot_move.py
Description:
"""

from dora import Node
import numpy as np
import pyarrow as pa
import logging
import os
import ast

logger = logging.getLogger(__name__)

# Get the DESIRED_POSE from environment variable
# In YAML this is provided directly as a list
DESIRED_POSE_ENV = os.getenv("DESIRED_POSE")
try:
    # Evaluate the string representation to get the actual list
    DESIRED_POSE = ast.literal_eval(DESIRED_POSE_ENV)
    logger.info(f"Loaded DESIRED_POSE: {DESIRED_POSE}")
except Exception as e:
    logger.error(f"Failed to parse DESIRED_POSE: {e}")

# Main entrypoint
if __name__ == "__main__":
    node = Node()

    action_step = 0
    current_pose = None
    rollout_mode = False
    action_pred = None
    total_poses = len(DESIRED_POSE)
    logger.info(f"Loaded {total_poses} poses to cycle through")

    for event in node:
        if event["id"] == "stop":
            break

        elif event["id"] == "current_pose":
            current_pose = event["value"].to_numpy(zero_copy_only=False)
            logger.info(f"Current pose: {current_pose}")

        elif event["id"] == "switch_mode":
            if rollout_mode:
                rollout_mode = False
            else:
                rollout_mode = True
            print(f"Rollout mode: {rollout_mode}")

        elif event["id"] == "action_pred":
            action_pred = event["value"].to_numpy(zero_copy_only=False)
            action_step = event["metadata"]["action_step"]

        elif event["id"] == "move_robot":
            if not rollout_mode:
                # Get next position in the loop
                position_index = action_step % total_poses
                action = DESIRED_POSE[position_index]
                logger.info(
                    f"Moving to position {position_index + 1}/{total_poses}: {action}"
                )

                if current_pose is not None:
                    # Always add a gripper position to match action shape
                    initial_pose = np.append(current_pose, 0.0)
                else:
                    logger.warning(
                        "No current pose available, using default initial pose"
                    )
                    break

                # Create action sequence with both poses - exactly 2 action steps
                actions = np.array([initial_pose, action])
                logger.info(f"Actions: {actions}")

                # Send in the format expected by action_buffer_node.py's action_pred handler
                event["metadata"]["is_valid"] = True
                event["metadata"]["action_step"] = 2  # Exactly 2 steps

                # Increment action step for next press
                action_step += 1

                # Send as a proper 2D array that can be reshaped as (action_step, -1)
                node.send_output(
                    "action",
                    pa.array(actions.ravel().tolist(), type=pa.float64()),
                    metadata=event["metadata"],
                )
            else:
                if action_pred is not None:
                    interpolation_num = 550
                    node.send_output(
                        "interpolation_num",
                        pa.array([interpolation_num], type=pa.int32()),
                    )
                    event["metadata"]["is_valid"] = True
                    event["metadata"]["action_step"] = 2
                    node.send_output(
                        "action",
                        pa.array(action_pred.ravel().tolist(), type=pa.float64()),
                        metadata=event["metadata"],
                    )

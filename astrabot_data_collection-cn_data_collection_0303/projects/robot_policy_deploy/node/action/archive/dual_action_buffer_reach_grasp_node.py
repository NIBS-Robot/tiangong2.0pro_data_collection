'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-03-18 18:19:57
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-04-09 16:01:06
FilePath: /code/policy_learning_pipline/robot_learning/deployment/node/action/dual_action_buffer_reach_grasp_node.py
Description: 
'''
import dora
import numpy as np
import pyarrow as pa
from robot_learning.deployment.common.action_stamped_buffer import DualActionBuffer
import os
from robot_common.utils.transform_util import Transform


def check_axes_alignment(handle_pose, ee_pose):
    """Check if x-axis of handle and z-axis of ee are pointing towards each other"""
    print(f"Input handle_pose shape: {handle_pose.shape}")
    print(f"Input ee_pose shape: {ee_pose.shape}")
    
    handle_matrix = Transform.convert(
        handle_pose.reshape(1, -1),  # Just reshape to (1, 9)
        from_rep="rotation_6d",
        to_rep="matrix",
        seq="ZYX",
        degrees=False,
        euler_in_rpy=True
    )
    
    ee_pose_scaled = ee_pose.copy()
    ee_pose_scaled[:3] = ee_pose_scaled[:3] / 1000.0  # Convert position from mm to m
    ee_matrix = Transform.convert(
        ee_pose_scaled[:6].reshape(1, -1),  # Reshape to (1, 6)
        from_rep="euler",
        to_rep="matrix",
        seq="ZYX",
        degrees=False,
        euler_in_rpy=True
    )
    
    # Get x-axis of handle and z-axis of ee (only take the rotation part, first 3 rows)
    handle_x = handle_matrix[0, :3, 0]  # First column of rotation matrix
    ee_z = ee_matrix[0, :3, 2]  # Third column of rotation matrix
    
    print(f"handle_x shape: {handle_x.shape}")
    print(f"ee_z shape: {ee_z.shape}")
    print(f"handle_x: {handle_x}")
    print(f"ee_z: {ee_z}")
    
    # Ensure we're working with 3D vectors
    handle_x = handle_x[:3]  # Take only first 3 components if needed
    ee_z = ee_z[:3]  # Take only first 3 components if needed
    
    # Calculate dot product -  dot product should be close to 1
    alignment = np.dot(handle_x, ee_z)
    print(f"Alignment: {alignment}")
    return abs(alignment - 1) < 0.1  # Allow some tolerance, checking if close to 1

def check_position_alignment(object_pose, ee_pose):
    """Check if position of object and ee are close to each other"""
    print(f"Input object_pose shape: {object_pose.shape}")
    print(f"Input ee_pose shape: {ee_pose.shape}")
    return np.linalg.norm(object_pose[:3] - ee_pose[:3]) < 0.2  # Allow some tolerance, checking if close to 0

def main():
    interpolation_num = int(os.getenv("INTERPOLATION_NUM"))
    action_buffer = DualActionBuffer(
        interpolation_num=interpolation_num
    )
    null_action = np.zeros((14,))
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False
    for event in node:
        if event["type"] == "INPUT":
            match event["id"]:
                case "rollout_toggle":
                    rollout_toggle = not rollout_toggle
                    print("Rolling out..." if rollout_toggle else "Stopped!")
                case "action_popping_tick":
                    if rollout_toggle:
                        action = action_buffer.pop()
                        if action is None:
                            # print("Action buffer is empty.")
                            action = null_action
                            is_valid = False
                        else:
                            is_valid = True
                        metadata = {"is_valid": is_valid}
                        if action_buffer.replanning_needed and not is_replan_trigger_sent:
                            node.send_output("replan_trigger", pa.array([True]))
                            is_replan_trigger_sent = True
                        node.send_output("action_left_exec", pa.array(action[..., :7]), metadata=metadata)
                        node.send_output("action_right_exec", pa.array(action[..., 7:]), metadata=metadata)
                        # print("!!Action left exec: ", action[..., :7])
                        # print("!!Action right exec: ", action[..., 7:])
                case "action_pred":
                    # print("!!Updating action buffer...")
                    action_step = event["metadata"]["action_step"]
                    action_pred = event["value"].to_numpy().reshape(action_step, -1)
                    # print("!!Action pred: ", action_pred.shape)
                    action_buffer.update_action(action_pred)
                    assert not action_buffer.replanning_needed
                    # print("!!Action buffer updated: ", len(action_buffer.action_buffer))
                    is_replan_trigger_sent = False
                case "object_pose":
                    object_pose = event["value"].to_numpy()
                    # print(f"handle_pose: {handle_pose}")
                    # print(f"handle_pose shape: {handle_pose.shape}")
                case "left_ee_pose":
                    left_ee_pose = event["value"].to_numpy().reshape(-1)
                    # print(f"ee_pose: {ee_pose}")
                    # print(f"ee_pose shape: {ee_pose.shape}")
                case "right_ee_pose":
                    right_ee_pose = event["value"].to_numpy().reshape(-1)
                    # print(f"ee_pose: {ee_pose}")
                    # print(f"ee_pose shape: {ee_pose.shape}")
                case "grasp_trigger":
                    if object_pose is not None and left_ee_pose is not None and right_ee_pose is not None:
                        left_axes_aligned = check_axes_alignment(object_pose, left_ee_pose)
                        left_position_aligned = check_position_alignment(object_pose, left_ee_pose)
                        right_axes_aligned = check_axes_alignment(object_pose, right_ee_pose)
                        right_position_aligned = check_position_alignment(object_pose, right_ee_pose)
                        if left_axes_aligned and left_position_aligned:
                            # TODO: send grasp action
                            action = action_buffer.pop()
                            if action is None:
                                print("Action buffer is empty.")
                                action = null_action
                                is_valid = False
                                continue
                            else:
                                is_valid = True
                            metadata = {"is_valid": is_valid}
                            action = action[:7]
                            action[6] = 1 if rollout_toggle else 0
                            node.send_output("action_left_exec", pa.array(action), metadata=metadata)
                            rollout_toggle = not rollout_toggle
                            print("Grasping..." if not rollout_toggle else "Releasing...")
                        elif right_axes_aligned and right_position_aligned:
                            # TODO: send grasp action
                            action = action_buffer.pop()
                            if action is None:
                                print("Action buffer is empty.")
                                action = null_action
                                is_valid = False
                                continue
                            else:
                                is_valid = True
                            metadata = {"is_valid": is_valid}
                            action = action[7:]
                            action[6] = 1 if rollout_toggle else 0
                            node.send_output("action_right_exec", pa.array(action), metadata=metadata)
                            rollout_toggle = not rollout_toggle
                            print("Grasping..." if not rollout_toggle else "Releasing...")
                        else:
                            print("Warning: Handle and end-effector orientations not properly aligned!")
                            continue
                case "stop":
                    rollout_toggle = False
                    break
                case "reset":
                    rollout_toggle = False
                    action_buffer.reset()
                    print("!!Reset action buffer.")
    return

if __name__ == "__main__":
    main()
"""
Mock control node for testing - generates synthetic robot state and action data.

Author: Auto-generated
Date: 2025-01-XX
Description: Generates mock robot control data (joint angles, ee_pose, gripper, actions).
"""

import os
import dora
import numpy as np
import pyarrow as pa
import time


def main():
    """Main entry point for mock control node."""
    node = dora.Node()
    
    # Get configuration
    arm_side = os.getenv("ARM_SIDE", "left")  # left or right
    num_joints = int(os.getenv("NUM_JOINTS", 7))
    
    print(f"[mock_control_{arm_side}] Mock control node started for {arm_side} arm")

    frame_count = 0
    start_time = time.time()

    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]

            if dora_id == "state_tick":
                # Generate mock state data
                t = time.time() - start_time

                # Joint angles (7 DOF)
                joint_angles = np.zeros(num_joints, dtype=np.float32)
                for i in range(num_joints):
                    frequency = 0.5 + i * 0.1
                    phase = i * 0.2
                    joint_angles[i] = 0.3 * np.sin(2 * np.pi * frequency * t + phase)

                # End-effector pose (9 DOF: 3 position + 6 rotation_6d)
                ee_position = np.array([
                    0.3 * np.cos(2 * np.pi * 0.2 * t),
                    0.3 * np.sin(2 * np.pi * 0.2 * t),
                    0.2 + 0.1 * np.sin(2 * np.pi * 0.3 * t),
                ], dtype=np.float32)
                
                # Rotation 6D representation (simplified - identity rotation)
                rotation_6d = np.array([
                    1.0, 0.0, 0.0,  # a11, a12, a13
                    0.0, 1.0, 0.0,  # a21, a22, a23
                ], dtype=np.float32)
                
                ee_pose = np.concatenate([ee_position, rotation_6d], dtype=np.float32)

                # Gripper position (1 DOF)
                gripper_position = np.array([
                    0.5 + 0.3 * np.sin(2 * np.pi * 0.1 * t)
                ], dtype=np.float32)

                # Generate mock action data (10 DOF: 3 position + 6 rotation_6d + 1 gripper)
                # Send action along with state at the same rate
                action_position = np.array([
                    0.3 * np.cos(2 * np.pi * 0.2 * t),
                    0.3 * np.sin(2 * np.pi * 0.2 * t),
                    0.2,
                ], dtype=np.float32)
                
                action_rotation = np.array([
                    1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                ], dtype=np.float32)
                
                action_gripper = np.array([0.5], dtype=np.float32)
                
                action = np.concatenate([action_position, action_rotation, action_gripper], dtype=np.float32)

                # Send outputs
                node.send_output("joint_angle", pa.array([joint_angles]))
                node.send_output("ee_pose", pa.array([ee_pose]))
                node.send_output("gripper_position", pa.array([gripper_position]))
                node.send_output("action", pa.array([action]))

                frame_count += 1
                if frame_count % 50 == 0:
                    print(f"[mock_control_{arm_side}] Published {frame_count} state frames")

            elif dora_id == "action":
                # Legacy handler - actions are now sent with state_tick
                # Keep this for backward compatibility but it's not needed
                pass

            elif dora_id == "stop":
                print(f"[mock_control_{arm_side}] Stopping...")
                break


if __name__ == "__main__":
    main()


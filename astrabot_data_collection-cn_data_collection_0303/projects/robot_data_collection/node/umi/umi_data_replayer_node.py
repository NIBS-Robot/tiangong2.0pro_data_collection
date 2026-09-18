"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-04 14:37:38
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-20 16:38:42
FilePath: /rndcode/projects/robot_data_collection/node/umi/umi_data_replayer_node.py
Description:

"""

import os
import numpy as np
import pandas as pd
import pyarrow as pa
from dora import Node
from robot_common.utils.transform_util import Transform, Rotation
from robot_data_collection.umi.common.lakefs_utils import (
    DatasetManager,
    DatasetManagerCfg,
)


def convert_world_poses_to_teleop_actions(
    poses_euler: np.ndarray,
    gripper_values: np.ndarray,
    first_pose_euler: np.ndarray,
) -> np.ndarray:
    """Convert world frame poses to teleop actions with coordinate transformation.

    This function performs the inverse of teleop_convert():
        teleop_convert: tf_teleop -> tf_target_ee
        this function: tf_target_ee -> tf_teleop

    Args:
        poses_euler: (N, 6) array of poses in euler format (x, y, z, roll, pitch, yaw) in mm
        gripper_values: (N, 1) array of gripper values
        first_pose_euler: (6,) first frame pose to use as reference

    Returns:
        (N, 8) array of teleop actions (x, y, z, qx, qy, qz, qw, gripper) in meters
    """
    # Define fixed_teleop_to_ee (same as in xarm_robot_control.py)
    fixed_teleop_to_ee = Transform(
        rotation=Rotation.from_euler(
            seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
        ),
        translation=np.zeros(3),
    )

    # Parse first pose as reference (will become origin after set_new_origin)
    first_pose = Transform.from_rep(
        first_pose_euler, from_rep="euler", seq="ZYX", degrees=False, euler_in_rpy=True
    )

    # Batch process all poses using Transform's built-in batch support
    # Parse all current poses at once (N, 6) -> Transform with N steps
    current_poses = Transform.from_rep(
        poses_euler, from_rep="euler", seq="ZYX", degrees=False, euler_in_rpy=True
    )

    # Compute delta in world frame: origin^-1 * pose_i (batch operation)
    delta_world = current_poses.to_relative(first_pose)

    # Transform to teleop frame: fixed_teleop_to_ee * delta_world * fixed_teleop_to_ee^-1 (batch)
    delta_teleop = fixed_teleop_to_ee * delta_world * fixed_teleop_to_ee.inverse()

    # Convert to quaternion format (x, y, z, qx, qy, qz, qw) (N, 7)
    delta_quat = delta_teleop.to_rep(to_rep="quaternion")

    # Scale translation from mm to meters
    delta_quat[:, :3] = delta_quat[:, :3] / 1000.0

    # Concatenate with gripper values (N, 8)
    teleop_actions = np.concatenate([delta_quat, gripper_values], axis=1)

    return teleop_actions


# read environment variables
lakefs_root_path = str(os.getenv("LAKEFS_ROOT_PATH"))
rel_data_dir = str(os.getenv("REL_DATA_DIR"))
episode_id = int(os.getenv("EPISODE_ID"))
mode = str(os.getenv("MODE", "absolute"))
assert mode in ["relative", "absolute"], "Mode must be either relative or absolute"

# download the dataset
dataset_manager = DatasetManager(
    cfg=DatasetManagerCfg(
        dataset_root=lakefs_root_path,
    )
)
downloaded_data_dir = dataset_manager.get_dataset(rel_data_dir)

# read action left and right
parquet_file = sorted(list(downloaded_data_dir.rglob("*.parquet")))[episode_id]
df = pd.read_parquet(parquet_file, columns=["action_left", "action_right"])
action_left = np.stack(df["action_left"].values)
action_right = np.stack(df["action_right"].values)
print(f"[UMI Data Replayer] Loaded {len(action_left)} actions from {parquet_file.name}")

# convert the action left and right to robot action
left_gripper, right_gripper = action_left[:, -1:], action_right[:, -1:]
left_action, right_action = action_left[:, :9], action_right[:, :9]

# Convert rotation representation
action_left_tf = Transform.convert(
    left_action,
    from_rep="rotation_6d",
    to_rep="euler",
    seq="ZYX",
    degrees=False,
    euler_in_rpy=True,
)
action_right_tf = Transform.convert(
    right_action,
    from_rep="rotation_6d",
    to_rep="euler",
    seq="ZYX",
    degrees=False,
    euler_in_rpy=True,
)

if mode == "relative":
    # Convert world frame poses to teleop actions
    # This performs the inverse of teleop_convert() to replay recorded trajectories
    robot_actions_left = convert_world_poses_to_teleop_actions(
        poses_euler=action_left_tf,
        gripper_values=left_gripper,
        first_pose_euler=action_left_tf[0],
    )
    robot_actions_right = convert_world_poses_to_teleop_actions(
        poses_euler=action_right_tf,
        gripper_values=right_gripper,
        first_pose_euler=action_right_tf[0],
    )

    print(f"[UMI Data Replayer] Converted to relative mode (relative to first frame)")
    print(f"[UMI Data Replayer] Transformed to teleop coordinate frame")
    print(
        f"[UMI Data Replayer] First frame delta should be ~0: {robot_actions_left[0, :3]}"
    )
else:
    # Absolute mode: directly concatenate euler angles with gripper
    robot_actions_left = np.concatenate([action_left_tf, left_gripper], axis=1)
    robot_actions_right = np.concatenate([action_right_tf, right_gripper], axis=1)
    print(f"[UMI Data Replayer] Using absolute mode")


def main():
    node = Node()
    action_index = 0
    total_actions = len(robot_actions_left)
    started = False
    origin_set = False

    for event in node:
        if event["type"] == "INPUT":
            # Exit with ESC key
            if event["id"] == "stop":
                print("Stop signal received - exiting program")
                break

            # Toggle replay with space key
            if event["id"] == "replay_toggle":
                started = not started
                if started:
                    print(
                        f"Replay started! Ready to send {total_actions} actions from index {action_index}"
                    )
                    # In relative mode, need to set origin first
                    if mode == "relative" and not origin_set:
                        print(
                            "[UMI Data Replayer] Setting new origin for relative mode..."
                        )
                        node.send_output(
                            "action_left",
                            pa.array(np.zeros(8 if mode == "relative" else 7)),
                            metadata={"is_valid": False},
                        )
                        node.send_output(
                            "action_right",
                            pa.array(np.zeros(8 if mode == "relative" else 7)),
                            metadata={"is_valid": False},
                        )
                        origin_set = True
                else:
                    print("Replay paused")

            # Reset to first frame with Shift+R
            if event["id"] == "reset":
                action_index = 0
                started = False
                origin_set = False  # Reset origin flag
                print(f"Reset to first frame. Ready to replay {total_actions} actions")

            # Send actions when ticking and started
            if event["id"] == "tick" and started:
                if action_index < total_actions:
                    action_left = robot_actions_left[action_index]
                    node.send_output(
                        "action_left",
                        pa.array(action_left),
                        metadata={"is_valid": True},
                    )
                    action_right = robot_actions_right[action_index]
                    node.send_output(
                        "action_right",
                        pa.array(action_right),
                        metadata={"is_valid": True},
                    )
                    print(f"Sent action {action_index + 1}/{total_actions}")
                    action_index += 1
                else:
                    print(
                        f"All {total_actions} actions have been sent. Press Space to restart or Shift+R to reset."
                    )
                    started = False


if __name__ == "__main__":
    main()

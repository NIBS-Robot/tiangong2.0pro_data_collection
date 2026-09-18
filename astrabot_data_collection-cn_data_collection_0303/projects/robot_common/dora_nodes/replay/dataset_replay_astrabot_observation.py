import random
#import time
from typing import List
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
#from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer
from robot_learning.dataset.script.visualize_dataset import visualize_dataset
import argparse

import dora
import pyarrow as pa
import numpy as np
import time
import os
import cv2
import torch
from robot_common.utils.transform_util import Transform


def main(root_path=None):
    root_path = os.getenv("DATASET_ROOT_PATH", "N/A")

    if root_path is None:
        root_path = "/home/connor/work/dataset/dataset_2025-04-22_11-14-47"
    
    dataset = LeRobotDatasetManager(
        repo_id="coffee_test",
        root=root_path
    )


    print(f"Total episodes: {dataset.meta.total_episodes}")
    print(f"Total frames: {dataset.meta.total_frames}")


    index = 0
    pressed = False
    start_record = False
    node = dora.Node()
    for event in node:
        if event["id"] == "record_toggle":
            # dora_data = event["value"]
            # pressed = dora_data[
            #         0
            #     ].as_py()  # If True: On pressed / False: On released.
            # if pressed:
            start_record = not start_record
            print(f"start_record: {start_record}")
        if event["id"] == "tick":
            if start_record:
                episode_data = dataset[index]  # Get first episode
                episode_index = episode_data["episode_index"]
                if episode_index != 0:
                    print(f"episode_index: {episode_index}")
                    index -= 1
                head_images = episode_data["observation_images_head"]
                left_wrist_images = episode_data["observation_images_left_wrist"]
                right_wrist_images = episode_data["observation_images_right_wrist"]
                chest_images = episode_data["observation_images_chest"]
                ee_pose_left = episode_data["observation_states_ee_pose_left"]
                joint_angle_left = episode_data["observation_states_joint_angle_left"]
                gripper_left = episode_data["observation_states_gripper_left"]
                ee_pose_right = episode_data["observation_states_ee_pose_right"]
                joint_angle_right = episode_data["observation_states_joint_angle_right"]
                gripper_right = episode_data["observation_states_gripper_right"]
                action_left = episode_data["action_left"]
                action_right = episode_data["action_right"]


                print(f"index: {index}")
                index += 1

                # 转换为numpy数组并调整通道顺序为 [H, W, C]
                head_images = head_images.permute(1, 2, 0).numpy()
                left_wrist_images = left_wrist_images.permute(1, 2, 0).numpy()
                right_wrist_images = right_wrist_images.permute(1, 2, 0).numpy()
                chest_images = chest_images.permute(1, 2, 0).numpy()

                # 确保数据在0-255范围内
                if head_images.dtype == np.float32:
                    head_images = (head_images * 255).astype(np.uint8)
                if left_wrist_images.dtype == np.float32:
                    left_wrist_images = (left_wrist_images * 255).astype(np.uint8)
                if right_wrist_images.dtype == np.float32:
                    right_wrist_images = (right_wrist_images * 255).astype(np.uint8)
                if chest_images.dtype == np.float32:
                    chest_images = (chest_images * 255).astype(np.uint8)


                pose_converted = Transform.convert(
                    ee_pose_left[..., :9],
                    from_rep="rotation_6d",
                    to_rep="euler",
                    seq="ZYX",
                    degrees=False,
                    euler_in_rpy=True,
                )
                ee_pose_left = pose_converted

                pose_converted = Transform.convert(
                    ee_pose_right[..., :9],
                    from_rep="rotation_6d",
                    to_rep="euler",
                    seq="ZYX",
                    degrees=False,
                    euler_in_rpy=True,
                )
                ee_pose_right = pose_converted

                gripper = action_left[..., 9:]  # (1,) or ()
                pose_converted = Transform.convert(
                    action_left[..., :9],
                    from_rep="rotation_6d",
                    to_rep="euler",
                    seq="ZYX",
                    degrees=False,
                    euler_in_rpy=True,
                )
                key_converted = np.concatenate(
                    [pose_converted, gripper], axis=-1, dtype=np.float32
                )
                action_left = key_converted
                # print(f"action_left: {action_left}")

                gripper = action_right[..., 9:]  # (1,) or ()
                pose_converted = Transform.convert(
                    action_right[..., :9],
                    from_rep="rotation_6d",
                    to_rep="euler",
                    seq="ZYX",
                    degrees=False,
                    euler_in_rpy=True,
                )
                key_converted = np.concatenate(
                    [pose_converted, gripper], axis=-1, dtype=np.float32
                )
                action_right = key_converted
                # print(f"action_right: {action_right}")
                # print(f"action_right_type: {type(action_right)}")

                node.send_output("head_images", pa.array(head_images.reshape(-1)))
                node.send_output("left_wrist_images", pa.array(left_wrist_images.reshape(-1)))
                node.send_output("right_wrist_images", pa.array(right_wrist_images.reshape(-1)))
                node.send_output("chest_images", pa.array(chest_images.reshape(-1)))
                node.send_output("ee_pose_left", pa.array(ee_pose_left))
                node.send_output("joint_angle_left", pa.array(joint_angle_left.numpy()))
                node.send_output("gripper_left", pa.array(gripper_left.numpy()))
                node.send_output("ee_pose_right", pa.array(ee_pose_right))
                node.send_output("joint_angle_right", pa.array(joint_angle_right.numpy()))
                node.send_output("gripper_right", pa.array(gripper_right.numpy()))
                node.send_output("action_left", pa.array(action_left))
                node.send_output("action_right", pa.array(action_right))
                               



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize dataset episodes')
    parser.add_argument('--root', type=str, default=None, 
                        help='Root path to the dataset')
    args = parser.parse_args()
    
    main(args.root)


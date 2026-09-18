"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 16:36:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-13 14:21:36
FilePath: /rndcode/projects/robot_data_collection/node/umi/umi_action_node.py
Description:
"""

import os
import dora
import pyarrow as pa
from robot_data_collection.scripts.umi_gripper_detection import (
    detect_gripper_from_image,
    create_gripper_interpolator,
)
from robot_data_collection.scripts.umi_data_utils import (
    quest_action_to_umi_action,
    umi_action_to_robot_action,
)
import yaml
import numpy as np


def main():
    # ================Initialize dora.===============
    node = dora.Node()

    # ================Initialize gripper detector.===============
    if_detect_gripper = int(os.getenv("IF_DETECT_GRIPPER", 0))
    print(f"[umi_action_processor_node] IF_DETECT_GRIPPER: {if_detect_gripper}")
    camera_info_path = os.getenv(
        "CAMERA_INFO_PATH",
        "/home/house1/junhao/rndcode/projects/robot_data_collection/config/umi/camera_info.yaml",
    )
    # print(f"[umi_action_processor_node] Loading camera info from: {camera_info_path}")
    if not os.path.exists(camera_info_path):
        raise FileNotFoundError(f"Camera info file not found: {camera_info_path}")
    with open(camera_info_path, "r") as f:
        camera_info = yaml.load(f, Loader=yaml.SafeLoader)

    # Create a dedicated interpolator instance for this action processor
    gripper_interpolator = create_gripper_interpolator(
        buffer_size=30,  # Keep more samples for 60Hz (0.5 seconds of data)
        max_change_rate=2.0,  # Allow faster changes for 60Hz
        default_gripper_state=0.0,
        interpolation_window=0.1,  # Shorter window for faster response at 60Hz
        enable_performance_monitoring=True,  # Monitor performance at 60Hz
    )

    cached_image = None
    cached_action = None
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            dora_data = event["value"]
            # get the cached action and image
            if (
                dora_id == "observation_images_right_wrist_camera"
                or dora_id == "observation_images_left_wrist_camera"
            ):
                cached_image = dora_data
            elif dora_id == "action":
                # print(f"[umi_action_processor_node] Received action: {dora_data.to_numpy()}")
                cached_action = dora_data.to_numpy()

            # ========== quest action to umi action ==========
            elif dora_id == "tick":
                if cached_action is not None:
                    action = quest_action_to_umi_action(cached_action)
                    # print(f"[umi_action_processor_node] Processed action: {action}")
                    # ========== gripper processing ==========
                    if if_detect_gripper == 0:
                        # if not detect gripper, set gripper to 0
                        action[-1] = 0.0
                        # print(f"[umi_action_processor_node] Sending action: {action}")
                        node.send_output("umi_action", pa.array(action))
                    elif if_detect_gripper == 1:
                        # if detect gripper, set gripper to the value detected from the image
                        if cached_image is not None:
                            # Reshape the flattened image data to the correct shape (480, 640, 3)
                            image_reshaped = np.array(cached_image).reshape(480, 640, 3)
                            gripper_value = detect_gripper_from_image(
                                image_reshaped,
                                camera_info,
                                use_interpolation=True,
                                interpolator=gripper_interpolator,
                            )
                            action[-1] = float(gripper_value)
                            # print(f"[umi_action_processor_node detect gripper] Sending action: {action}")
                            node.send_output("umi_action", pa.array(action))
                        else:
                            # if detect gripper but no image, use interpolated state
                            gripper_value = detect_gripper_from_image(
                                np.zeros((480, 640, 3), dtype=np.uint8),
                                camera_info,
                                use_interpolation=True,
                                interpolator=gripper_interpolator,
                            )
                            action[-1] = float(gripper_value)
                            # print(f"[umi_action_processor_node not detect gripper] Sending action: {action}")
                            node.send_output("umi_action", pa.array(action))
                    else:
                        # fallback
                        # print(f"[umi_action_processor_node] Sending action: {action}")
                        node.send_output("umi_action", pa.array(action))
                    robot_action = umi_action_to_robot_action(action, data_type="quat")
                    node.send_output("robot_action", pa.array(robot_action))
                    # print(f"[umi_action_processor_node] Sending robot_action: {robot_action}")
            elif dora_id == "stop":
                break


if __name__ == "__main__":
    main()

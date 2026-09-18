"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 16:36:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-20 16:41:43
FilePath: /rndcode/projects/robot_data_collection/node/umi/umi_action_node_v2.py
Description:
"""

import os
import dora
import pyarrow as pa
from robot_data_collection.umi.scripts.gripper_detection import (
    GripperDetector,
    GripperDetectionConfig,
)
from robot_data_collection.umi.hardware.quest_umi import QuestUmiLeft, QuestUmiRight
from robot_data_collection.umi.common.action_utils import (
    quest_action_to_umi_action,
    umi_action_to_robot_action,
)
import numpy as np


def main():
    # ================Initialize dora.===============
    node = dora.Node()

    # ================Initialize gripper detector.===============
    if_detect_gripper = int(os.getenv("IF_DETECT_GRIPPER", 0))
    print(f"[umi_action_processor_node] IF_DETECT_GRIPPER: {if_detect_gripper}")

    # Initialize QuestUmi configuration based on setup type
    quest_umi_type = os.getenv("QUEST_UMI_TYPE", "quest_umi_right")
    print(f"[umi_action_processor_node] QUEST_UMI_TYPE: {quest_umi_type}")

    if quest_umi_type == "quest_umi_left":
        quest_umi = QuestUmiLeft()
    elif quest_umi_type == "quest_umi_right":
        quest_umi = QuestUmiRight()
    else:
        raise ValueError(
            f"Invalid QUEST_UMI_TYPE: {quest_umi_type}. Use 'quest_umi_left' or 'quest_umi_right'"
        )

    # Create gripper detection configuration
    gripper_config = GripperDetectionConfig(
        buffer_size=30,  # Keep more samples for 60Hz (0.5 seconds of data)
        max_change_rate=2.0,  # Allow faster changes for 60Hz
        default_gripper_state=0.0,
        interpolation_window=0.1,  # Shorter window for faster response at 60Hz
        enable_performance_monitoring=True,  # Monitor performance at 60Hz
        debug_mode=bool(int(os.getenv("GRIPPER_DEBUG_MODE", 0))),  # Optional debug mode
    )

    # Create gripper detector with hardware integration
    gripper_detector = GripperDetector.from_quest_umi(quest_umi, gripper_config)

    cached_image = None
    cached_action = None
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            dora_data = event["value"]
            # get the cached action and image
            if dora_id == "camera":
                # print(f"[umi_action_processor_node] Received image sum: {len(dora_data)}")
                if len(dora_data) != 480 * 640 * 3:
                    # print(
                    #     f"[umi_action_processor_node] Received image: {len(dora_data)}"
                    # )
                    continue
                else:
                    cached_image = dora_data
                    node.send_output("checked_image", pa.array(dora_data))
            if dora_id == "action":
                # print(f"[umi_action_processor_node] Received action: {dora_data.to_numpy()}")
                cached_action = dora_data.to_numpy()

            # ========== quest action to umi action ==========
            if dora_id == "tick":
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
                            try:
                                # print(f"[umi_action_processor_node] Received image: {len(cached_image)}")
                                image_reshaped = np.array(cached_image).reshape(
                                    480, 640, 3
                                )
                            except Exception as e:
                                print(
                                    f"[umi_action_processor_node] Failed to reshape image to (480,640,3): {e}. Skipping gripper detection."
                                )
                                print(
                                    f"[umi_action_processor_node] Received image: {cached_image.shape} sum: {cached_image.sum()}"
                                )
                                node.send_output("umi_action", pa.array(action))
                                robot_action = umi_action_to_robot_action(
                                    action, data_type="quat"
                                )
                                node.send_output("robot_action", pa.array(robot_action))
                                continue
                            gripper_value, confidence = gripper_detector.detect_gripper(
                                image_reshaped,
                                timestamp=None,  # Use current time
                                debug=gripper_config.debug_mode,
                            )
                            action[-1] = float(gripper_value)
                            # print(f"[umi_action_processor_node detect gripper] Confidence: ss{confidence:.2f}, Sending action: {action}")
                            node.send_output("umi_action", pa.array(action))
                        else:
                            # print(f"[umi_action_processor_node] No image received.")
                            # if detect gripper but no image, use interpolated state from detector
                            gripper_value = (
                                gripper_detector.interpolator.get_smoothed_state()
                            )
                            action[-1] = float(gripper_value)
                            # print(f"[umi_action_processor_node no image] Using interpolated state: {action}")
                            node.send_output("umi_action", pa.array(action))
                    else:
                        # fallback
                        # print(f"[umi_action_processor_node] Sending action: {action}")
                        node.send_output("umi_action", pa.array(action))
                    robot_action = umi_action_to_robot_action(action, data_type="quat")
                    node.send_output("robot_action", pa.array(robot_action))
                    # print(f"[umi_action_processor_node] Sending robot_action: {robot_action}")
            if dora_id == "stop":
                break


if __name__ == "__main__":
    main()

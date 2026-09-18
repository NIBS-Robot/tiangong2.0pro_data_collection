"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 16:36:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-10-31 18:12:38
FilePath: /rndcode/projects/robot_data_collection/node/umi/umi_state_node_v2.py
Description:
"""

import os
import dora
import pyarrow as pa
from robot_data_collection.umi.utils.gripper_detection import (
    GripperDetector,
    GripperDetectionConfig,
)
from robot_data_collection.umi.hardware.quest_umi import QuestUmiLeft, QuestUmiRight
from robot_data_collection.umi.common.state_utils import (
    quest_state_to_umi_state,
    umi_state_to_robot_state,
)
import numpy as np
from copy import deepcopy
from robot_common.data_types import RotationRepr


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
        max_change_rate=30.0,  # Allow faster changes for 60Hz
        default_gripper_state=0.0,
        interpolation_window=0.01,  # Shorter window for faster response at 60Hz
        enable_performance_monitoring=True,  # Monitor performance at 60Hz
        debug_mode=bool(int(os.getenv("GRIPPER_DEBUG_MODE", 0))),  # Optional debug mode
    )

    # Create gripper detector with hardware integration
    gripper_detector = GripperDetector.from_quest_umi(quest_umi, gripper_config)

    cached_image = None
    cached_state = None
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
                cached_state = dora_data.to_numpy()

            # ========== quest action to umi action ==========
            elif dora_id == "tick":
                if cached_state is not None:
                    state = quest_state_to_umi_state(cached_state)
                    # print(f"[umi_action_processor_node] Processed action: {action}")
                    # ========== gripper processing ==========
                    if if_detect_gripper == 0:
                        # if not detect gripper, set gripper to 0
                        state[-1] = 0.0
                        # print(f"[umi_action_processor_node] Sending action: {action}")
                        node.send_output("umi_state", pa.array(state))
                    elif if_detect_gripper == 1:
                        # if detect gripper, set gripper to the value detected from the image
                        if cached_image is not None:
                            # Reshape the flattened image data to the correct shape (480, 640, 3)
                            image_reshaped = np.array(cached_image).reshape(480, 640, 3)
                            gripper_value, confidence = gripper_detector.detect_gripper(
                                image_reshaped,
                                timestamp=None,  # Use current time
                                debug=gripper_config.debug_mode,
                            )
                            state[-1] = float(gripper_value)
                            # print(f"[umi_action_processor_node detect gripper] Confidence: ss{confidence:.2f}, Send ing action: {action}")
                            node.send_output("umi_state", pa.array(state))
                        else:
                            # if detect gripper but no image, use interpolated state from detector
                            gripper_value = (
                                gripper_detector.interpolator.get_smoothed_state()
                            )
                            state[-1] = float(gripper_value)
                            # print(f"[umi_action_processor_node no image] Using interpolated state: {action}")
                            node.send_output("umi_state", pa.array(state))
                    else:
                        # fallback
                        # print(f"[umi_action_processor_node] Sending action: {action}")
                        node.send_output("umi_state", pa.array(state))
                    robot_state = umi_state_to_robot_state(
                        state, rotation_repr=RotationRepr.QUAT
                    )
                    robbot_action = deepcopy(robot_state)
                    robbot_action[-1] = 1 - robbot_action[-1]
                    node.send_output("robot_state", pa.array(robot_state))
                    node.send_output("robot_action", pa.array(robbot_action))
                    # print(f"[umi_action_processor_node] Sending robot_action: {robot_action}")
            elif dora_id == "stop":
                break


if __name__ == "__main__":
    main()

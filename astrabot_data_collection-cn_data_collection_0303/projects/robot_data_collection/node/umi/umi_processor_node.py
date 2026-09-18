"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-10-31 18:13:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-02 21:03:45
FilePath: /rndcode/projects/robot_data_collection/node/umi/umi_processor_node.py
Description:
"""

import os
import dora
import pyarrow as pa
from robot_common.data_types import RotationRepr
from robot_data_collection.umi.hardware import QuestUmi
from robot_data_collection.umi.utils.gripper_detector import (
    GripperDetector,
    GripperDetectionConfig,
)
from robot_data_collection.umi.common.state_utils import quest_state_to_umi_state


def main(quest_umi_type, debug_mode):
    node = dora.Node()

    quest_umi_class = QuestUmi.get_choice_class(quest_umi_type)
    quest_umi = quest_umi_class()

    gripper_config = GripperDetectionConfig(
        buffer_size=30,
        max_change_rate=30.0,
        default_gripper_state=0.0,
        interpolation_window=0.01,
        enable_performance_monitoring=True,
        debug_mode=debug_mode,
    )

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
                cached_image = dora_data.to_numpy()
            elif dora_id == "action":
                cached_state = dora_data.to_numpy()

            elif dora_id == "tick":
                if cached_state is not None:
                    umi_state = quest_state_to_umi_state(
                        cached_state,
                        from_repr=RotationRepr.QUAT,
                        to_repr=RotationRepr.QUAT,
                    )

                    # Detect or interpolate gripper width (mm)
                    if cached_image is not None:
                        # Reshape the flattened image data to the correct shape (480, 640, 3)
                        image_reshaped = cached_image.reshape(480, 640, 3)
                        gripper_width_mm, confidence = gripper_detector.detect_gripper(
                            image_reshaped,
                            timestamp=None,  # Use current time
                            debug=gripper_config.debug_mode,
                        )
                    else:
                        # No image available, use interpolated gripper width
                        gripper_width_mm = (
                            gripper_detector.interpolator.get_gripper_width()
                        )

                    # Set gripper width in umi_state (mm)
                    umi_state[-1] = float(gripper_width_mm)
                    node.send_output("umi_state", pa.array(umi_state))

                    # Convert gripper width to action [0, 1] for umi_action
                    umi_action = umi_state.copy()
                    umi_action[-1] = gripper_detector.interpolator.get_gripper_action()
                    node.send_output("umi_action", pa.array(umi_action))
            elif dora_id == "stop":
                break


if __name__ == "__main__":
    quest_umi_type = os.getenv("QUEST_UMI_TYPE")
    print(f"[umi_action_processor_node] QUEST_UMI_TYPE: {quest_umi_type}")

    debug_mode = bool(int(os.getenv("GRIPPER_DEBUG_MODE", 0)))
    print(f"[umi_action_processor_node] GRIPPER_DEBUG_MODE: {debug_mode}")

    main(quest_umi_type, debug_mode)

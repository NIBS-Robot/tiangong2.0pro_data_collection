"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-08-20 13:11:13
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-08-20 14:24:43
FilePath: /rndcode/projects/robot_common/dora_nodes/sensors/umi_hardware_calibration.py
Description:
"""

import os
import dora
from robot_data_collection.scripts.umi_gripper_detection import (
    detect_gripper_from_image,
)
import numpy as np


def main():
    print("[umi_hardware_calibration] Starting node...")

    try:
        # ================Initialize dora.===============
        node = dora.Node()
        print("[umi_hardware_calibration] Dora node initialized successfully")

        # ================Initialize gripper detector.===============
        if_detect_gripper = int(os.getenv("IF_DETECT_GRIPPER", 0))
        print(f"[umi_hardware_calibration] IF_DETECT_GRIPPER: {if_detect_gripper}")

        camera_info = {
            "camera_matrix": np.array(
                [
                    [347.3735360097417, 0.0, 311.5117446867187],
                    [0.0, 348.03616123637966, 278.099098294522],
                    [0.0, 0.0, 1.0],
                ]
            ),
            "distortion_coefficients": np.array(
                [
                    -0.33240261774811936,
                    0.14556691097316213,
                    9.718710937411091e-05,
                    1.019091541616045e-06,
                    -0.034918616283556414,
                ]
            ),
        }
        print(f"camera_info: {camera_info}")
        print("[umi_hardware_calibration] Camera info loaded successfully")

        print("[umi_hardware_calibration] Node ready, waiting for events...")
        image = None
        for event in node:
            if event["type"] == "INPUT":
                if event["id"] == "stop":
                    print("[umi_hardware_calibration] Stop signal received")
                    break
                elif event["id"] == "image":
                    try:
                        image = event["value"].to_numpy(zero_copy_only=False)
                        shape = event["metadata"]["shape"]
                        image = image.reshape(shape)
                    except Exception as e:
                        print(f"[umi_hardware_calibration] Error processing image: {e}")
                        continue

                elif event["id"] == "tick":
                    if if_detect_gripper and image is not None:
                        gripper_state = detect_gripper_from_image(
                            image, camera_info, if_debug=True
                        )
                        print(
                            f"[umi_hardware_calibration] Gripper state: {gripper_state}"
                        )

                        # # Send gripper state as output
                        # node.send_output("gripper_state", pa.array([gripper_state]))
                        # run_realtime_detection(camera_info_path, 2)
                    else:
                        print(
                            "[umi_hardware_calibration] Gripper detection disabled, processing image only"
                        )

        print("[umi_hardware_calibration] Node stopped normally")
        return 0

    except Exception as e:
        print(f"[umi_hardware_calibration] Fatal error: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)

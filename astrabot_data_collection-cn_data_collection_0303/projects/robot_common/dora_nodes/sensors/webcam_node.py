"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-30 11:29:46
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-09 17:55:31
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/webcam_node.py
Description: Node for capturing images from a webcam w/ opencv.

"""

import os

# import time
import numpy as np
import cv2
from robot_common.utils.dora import DoraImageCodec, RGB8
from robot_runtime.dora import (
    DoraNodeChild,
    PythonSource,
    NodeInput,
    NodeOutput,
    TimerOutput,
)
from dora import Node


class WebCamNode(DoraNodeChild):
    def _source(self):
        return PythonSource(module="robot_common.dora_nodes.sensors.webcam_node")

    def _inputs(self):
        return [
            NodeInput(name="tick", data_type="timer").with_source(
                TimerOutput(interval="millis/33")
            ),
            NodeInput(name="stop"),
        ]

    def _outputs(self):
        self.output = NodeOutput(
            name="image", description="output image", data_type="image"
        )
        return [self.output]

    # TODO: config


if __name__ == "__main__":
    # =============Initialize Camera=============
    CAMERA_ID = os.getenv("CAMERA_ID", "/dev/video18")
    # If CAMERA_ID starts with /dev/, use it as is, otherwise convert to int
    CAMERA_ID = (
        CAMERA_ID
        if isinstance(CAMERA_ID, str) and CAMERA_ID.startswith("/dev/")
        else int(CAMERA_ID)
    )

    CAMERA_WIDTH = int(os.getenv("IMAGE_WIDTH", 640))
    CAMERA_HEIGHT = int(os.getenv("IMAGE_HEIGHT", 480))
    FPS = int(os.getenv("FPS", 30))
    VISUALIZE = bool(int(os.getenv("VISUALIZE", 0)))
    video_capture = cv2.VideoCapture(CAMERA_ID)
    font = cv2.FONT_HERSHEY_SIMPLEX

    try:
        video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        video_capture.set(cv2.CAP_PROP_FPS, FPS)
    except Exception as e:
        print(e)

    # print("================================================")
    # print("Webcam ID:", CAMERA_ID)
    # print(f"Webcam fps: {video_capture.get(cv2.CAP_PROP_FPS)}, width: {video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)}, height: {video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
    # print("================================================")
    # =============Initialize Node=============
    node = Node()
    # nodes_config = node.dataflow_descriptor()["nodes"]
    # print(nodes_config)
    cv2.setNumThreads(1)
    # =============Main Loop=============
    for event in node:
        if event["id"] == "stop":
            break
        ret, frame = video_capture.read()
        # current_t = time.time()
        if not ret:
            frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
            cv2.putText(
                frame,
                f"No Webcam was found at: {CAMERA_ID}",
                (int(30), int(30)),
                font,
                0.75,
                (255, 255, 255),
                2,
                1,
            )

        image, meta = DoraImageCodec.encode_array(
            frame, encoding=RGB8(), src_color_format="bgr"
        )

        node.send_output("image", image, metadata=meta)
        if VISUALIZE:
            display_frame = frame  # Convert back to BGR for display
            cv2.imshow(str(CAMERA_ID), display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    video_capture.release()
    print("Webcam released")

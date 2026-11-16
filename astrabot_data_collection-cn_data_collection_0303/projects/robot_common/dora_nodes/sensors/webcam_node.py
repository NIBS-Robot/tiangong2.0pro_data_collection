"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-30 11:29:46
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-09 17:55:31
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/webcam_node.py
Description: Node for capturing images from a webcam w/ opencv.

Set FAIL_ON_CAMERA_READ_ERROR=1 to fail instead of publishing a placeholder.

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


def read_camera_frame(video_capture, camera_id, width, height, fail_on_read_error):
    ret, frame = video_capture.read()
    if ret:
        return frame
    if fail_on_read_error:
        raise RuntimeError(f"[webcam_node] Failed to read from {camera_id}")

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(
        frame,
        f"No Webcam was found at: {camera_id}",
        (30, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        1,
    )
    return frame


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
    FAIL_ON_READ_ERROR = bool(int(os.getenv("FAIL_ON_CAMERA_READ_ERROR", "0")))
    video_capture = cv2.VideoCapture(CAMERA_ID)

    try:
        # 640×480 YUYV 是未压缩格式,每路约 640×480×2B×30fps ≈ 18.4 MB/s,两路 ≈ 37 MB/s。
        # USB 2.0 的等时(isochronous)传输会按协商好的格式/分辨率/帧率预留带宽,两路加起来超过这个 Hub 能分配的上限,
        # 第二个相机的 STREAMON 被内核拒绝(ENOSPC),表现就是 read() 永远返回 False,节点却不会报错退出。
        # MJPG 是压缩流(带宽约降到 1/10),所以就装得下了。
        # 数采图启用 FAIL_ON_CAMERA_READ_ERROR,读失败时直接退出而不是写假图。
        video_capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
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
        frame = read_camera_frame(
            video_capture,
            CAMERA_ID,
            CAMERA_WIDTH,
            CAMERA_HEIGHT,
            FAIL_ON_READ_ERROR,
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

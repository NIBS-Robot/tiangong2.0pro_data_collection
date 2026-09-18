'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-30 11:29:46
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-04-14 18:32:48
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/webcam_node.py
Description: Node for capturing images from a webcam w/ opencv.

'''
import os
# import time
import numpy as np
import cv2
import pyarrow as pa

from dora import Node
from robot_common.utils.dora import DoraImageCodec, RGB8
# =============Initialize Camera=============
CAMERA_ID = os.getenv("CAMERA_ID", "/dev/video0")
# If CAMERA_ID starts with /dev/, use it as is, otherwise convert to int
CAMERA_ID = CAMERA_ID if isinstance(CAMERA_ID, str) and CAMERA_ID.startswith("/dev/") else int(CAMERA_ID)

CAMERA_WIDTH = int(os.getenv("IMAGE_WIDTH", 640))
CAMERA_HEIGHT = int(os.getenv("IMAGE_HEIGHT", 480))
FPS = int(os.getenv("FPS", 30))
VISUALIZE = bool(os.getenv("VISUALIZE", False))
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
cv2.setNumThreads(1)
# =============Main Loop=============
for event in node:
    if event["id"] == "stop":
        break
    ret, frame = video_capture.read()
    if ret:
        frame = frame[:, :, [2, 1, 0]]  # Always convert BGR to RGB
    # current_t = time.time()
    if not ret:
        frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
        cv2.putText(frame, f"No Webcam was found at: {CAMERA_ID}",
            (int(30), int(30)), font, 0.75, (255, 255, 255), 2, 1)
    else:
        frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))
        data, metadata = DoraImageCodec.encode_array(
                frame, RGB8(), src_color_format="rgb"
            )
        node.send_output(
            "image",
            pa.array(data),
            metadata=metadata
        )
    if VISUALIZE:
        display_frame = frame[:, :, [2, 1, 0]]  # Convert back to BGR for display
        cv2.imshow(str(CAMERA_ID), display_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

video_capture.release()
print("Webcam released")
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
import pyarrow as pa

from dora import Node
import time

# =============Initialize Camera=============
CAMERA_ID = os.getenv("CAMERA_ID", "/dev/video18")
# If CAMERA_ID starts with /dev/, use it as is, otherwise convert to int
CAMERA_ID = (
    CAMERA_ID
    if isinstance(CAMERA_ID, str) and CAMERA_ID.startswith("/dev/")
    else int(CAMERA_ID)
)

CAMERA_WIDTH = int(os.getenv("IMAGE_WIDTH", 2560))
CAMERA_HEIGHT = int(os.getenv("IMAGE_HEIGHT", 720))
FPS = int(os.getenv("FPS", 15))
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
cv2.setNumThreads(1)
print("Webcam node initialized")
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
    
    # 从中间分开 2560×720 -> 两张 1280×720
    mid_point = CAMERA_WIDTH // 2
    left_frame = frame[:, :mid_point, :]  # 左半部分
    right_frame = frame[:, mid_point:, :]  # 右半部分
    
    # 再 resize 到 640×480
    left_640 = cv2.resize(left_frame, (640, 480))
    right_640 = cv2.resize(right_frame, (640, 480))
    
    # 直接使用 pa.array() 发送，避免编码器导致的共享内存问题
    node.send_output(
        "left_image",
        pa.array(left_640.ravel()),
        metadata={"shape": [480, 640, 3], "data_type": "image/rgb8"}
    )

    time.sleep(1e-3)

    node.send_output(
        "right_image",
        pa.array(right_640.ravel()),
        metadata={"shape": [480, 640, 3], "data_type": "image/rgb8"}
    )
    
    if VISUALIZE:
        # 显示处理后的两张图片（转换回BGR用于显示）
        display_left = left_640[:, :, [2, 1, 0]]  # Convert back to BGR for display
        display_right = right_640[:, :, [2, 1, 0]]  # Convert back to BGR for display
        cv2.imshow(f"{CAMERA_ID} - Left", display_left)
        cv2.imshow(f"{CAMERA_ID} - Right", display_right)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

video_capture.release()
print("Webcam released")

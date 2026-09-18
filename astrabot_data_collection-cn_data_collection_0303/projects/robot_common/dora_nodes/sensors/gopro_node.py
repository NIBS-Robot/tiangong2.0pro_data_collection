"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-30 11:29:46
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-01-13 12:46:21
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/sensors/gopro_node.py
Description: Node for capturing images from a gopro w/ opencv.
    Note that additional video recording hardware is needed.

"""

import os
import numpy as np
import cv2
import pyarrow as pa

from dora import Node

# =============Initialize Camera=============

CAMERA_ID = int(os.getenv("CAMERA_ID", 0))
CAMERA_WIDTH = int(os.getenv("IMAGE_WIDTH", 640))
CAMERA_HEIGHT = int(os.getenv("IMAGE_HEIGHT", 480))
FPS = int(os.getenv("FPS", 30))

# v =
VISUALIZE = bool(int(os.getenv("VISUALIZE")))
print("[gopro_node] Visualize: ", VISUALIZE)
video_capture = cv2.VideoCapture(CAMERA_ID, cv2.CAP_V4L2)
font = cv2.FONT_HERSHEY_SIMPLEX


width, height = (1920, 1080)

try:
    video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # video_capture.set(cv2.CAP_PROP_FPS, FPS)
except Exception as e:
    print(e)

start_x = width // 2 - height * 4 // 6
new_width = height * 4 // 3


print("================================================")
print(f"GoPro ID: {CAMERA_ID}")
print(
    f"GoPro fps: {video_capture.get(cv2.CAP_PROP_FPS)}, width: {video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)}, height: {video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)}"
)
print("================================================")

cv2.setNumThreads(1)

# =============Initialize Node=============
node = Node()
print("[gopro_node] Spinning...")
# =============Main Loop=============
for event in node:
    if event["id"] == "stop":
        break
    ret, frame = video_capture.read()
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # current_t = pa.array([time.time()])
    if not ret:
        frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
        cv2.putText(
            frame,
            "No Webcam was found at index %d" % (CAMERA_ID),
            (int(30), int(30)),
            font,
            0.75,
            (255, 255, 255),
            2,
            1,
        )
    else:
        # Crop to 4:3
        # Raw frame is 1280x720
        # Reshape to 960x720
        frame = frame[:height, start_x:start_x + new_width, :]
        # Resize to desired shape
        frame = cv2.resize(frame, (640, 480))
        node.send_output(
            "image",
            pa.array(frame.ravel()),
        )
        # print("[gopro_node] frame arrive at", time.time())
    if VISUALIZE:
        cv2.imshow(str(CAMERA_ID), frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
# =============Post-loop Handling=============
video_capture.release()
if VISUALIZE:
    cv2.destroyAllWindows()
print("================================================")
print(f"GoPro {CAMERA_ID} stopped")
print("================================================")

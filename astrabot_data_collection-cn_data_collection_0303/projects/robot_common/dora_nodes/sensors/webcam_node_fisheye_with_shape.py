'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-30 11:29:46
LastEditors: connor.jiang
LastEditTime: 2025-03-06 14:46:41
FilePath: /policy_learning_pipline/robot_learning/data_collection_dora/node/sensors/webcam_node.py
Description: Node for capturing images from a webcam w/ opencv.

'''
import os
# import time
import numpy as np
import cv2
import pyarrow as pa

from dora import Node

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
    # set the camera to MJPEG format    
    video_capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    video_capture.set(cv2.CAP_PROP_FPS, FPS)

except Exception as e:
    print(e)

fourcc = video_capture.get(cv2.CAP_PROP_FOURCC)
fourcc_str = "".join([chr((int(fourcc) >> 8 * i) & 0xFF) for i in range(4)])
# print("================================================") 
# print("Webcam ID:", CAMERA_ID)
# print(f"Webcam format: {fourcc_str}")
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
        frame = frame[:, :, [2, 1, 0]]  # Adjust BGR to RGB order
    # current_t = time.time()
    if not ret:
        frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
        cv2.putText(frame, "No Webcam was found at index %d" % (CAMERA_ID),
            (int(30), int(30)), font, 0.75, (255, 255, 255), 2, 1)
    else:

        if frame.shape[1] > 640:
            # First crop 15% from the center, then resize to 640x480
            center_x, center_y = frame.shape[1] // 2, frame.shape[0] // 2
            crop_width, crop_height = int(frame.shape[1] * 0.85), int(frame.shape[0] * 0.85)
            cropped_frame = frame[center_y - crop_height // 2:center_y + crop_height // 2,
                                center_x - crop_width // 2:center_x + crop_width // 2]
            resized_frame = cv2.resize(cropped_frame, (640, 480))
        else:
            resized_frame = frame
        node.send_output(
            "image",
            pa.array(frame.ravel()),
            metadata={"shape": (CAMERA_HEIGHT, CAMERA_WIDTH, 3)}
        )
    if VISUALIZE:
        if frame.shape[1] > 640:
            cv2.imshow(str(CAMERA_ID), resized_frame)
        else:
            cv2.imshow(str(CAMERA_ID), frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

video_capture.release()
print("Webcam released")
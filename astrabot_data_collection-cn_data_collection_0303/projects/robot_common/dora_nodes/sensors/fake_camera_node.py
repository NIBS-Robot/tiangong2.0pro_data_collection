'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-19 20:27:13
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-01-19 20:43:21
FilePath: /buffer_refactor/policy_learning_pipline/robot_learning/dora_node/sensors/fake_camera_node.py
Description: 1. Fake camera node for testing.
'''
import numpy as np
import dora
import os
import pyarrow as pa


CAMERA_WIDTH = int(os.getenv("IMAGE_WIDTH", 640))
CAMERA_HEIGHT = int(os.getenv("IMAGE_HEIGHT", 480))
fake_image = np.ones((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8) * 254
node = dora.Node()
for event in node:
    if event["type"] == "INPUT":
        if event["id"] == "tick":
            # print(event)
            node.send_output("image", pa.array(fake_image.ravel()))
        elif event["id"] == "stop":
            break
print("[Fake Camera Node] Done")
"""
相机可视化节点 — 使用 OpenCV 将多路相机图像显示在屏幕上。

图像数据格式:
  相机节点使用 DoraImageCodec.encode_array() 发送图像:
    - pyarrow uint8 数组, 存放 ravel() 展平后的 RGB 像素
    - metadata 中包含 "shape": [H, W, 3] 和 "encoding": "rgb8" / "bgr8"
  → 解码: storage.to_numpy().reshape(H, W, 3) → RGB → cv2.cvtColor → BGR 显示

输入:
  - image_head:       头部相机右图 (head_camera/right_image)
  - image_left_wrist:  左腕相机 (left_wrist_camera/image)
  - image_right_wrist: 右腕相机 (right_wrist_camera/image)

按 'q' 或关闭任意窗口即可退出。
"""

import sys
import numpy as np
from dora import Node

# 窗口名称
WINDOW_HEAD = "Head Camera (right)"
WINDOW_LEFT_WRIST = "Left Wrist Camera"
WINDOW_RIGHT_WRIST = "Right Wrist Camera"


def decode_image(event_value, event_metadata):
    """将 Dora 事件中的图像数据解码为 BGR numpy 数组 (HWC, uint8)。

    相机节点编码方式 (DoraImageCodec):
      RGB8.encode:  pa.array(rgb_array.ravel(), type=pa.uint8())
      BGR8.encode:  pa.array(bgr_array.ravel(), type=pa.uint8())
      metadata: {"encoding": "rgb8"|"bgr8", "shape": [H, W, 3]}
    """
    # pyarrow uint8 数组 → numpy
    storage = event_value  # pa.Array (uint8, 1D)
    frame = storage.to_numpy().astype(np.uint8)

    # 从 metadata 获取形状和编码
    # metadata 格式 (DoraImageCodec.encode): {"data_type": "image/rgb8", "shape": [H, W, 3], ...}
    shape = event_metadata["shape"]
    height, width = shape[0], shape[1]

    data_type = event_metadata.get("data_type", "image/rgb8")
    encoding = data_type.split("/")[-1]  # "image/rgb8" → "rgb8"

    # reshape 为 HWC
    frame = frame.reshape((height, width, 3))

    # RGB → BGR (OpenCV 显示需要 BGR)
    if encoding == "rgb8":
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    # bgr8 不需要转换

    return frame


def main():
    # 延迟导入 cv2，避免在无显示器环境下导入失败阻塞启动
    global cv2
    try:
        import cv2 as _cv2
        cv2 = _cv2
    except ImportError:
        print("[CameraVisualizer] OpenCV (cv2) 未安装，请执行: pip install opencv-python")
        sys.exit(1)

    node = Node()

    # 当前帧缓存
    frame_head = None
    frame_left = None
    frame_right = None

    print("[CameraVisualizer] 启动，按 'q' 或关闭窗口退出...")

    # 创建窗口
    cv2.namedWindow(WINDOW_HEAD, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_LEFT_WRIST, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_RIGHT_WRIST, cv2.WINDOW_NORMAL)

    for event in node:
        if event["type"] == "INPUT":
            eid = event["id"]

            if eid == "image_head":
                frame_head = decode_image(event["value"], event["metadata"])
            elif eid == "image_left_wrist":
                frame_left = decode_image(event["value"], event["metadata"])
            elif eid == "image_right_wrist":
                frame_right = decode_image(event["value"], event["metadata"])

        elif event["id"] == "stop":
            break

        # 显示已有帧
        if frame_head is not None:
            cv2.imshow(WINDOW_HEAD, frame_head)
        if frame_left is not None:
            cv2.imshow(WINDOW_LEFT_WRIST, frame_left)
        if frame_right is not None:
            cv2.imshow(WINDOW_RIGHT_WRIST, frame_right)

        # 按 'q' 或关闭窗口退出
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if (cv2.getWindowProperty(WINDOW_HEAD, cv2.WND_PROP_VISIBLE) < 1
                and cv2.getWindowProperty(WINDOW_LEFT_WRIST, cv2.WND_PROP_VISIBLE) < 1
                and cv2.getWindowProperty(WINDOW_RIGHT_WRIST, cv2.WND_PROP_VISIBLE) < 1):
            break

    cv2.destroyAllWindows()
    print("[CameraVisualizer] 退出.")


if __name__ == "__main__":
    main()

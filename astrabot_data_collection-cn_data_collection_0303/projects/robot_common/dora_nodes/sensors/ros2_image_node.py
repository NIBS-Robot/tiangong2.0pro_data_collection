"""
Forward a ROS2 camera topic into a dora graph.

The Tiangong 2 Pro camera is published by the robot's own ROS2 stack, so unlike
`single_zed_node.py` / `webcam_node.py` this node never opens a device: it just
subscribes to a `sensor_msgs/Image` topic and republishes the latest frame on
every tick, encoded like the other camera nodes (see `DoraImageCodec`).

Env vars:
- ROS2_TOPIC:   image topic to subscribe to. Default: /camera/color/image_raw
- IMAGE_WIDTH / IMAGE_HEIGHT: resize the frame when the publisher uses another
  size. The data buffer stores images with the shape declared in the robot
  config, so they must match. 0 (default) keeps the incoming size.
- MAX_FRAME_AGE: stop publishing the cached frame after this many seconds.
  Default: 0.5.
- VISUALIZE:    show the frames in an OpenCV window (0/1). Default: 0
"""

import os
import threading
import time

import cv2
import numpy as np
import rclpy
from dora import Node
from rclpy.node import Node as ROS2Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image as ROS2Image

from robot_common.utils.dora import DoraImageCodec, RGB8

# Channel count of the encodings we accept, keyed by sensor_msgs/Image.encoding.
CHANNELS = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}


def decode(msg: ROS2Image) -> np.ndarray:
    """Convert a sensor_msgs/Image message to a contiguous HxWx3 RGB uint8 array."""
    channels = CHANNELS.get(msg.encoding)
    if channels is None:
        raise ValueError(f"unsupported encoding: {msg.encoding}")
    # Reshape row by row: msg.step may include padding at the end of each row.
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    frame = rows[:, : msg.width * channels].reshape(msg.height, msg.width, channels)
    if channels == 4:  # Drop the alpha channel.
        frame = frame[:, :, :3]
    if msg.encoding.startswith("bgr"):
        frame = frame[:, :, ::-1]
    return np.ascontiguousarray(frame)  # The slices above are strided views.


class Ros2ImageBridge(ROS2Node):
    """Keep the latest frame; the dora loop below sends it from the main thread.

    rclpy callbacks run in the spin thread, and dora requires send_output to be
    called from the thread that runs the event loop, so the frame is handed over
    through a lock instead of being sent from the callback.
    """

    def __init__(self):
        super().__init__("ros2_image_bridge")
        self.topic = os.getenv("ROS2_TOPIC", "/camera/color/image_raw")
        self.width = int(os.getenv("IMAGE_WIDTH", 0))
        self.height = int(os.getenv("IMAGE_HEIGHT", 0))
        self.max_frame_age_s = float(os.getenv("MAX_FRAME_AGE", "0.5"))
        self.frame = None
        self.frame_received_at = None
        self.lock = threading.Lock()
        self.subscription = self.create_subscription(
            ROS2Image,
            self.topic,
            self.callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.get_logger().info(f"Subscribed to {self.topic}")

    def callback(self, msg: ROS2Image):
        try:
            frame = decode(msg)
            if (
                self.width
                and self.height
                and frame.shape[:2] != (self.height, self.width)
            ):
                frame = cv2.resize(frame, (self.width, self.height))
        except Exception as e:  # Malformed frame or unsupported encoding.
            self.get_logger().warning(f"Dropping frame: {e}")
            return
        with self.lock:
            self.frame = frame
            self.frame_received_at = time.monotonic()

    def get_frame(self):
        with self.lock:
            if (
                self.frame is None
                or time.monotonic() - self.frame_received_at > self.max_frame_age_s
            ):
                return None
            return self.frame


def main():
    rclpy.init()
    bridge = Ros2ImageBridge()
    spin_thread = threading.Thread(target=rclpy.spin, args=(bridge,), daemon=True)
    spin_thread.start()

    visualize = bool(int(os.getenv("VISUALIZE", 0)))
    node = Node()
    print("[ros2_image_node] Spinning...")
    for event in node:
        if event["id"] == "stop":
            break
        frame = bridge.get_frame()
        if frame is None:
            continue  # Nothing published on the topic yet.
        image, metadata = DoraImageCodec.encode_array(
            frame, encoding=RGB8(), src_color_format="rgb"
        )
        node.send_output("image", image, metadata=metadata)
        if visualize:
            cv2.imshow(bridge.topic, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    rclpy.shutdown()
    spin_thread.join(timeout=1.0)
    cv2.destroyAllWindows()
    print("[ros2_image_node] Stopped.")


if __name__ == "__main__":
    main()

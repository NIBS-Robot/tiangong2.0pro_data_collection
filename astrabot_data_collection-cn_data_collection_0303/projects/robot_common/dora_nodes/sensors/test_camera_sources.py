import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from robot_common.dora_nodes.data_buffer.data_buffer_node import stale_image_keys
from robot_common.dora_nodes.sensors.ros2_image_node import Ros2ImageBridge
from robot_common.dora_nodes.sensors.webcam_node import read_camera_frame


class FailedCapture:
    def read(self):
        return False, None


class TestCameraSources(unittest.TestCase):
    def test_usb_camera_can_fail_closed(self):
        with self.assertRaises(RuntimeError):
            read_camera_frame(FailedCapture(), "/dev/missing", 640, 480, True)

    def test_usb_camera_keeps_old_placeholder_by_default(self):
        frame = read_camera_frame(FailedCapture(), "/dev/missing", 640, 480, False)
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertGreater(frame.max(), 0)

    def test_ros2_frame_expires(self):
        bridge = Ros2ImageBridge.__new__(Ros2ImageBridge)
        bridge.frame = np.zeros((2, 2, 3), dtype=np.uint8)
        bridge.frame_received_at = 10.0
        bridge.max_frame_age_s = 0.5
        bridge.lock = threading.Lock()

        with patch.object(time, "monotonic", return_value=10.4):
            self.assertIsNotNone(bridge.get_frame())
        with patch.object(time, "monotonic", return_value=10.6):
            self.assertIsNone(bridge.get_frame())

    def test_stale_camera_input_is_detected(self):
        features = [
            "observation_images_head",
            "observation_images_left_wrist",
            "observation_states_joint_angle_left",
        ]
        last_received = {
            "observation_images_head": 9.0,
            "observation_images_left_wrist": 10.8,
        }

        self.assertEqual(
            stale_image_keys(features, set(), last_received, 11.0, 0.5),
            ["observation_images_head"],
        )
        self.assertEqual(
            stale_image_keys(
                features,
                {"observation_images_head"},
                last_received,
                11.0,
                0.5,
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()

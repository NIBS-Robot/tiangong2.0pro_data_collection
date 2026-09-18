"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 18:26:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-10-30 18:26:44
FilePath: /rndcode/projects/robot_data_collection/umi/utils/gripper_detection.py
Description: Optimized real-time gripper detection with hardware integration
"""

import cv2
import time
import threading
import numpy as np
from collections import deque
from termcolor import colored
from dataclasses import dataclass
from typing import Optional, Tuple
from robot_data_collection.umi.hardware.gripper import UmiGripper, BaseGripper
from robot_data_collection.umi.hardware.camera import (
    BaseCamera,
)
from robot_data_collection.umi.hardware.tag import BaseArucoTag
from robot_data_collection.umi.hardware.quest_umi import QuestUmiLeft, QuestUmiRight
from robot_data_collection.umi.common.cv_utils import image_check


@dataclass
class GripperDetectionConfig:
    """Configuration for gripper detection system."""

    tag_size: float = 16.0
    buffer_size: int = 30
    max_change_rate: float = 50.0
    default_gripper_state: float = 0.0
    interpolation_window: float = 0.01
    enable_performance_monitoring: bool = False
    debug_mode: bool = False
    confidence_threshold: float = 0.01  # Variance threshold for confidence


class RealTimeGripperInterpolator:
    """
    Optimized real-time interpolator for gripper state with hardware integration.
    """

    def __init__(
        self,
        config: GripperDetectionConfig,
        gripper_hardware: Optional[UmiGripper] = None,
    ):
        """
        Initialize the gripper interpolator with hardware configuration.

        Args:
            config: Detection configuration
            gripper_hardware: Hardware gripper configuration (uses default if None)
        """
        self.config = config
        self.gripper_hardware = gripper_hardware or UmiGripper()

        # State buffers with pre-allocated memory for better performance
        self.gripper_buffer = deque(maxlen=config.buffer_size)
        self.timestamp_buffer = deque(maxlen=config.buffer_size)
        self.confidence_buffer = deque(maxlen=config.buffer_size)

        # Current state
        self.current_gripper_state = config.default_gripper_state
        self.last_update_time = time.time()
        self.last_valid_detection_time = time.time()

        # Thread safety
        self.lock = threading.Lock()

        # Performance monitoring
        self.update_count = 0
        self.last_performance_log = time.time()
        self.detection_failures = 0
        self.total_updates = 0

        # Pre-computed weights for exponential smoothing
        self._weights = np.exp(-np.arange(config.buffer_size) * 0.3)
        self._weights = self._weights / np.sum(self._weights)

    def update(
        self,
        new_gripper_state: float,
        timestamp: Optional[float] = None,
        confidence: float = 1.0,
    ) -> float:
        """
        Update the interpolator with a new gripper state and confidence.

        Args:
            new_gripper_state: New detected gripper state
            timestamp: Current timestamp (uses time.time() if None)
            confidence: Detection confidence [0, 1]

        Returns:
            float: Interpolated gripper state
        """
        if timestamp is None:
            timestamp = time.time()

        with self.lock:
            self.total_updates += 1

            # Add to buffer
            self.gripper_buffer.append(new_gripper_state)
            self.timestamp_buffer.append(timestamp)
            self.confidence_buffer.append(confidence)

            # Check if we have enough data for interpolation
            if len(self.gripper_buffer) < 2:
                self.current_gripper_state = new_gripper_state
                self.last_update_time = timestamp
                return self.current_gripper_state

            # Calculate time since last update
            dt = timestamp - self.last_update_time
            if dt <= 0:
                return self.current_gripper_state

            # Rate limiting with confidence-based adaptation
            max_change = self.config.max_change_rate * dt * confidence
            state_change = new_gripper_state - self.current_gripper_state

            if abs(state_change) > max_change:
                # Apply rate limiting
                if state_change > 0:
                    new_gripper_state = self.current_gripper_state + max_change
                else:
                    new_gripper_state = self.current_gripper_state - max_change

            # Enhanced interpolation with confidence weighting
            if len(self.gripper_buffer) >= 6:  # At least 100ms of data at 60Hz
                # Use confidence-weighted exponential average
                recent_values = list(self.gripper_buffer)[-6:]
                recent_confidences = list(self.confidence_buffer)[-6:]

                # Calculate variance for stability detection
                variance = np.var(recent_values)

                # Adaptive smoothing based on confidence and stability
                if (
                    variance < self.config.confidence_threshold
                    and np.mean(recent_confidences) > 0.8
                ):
                    # High confidence and stable - use more smoothing
                    alpha = min(0.2, dt / self.config.interpolation_window)
                else:
                    # Low confidence or unstable - use less smoothing
                    alpha = min(0.6, dt / self.config.interpolation_window)

                # Confidence-weighted interpolation
                weighted_state = np.average(recent_values, weights=recent_confidences)
                self.current_gripper_state = (
                    1 - alpha
                ) * self.current_gripper_state + alpha * weighted_state
            else:
                # Simple smoothing for initial frames
                alpha = min(0.5, dt / self.config.interpolation_window)
                self.current_gripper_state = (
                    1 - alpha
                ) * self.current_gripper_state + alpha * new_gripper_state

            self.last_update_time = timestamp
            if confidence > 0.5:
                self.last_valid_detection_time = timestamp

            # Performance monitoring
            if self.config.enable_performance_monitoring:
                self._update_performance_monitoring()

            return self.current_gripper_state

    def _update_performance_monitoring(self):
        """Update performance monitoring statistics."""
        self.update_count += 1
        current_time = time.time()
        if current_time - self.last_performance_log >= 5.0:
            fps = self.update_count / (current_time - self.last_performance_log)
            success_rate = (
                (self.total_updates - self.detection_failures)
                / max(1, self.total_updates)
                * 100
            )
            print(
                f"[GripperInterpolator] Performance: {fps:.1f} FPS, "
                f"Success Rate: {success_rate:.1f}%, "
                f"Buffer: {len(self.gripper_buffer)}"
            )
            self.update_count = 0
            self.last_performance_log = current_time

    def get_smoothed_state(self) -> float:
        """Get the current smoothed gripper state."""
        with self.lock:
            return self.current_gripper_state

    def get_gripper_width(self) -> float:
        """Get the current gripper width in mm."""
        with self.lock:
            return self.gripper_hardware.get_gripper_width(self.current_gripper_state)

    def get_detection_confidence(self) -> float:
        """Get the average confidence of recent detections."""
        with self.lock:
            if len(self.confidence_buffer) == 0:
                return 0.0
            return np.mean(list(self.confidence_buffer)[-10:])  # Last 10 detections

    def reset(self, gripper_state: Optional[float] = None):
        """Reset the interpolator to a specific state."""
        with self.lock:
            if gripper_state is None:
                gripper_state = self.config.default_gripper_state

            self.gripper_buffer.clear()
            self.timestamp_buffer.clear()
            self.confidence_buffer.clear()
            self.current_gripper_state = gripper_state
            self.last_update_time = time.time()
            self.last_valid_detection_time = time.time()
            self.detection_failures = 0
            self.total_updates = 0


class GripperDetector:
    """Main gripper detection class with hardware integration."""

    def __init__(
        self,
        config: GripperDetectionConfig,
        camera: BaseCamera,
        left_tag: Optional["BaseArucoTag"] = None,
        right_tag: Optional["BaseArucoTag"] = None,
        gripper: Optional["BaseGripper"] = None,
    ):
        """
        Initialize gripper detector.

        Args:
            config: Detection configuration
            camera: Camera hardware configuration
            left_tag: Left ArUco tag configuration (optional)
            right_tag: Right ArUco tag configuration (optional)
        """
        self.config = config
        self.camera = camera
        self.left_tag = left_tag
        self.right_tag = right_tag
        self.interpolator = RealTimeGripperInterpolator(config)

        # Use tag size from tag configuration if available
        if left_tag is not None:
            self.config.tag_size = left_tag.tag_size
        elif right_tag is not None:
            self.config.tag_size = right_tag.tag_size

        # Pre-allocate ArUco detector for better performance
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)

        # Cache camera matrices
        self._camera_matrices = {}
        self._distortion_coefficients = {}

    @classmethod
    def from_quest_umi(
        cls,
        quest_umi: QuestUmiLeft | QuestUmiRight,
        config: Optional[GripperDetectionConfig] = None,
    ) -> "GripperDetector":
        """
        Create a GripperDetector from a QuestUmi instance.

        Args:
            quest_umi: QuestUmi instance (left or right)
            config: Optional custom configuration

        Returns:
            GripperDetector: Configured detector instance
        """
        if config is None:
            config = GripperDetectionConfig()

        # Use tag size from QuestUmi
        if isinstance(quest_umi, QuestUmiLeft):
            config.tag_size = quest_umi.tag_left.tag_size
        elif isinstance(quest_umi, QuestUmiRight):
            config.tag_size = quest_umi.tag_right.tag_size
        else:
            raise ValueError(f"Invalid QuestUmi instance: {type(quest_umi)}")

        return cls(
            config=config,
            camera=quest_umi.camera,
            left_tag=quest_umi.tag_left,
            right_tag=quest_umi.tag_right,
        )

    def _get_camera_params(
        self, image_shape: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get cached camera parameters for given image shape."""
        height, width = image_shape[:2]
        key = (width, height)

        if key not in self._camera_matrices:
            camera_info = self.camera.get_camera_info(width, height)
            self._camera_matrices[key] = np.array(camera_info["camera_matrix"]).reshape(
                3, 3
            )
            self._distortion_coefficients[key] = np.array(
                camera_info["distortion_coefficients"]
            )

        return self._camera_matrices[key], self._distortion_coefficients[key]

    @image_check(shape=(..., 3))
    def detect_gripper(
        self,
        image: np.ndarray,
        timestamp: Optional[float] = None,
        debug: Optional[bool] = None,
    ) -> Tuple[float, float]:
        """
        Detect gripper state from image with confidence.
        60 frame takes 0.047 seconds at i9-13900K

        Args:
            image: Input image
            timestamp: Current timestamp
            debug: Override debug mode

        Returns:
            Tuple[float, float]: (gripper_state, confidence)
        """
        debug = debug if debug is not None else self.config.debug_mode

        try:
            # Get camera parameters
            K, D = self._get_camera_params(image.shape)

            # ArUco detection
            corners, ids, _ = self.detector.detectMarkers(image)

            if ids is None or len(ids) == 0:
                if debug:
                    print(colored("No ArUco markers detected.", "red"))
                return self.interpolator.get_smoothed_state(), 0.0

            # Filter markers to only include the expected tag IDs
            expected_tag_ids = []
            if self.left_tag is not None:
                expected_tag_ids.append(self.left_tag.tag_id)
            if self.right_tag is not None:
                expected_tag_ids.append(self.right_tag.tag_id)

            if len(expected_tag_ids) != 2:
                if debug:
                    print(
                        colored(
                            "GripperDetector requires both left_tag and right_tag to be configured.",
                            "red",
                        )
                    )
                return self.interpolator.get_smoothed_state(), 0.0

            # Find corners and indices for the expected tags
            filtered_corners = []
            filtered_ids = []
            for i, marker_id in enumerate(ids.flatten()):
                if marker_id in expected_tag_ids:
                    filtered_corners.append(corners[i])
                    filtered_ids.append(marker_id)

            if len(filtered_ids) < 2:
                if debug:
                    detected_ids = ids.flatten().tolist()
                    print(
                        colored(
                            f"Less than two expected ArUco markers detected. "
                            f"Expected: {expected_tag_ids}, Detected: {detected_ids}",
                            "red",
                        )
                    )
                return self.interpolator.get_smoothed_state(), 0.0

            # Pose estimation
            try:
                # Use solvePnP for pose estimation (OpenCV 4.7+ replacement)
                rvecs, tvecs = [], []
                valid_corners = []
                valid_ids = []

                for corner, marker_id in zip(filtered_corners[:2], filtered_ids[:2]):
                    # Define 3D object points for the marker (assuming marker is on XY plane at Z=0)
                    object_points = np.array(
                        [
                            [-self.config.tag_size / 2, self.config.tag_size / 2, 0],
                            [self.config.tag_size / 2, self.config.tag_size / 2, 0],
                            [self.config.tag_size / 2, -self.config.tag_size / 2, 0],
                            [-self.config.tag_size / 2, -self.config.tag_size / 2, 0],
                        ],
                        dtype=np.float32,
                    )

                    # Solve PnP to get pose
                    success, rvec, tvec = cv2.solvePnP(object_points, corner[0], K, D)
                    if success:
                        rvecs.append(rvec)
                        tvecs.append(tvec)
                        valid_corners.append(corner)
                        valid_ids.append(marker_id)

                # Convert to numpy arrays for compatibility
                rvecs = np.array(rvecs) if rvecs else np.array([])
                tvecs = np.array(tvecs) if tvecs else np.array([])

                if len(tvecs) < 2:
                    if debug:
                        print(
                            colored(
                                "Failed to estimate pose for at least 2 expected markers.",
                                "red",
                            )
                        )
                    return self.interpolator.get_smoothed_state(), 0.0

                tvec1, tvec2 = tvecs[0][0], tvecs[1][0]
                # Update corners and ids for debug visualization
                corners = valid_corners
                ids = np.array(valid_ids).reshape(-1, 1)
            except Exception as e:
                if debug:
                    print(colored(f"Error in pose estimation: {e}", "red"))
                return self.interpolator.get_smoothed_state(), 0.0

            # Distance calculation
            try:
                real_distance = (
                    np.linalg.norm(tvec1 - tvec2)
                    - self.interpolator.gripper_hardware.gripper_tag_offset
                )

                # Calculate gripper state using hardware configuration
                gripper_state = self.interpolator.gripper_hardware.get_gripper_action(
                    real_distance
                )
                gripper_state = np.clip(gripper_state, 0.0, 1.0)

                # Calculate confidence based on marker detection quality
                confidence = self._calculate_detection_confidence(
                    corners, real_distance
                )

            except Exception as e:
                if debug:
                    print(colored(f"Error in distance calculation: {e}", "red"))
                return self.interpolator.get_smoothed_state(), 0.0

            # Update interpolator
            smoothed_state = self.interpolator.update(
                gripper_state, timestamp, confidence
            )

            if debug:
                self._debug_visualization(
                    image,
                    corners,
                    ids,
                    rvecs,
                    tvecs,
                    real_distance,
                    gripper_state,
                    smoothed_state,
                )

            return smoothed_state, confidence

        except Exception as e:
            if debug:
                print(colored(f"Unexpected error in gripper detection: {e}", "red"))
            return self.interpolator.get_smoothed_state(), 0.0

    def _calculate_detection_confidence(self, corners: list, distance: float) -> float:
        """Calculate detection confidence based on marker quality and distance."""
        # Base confidence from marker corner quality
        corner_qualities = []
        for corner in corners[:2]:  # First two markers
            # Calculate corner sharpness/quality
            corner_array = corner[0].astype(np.int32)
            # Simple quality metric based on corner area consistency
            area = cv2.contourArea(corner_array)
            perimeter = cv2.arcLength(corner_array, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                corner_qualities.append(circularity)

        base_confidence = np.mean(corner_qualities) if corner_qualities else 0.0

        # Distance-based confidence (closer is better, but not too close)
        distance_confidence = 1.0
        if distance < 50:  # Too close
            distance_confidence = 0.5
        elif distance > 200:  # Too far
            distance_confidence = 0.7

        return min(base_confidence * distance_confidence, 1.0)

    def _debug_visualization(
        self,
        image: np.ndarray,
        corners: list,
        ids: list,
        rvecs: list,
        tvecs: list,
        distance: float,
        raw_state: float,
        smoothed_state: float,
    ):
        """Debug visualization of gripper detection."""
        K, D = self._get_camera_params(image.shape)

        vis = image.copy()
        cv2.aruco.drawDetectedMarkers(vis, corners, ids)

        for i in range(min(2, len(corners))):
            cv2.drawFrameAxes(vis, K, D, rvecs[i], tvecs[i], self.config.tag_size * 0.5)

        center1 = tuple(np.mean(corners[0][0], axis=0).astype(int))
        center2 = tuple(np.mean(corners[1][0], axis=0).astype(int))
        cv2.line(vis, center1, center2, (0, 255, 0), 2)
        cv2.putText(
            vis,
            f"{distance:.1f} mm",
            (center1[0] + 200, center1[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )

        # Add gripper state information to the image
        cv2.putText(
            vis,
            f"Raw State: {raw_state:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            vis,
            f"Smoothed State: {smoothed_state:.2f}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        print(colored(f"Detected gripper distance: {distance:.1f} mm", "green"))
        print(colored(f"Raw gripper state: {raw_state:.2f}", "cyan"))
        print(colored(f"Smoothed gripper state: {smoothed_state:.2f}", "cyan"))

        # Real-time display using OpenCV
        cv2.imshow("Gripper Detection Debug", vis)
        cv2.waitKey(1)  # Non-blocking wait for 1ms

    def close_debug_windows(self):
        """Close all debug windows."""
        cv2.destroyAllWindows()


# Convenience functions for backward compatibility
def detect_gripper_with_quest_umi(
    image: np.ndarray,
    quest_umi: QuestUmiLeft | QuestUmiRight,
    if_debug: bool = False,
    interpolator: Optional[RealTimeGripperInterpolator] = None,
) -> float:
    """
    Detect gripper using QuestUmi configuration.

    Args:
        image: Input image
        quest_umi: QuestUmi instance (left or right)
        if_debug: Debug mode
        interpolator: Interpolator instance

    Returns:
        float: Gripper state [0, 1]
    """
    # Create detector from QuestUmi
    detector = GripperDetector.from_quest_umi(quest_umi)

    # Use provided interpolator if available
    if interpolator is not None:
        detector.interpolator = interpolator

    # Detect gripper
    gripper_state, _ = detector.detect_gripper(image, debug=if_debug)

    return gripper_state


if __name__ == "__main__":
    # Example usage
    # fast mode
    config = GripperDetectionConfig(
        debug_mode=True, max_change_rate=20, interpolation_window=0.01
    )

    # smooth mode
    # config = GripperDetectionConfig(
    #     debug_mode=True,
    #     )

    detector = GripperDetector.from_quest_umi(QuestUmiLeft(), config)
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Press 'q' to quit, 'd' to toggle debug mode")
    debug_mode = True
    # Check if camera is opened successfully
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera. Exiting...")
            break

        gripper_state, confidence = detector.detect_gripper(frame, debug=debug_mode)
        print(f"Gripper state: {gripper_state:.3f}, confidence: {confidence:.3f}")

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("d"):
            debug_mode = not debug_mode
            print(f"Debug mode: {'ON' if debug_mode else 'OFF'}")

    cap.release()
    detector.close_debug_windows()

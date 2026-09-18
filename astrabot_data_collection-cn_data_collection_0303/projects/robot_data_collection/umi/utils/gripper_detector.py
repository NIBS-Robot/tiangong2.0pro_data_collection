"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 18:26:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-03 00:36:30
FilePath: /rndcode/projects/robot_data_collection/umi/utils/gripper_detector.py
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
from robot_data_collection.umi.common.cv_utils import image_check
from robot_data_collection.umi.hardware import (
    BaseCamera,
    BaseArucoTag,
    # BaseGripper,
    # UmiGripper,
    QuestUmi,
    QuestUmiLeft,
    QuestUmiRight,
)


@dataclass
class GripperDetectionConfig:
    """Configuration for gripper detection."""

    debug_mode: bool = False
    enable_performance_monitoring: bool = False

    tag_size: float = 16.0
    buffer_size: int = 30
    max_change_rate: float = 50.0
    default_gripper_state: float = 0.0
    interpolation_window: float = 0.01
    confidence_threshold: float = 0.01  # Variance threshold for confidence


class RealTimeGripperInterpolator:
    """
    Optimized real-time interpolator for gripper state with hardware integration.

    Note: gripper_state represents absolute gripper width in millimeters (mm).
    """

    def __init__(
        self,
        config: GripperDetectionConfig,
        quest_umi: Optional[QuestUmi] = None,
    ):
        """
        Initialize the gripper interpolator with hardware configuration.

        Args:
            config: Detection configuration
            quest_umi: QuestUmi instance (uses default if None)
        """
        self.config = config
        self.quest_umi = quest_umi

        # State buffers with pre-allocated memory for better performance
        self.gripper_buffer = deque(maxlen=config.buffer_size)
        self.timestamp_buffer = deque(maxlen=config.buffer_size)
        self.confidence_buffer = deque(maxlen=config.buffer_size)

        # Current state (gripper width in mm)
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
            new_gripper_state: New detected gripper width in mm
            timestamp: Current timestamp (uses time.time() if None)
            confidence: Detection confidence [0, 1]

        Returns:
            float: Interpolated gripper width in mm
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
        """Get the current smoothed gripper width in mm."""
        with self.lock:
            return self.current_gripper_state

    def get_gripper_width(self) -> float:
        """Get the current gripper width in mm (alias for get_smoothed_state)."""
        return self.get_smoothed_state()

    def get_gripper_action(self) -> float:
        """Get the current gripper action [0, 1] (requires quest_umi)."""
        if self.quest_umi is None:
            raise ValueError("quest_umi is required to convert width to action")
        with self.lock:
            return self.quest_umi.get_gripper_action(self.current_gripper_state)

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
        quest_umi: Optional[QuestUmi] = None,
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
        self.interpolator = RealTimeGripperInterpolator(config, quest_umi)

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
        quest_umi: QuestUmi,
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
            quest_umi=quest_umi,
        )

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
            Tuple[float, float]: (gripper_width_mm, confidence)
            - gripper_width_mm: Smoothed gripper width in millimeters
            - confidence: Detection confidence [0, 1]
        """
        debug = debug if debug is not None else self.config.debug_mode

        try:
            # Get camera parameters
            K, D = self._get_camera_params(image.shape)

            # ArUco detection
            corners, ids, _ = self.detector.detectMarkers(image)
            if ids is None or len(ids) == 0:
                self._log_detection_error("No ArUco markers detected.", debug)
                return self._return_fallback_state()

            # Get and validate expected tag IDs
            expected_tag_ids = self._get_expected_tag_ids()
            if expected_tag_ids is None:
                self._log_detection_error(
                    "GripperDetector requires both left_tag and right_tag to be configured.",
                    debug,
                )
                return self._return_fallback_state()

            # Filter markers to expected tags
            filtered_corners, filtered_ids = self._filter_markers(
                corners, ids, expected_tag_ids
            )

            if len(filtered_ids) < 2:
                detected_ids = ids.flatten().tolist()
                self._log_detection_error(
                    f"Less than two expected ArUco markers detected. "
                    f"Expected: {expected_tag_ids}, Detected: {detected_ids}",
                    debug,
                )
                return self._return_fallback_state()

            # Estimate marker poses
            try:
                rvecs, tvecs, valid_corners, valid_ids = self._estimate_marker_poses(
                    filtered_corners, filtered_ids, K, D
                )

                if len(tvecs) < 2:
                    self._log_detection_error(
                        "Failed to estimate pose for at least 2 expected markers.",
                        debug,
                    )
                    return self._return_fallback_state()

            except Exception as e:
                self._log_detection_error(f"Error in pose estimation: {e}", debug)
                return self._return_fallback_state()

            # Calculate gripper width from marker distance
            try:
                gripper_width, tag_distance = self._calculate_gripper_state_from_poses(
                    tvecs
                )
                confidence = self._calculate_detection_confidence(
                    valid_corners, tag_distance
                )

            except Exception as e:
                self._log_detection_error(f"Error in distance calculation: {e}", debug)
                return self._return_fallback_state()

            # Update interpolator and return smoothed width
            smoothed_width = self.interpolator.update(
                gripper_width, timestamp, confidence
            )

            if debug:
                self._debug_visualization(
                    image,
                    valid_corners,
                    np.array(valid_ids).reshape(-1, 1),
                    rvecs,
                    tvecs,
                    tag_distance,
                    gripper_width,
                    smoothed_width,
                )

            return smoothed_width, confidence

        except Exception as e:
            self._log_detection_error(
                f"Unexpected error in gripper detection: {e}", debug
            )
            return self._return_fallback_state()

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

    def _get_expected_tag_ids(self) -> Optional[list[int]]:
        """
        Get list of expected tag IDs.

        Returns:
            List of expected tag IDs, or None if not properly configured
        """
        expected_tag_ids = []
        if self.left_tag is not None:
            expected_tag_ids.append(self.left_tag.tag_id)
        if self.right_tag is not None:
            expected_tag_ids.append(self.right_tag.tag_id)

        return expected_tag_ids if len(expected_tag_ids) == 2 else None

    def _filter_markers(
        self, corners: list, ids: np.ndarray, expected_tag_ids: list[int]
    ) -> Tuple[list, list]:
        """
        Filter detected markers to only include expected tags.

        Args:
            corners: All detected marker corners
            ids: All detected marker IDs
            expected_tag_ids: List of expected tag IDs

        Returns:
            Tuple of (filtered_corners, filtered_ids)
        """
        filtered_corners = []
        filtered_ids = []
        for i, marker_id in enumerate(ids.flatten()):
            if marker_id in expected_tag_ids:
                filtered_corners.append(corners[i])
                filtered_ids.append(marker_id)
        return filtered_corners, filtered_ids

    def _get_marker_object_points(self) -> np.ndarray:
        """Get 3D object points for ArUco marker (cached)."""
        if not hasattr(self, "_marker_object_points"):
            half_size = self.config.tag_size / 2
            self._marker_object_points = np.array(
                [
                    [-half_size, half_size, 0],
                    [half_size, half_size, 0],
                    [half_size, -half_size, 0],
                    [-half_size, -half_size, 0],
                ],
                dtype=np.float32,
            )
        return self._marker_object_points

    def _estimate_marker_poses(
        self,
        corners: list,
        marker_ids: list,
        camera_matrix: np.ndarray,
        distortion_coeffs: np.ndarray,
    ) -> Tuple[list, list, list, list]:
        """
        Estimate 3D poses for detected markers.

        Args:
            corners: Marker corners in image
            marker_ids: Marker IDs
            camera_matrix: Camera intrinsic matrix
            distortion_coeffs: Distortion coefficients

        Returns:
            Tuple of (rvecs, tvecs, valid_corners, valid_ids)
        """
        rvecs, tvecs = [], []
        valid_corners = []
        valid_ids = []

        object_points = self._get_marker_object_points()

        for corner, marker_id in zip(corners[:2], marker_ids[:2]):
            success, rvec, tvec = cv2.solvePnP(
                object_points, corner[0], camera_matrix, distortion_coeffs
            )
            if success:
                rvecs.append(rvec)
                tvecs.append(tvec)
                valid_corners.append(corner)
                valid_ids.append(marker_id)

        return rvecs, tvecs, valid_corners, valid_ids

    def _calculate_gripper_state_from_poses(self, tvecs: list) -> Tuple[float, float]:
        """
        Calculate gripper state from marker poses.

        Args:
            tvecs: Translation vectors of the two markers

        Returns:
            Tuple of (gripper_width_mm, tag_distance_mm)
            - gripper_width_mm: Actual gripper width in mm
            - tag_distance_mm: Raw distance between tags in mm
        """
        tvec1, tvec2 = tvecs[0][0], tvecs[1][0]
        tag_distance = np.linalg.norm(tvec1 - tvec2)

        # Calculate actual gripper width by subtracting tag offset
        gripper_tag_offset = self.interpolator.quest_umi.gripper.gripper_tag_offset
        gripper_width = tag_distance - gripper_tag_offset

        # Clip to valid range (0 to max gripper width)
        min_width = self.interpolator.quest_umi.gripper.gripper_width_min
        max_width = self.interpolator.quest_umi.gripper.gripper_width_max
        gripper_width = np.clip(gripper_width, min_width, max_width)

        return gripper_width, tag_distance

    def _log_detection_error(self, message: str, debug: bool):
        """Log detection error if debug mode is enabled."""
        if debug:
            print(colored(message, "red"))

    def _return_fallback_state(self) -> Tuple[float, float]:
        """Return current smoothed state with zero confidence."""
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
        tag_distance: float,
        raw_width: float,
        smoothed_width: float,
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
            f"Tag Dist: {tag_distance:.1f} mm",
            (center1[0] + 200, center1[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )

        # Add gripper width information to the image
        cv2.putText(
            vis,
            f"Raw Width: {raw_width:.1f} mm",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            vis,
            f"Smoothed Width: {smoothed_width:.1f} mm",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        print(colored(f"Tag distance: {tag_distance:.1f} mm", "green"))
        print(colored(f"Raw gripper width: {raw_width:.1f} mm", "cyan"))
        print(colored(f"Smoothed gripper width: {smoothed_width:.1f} mm", "cyan"))

        # Real-time display using OpenCV
        cv2.imshow("Gripper Detection Debug", vis)
        cv2.waitKey(1)  # Non-blocking wait for 1ms

    def close_debug_windows(self):
        """Close all debug windows."""
        cv2.destroyAllWindows()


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

        gripper_width, confidence = detector.detect_gripper(frame, debug=debug_mode)
        print(f"Gripper width: {gripper_width:.1f} mm, confidence: {confidence:.3f}")

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("d"):
            debug_mode = not debug_mode
            print(f"Debug mode: {'ON' if debug_mode else 'OFF'}")

    cap.release()
    detector.close_debug_windows()

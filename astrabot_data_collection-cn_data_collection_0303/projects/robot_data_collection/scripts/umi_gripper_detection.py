"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 18:26:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-13 15:34:35
FilePath: /rndcode/projects/robot_data_collection/scripts/umi_gripper_detection.py
Description:
"""

import numpy as np
import pyarrow as pa
from functools import wraps
import cv2
import time
import yaml
from termcolor import colored
import matplotlib.pyplot as plt
import timeit
from collections import deque
import threading


class RealTimeGripperInterpolator:
    """
    Real-time interpolator for gripper state to smooth transitions and prevent sudden changes.
    """

    def __init__(
        self,
        buffer_size: int = 10,
        max_change_rate: float = 0.1,
        default_gripper_state: float = 0.0,
        interpolation_window: float = 0.5,
        enable_performance_monitoring: bool = False,
    ):
        """
        Initialize the gripper interpolator.

        Args:
            buffer_size: Number of recent gripper states to keep in buffer
            max_change_rate: Maximum allowed change per second
            default_gripper_state: Default state when no valid detection
            interpolation_window: Time window for interpolation in seconds
        """
        self.buffer_size = buffer_size
        self.max_change_rate = max_change_rate
        self.default_gripper_state = default_gripper_state
        self.interpolation_window = interpolation_window

        # State buffers
        self.gripper_buffer = deque(maxlen=buffer_size)
        self.timestamp_buffer = deque(maxlen=buffer_size)

        # Current state
        self.current_gripper_state = default_gripper_state
        self.last_update_time = time.time()

        # Thread safety
        self.lock = threading.Lock()

        # Performance monitoring for 60Hz
        self.enable_performance_monitoring = enable_performance_monitoring
        self.update_count = 0
        self.last_performance_log = time.time()

    def update(self, new_gripper_state: float, timestamp: float = None) -> float:
        """
        Update the interpolator with a new gripper state.
        Optimized for 60Hz frame rate.

        Args:
            new_gripper_state: New detected gripper state
            timestamp: Current timestamp (uses time.time() if None)

        Returns:
            float: Interpolated gripper state
        """
        if timestamp is None:
            timestamp = time.time()

        with self.lock:
            # Add to buffer
            self.gripper_buffer.append(new_gripper_state)
            self.timestamp_buffer.append(timestamp)

            # Check if we have enough data for interpolation
            if len(self.gripper_buffer) < 2:
                self.current_gripper_state = new_gripper_state
                self.last_update_time = timestamp
                return self.current_gripper_state

            # Calculate time since last update (should be ~16.67ms for 60Hz)
            dt = timestamp - self.last_update_time
            if dt <= 0:
                return self.current_gripper_state

            # Rate limiting for 60Hz (allow faster changes)
            max_change = self.max_change_rate * dt
            state_change = new_gripper_state - self.current_gripper_state

            if abs(state_change) > max_change:
                # Apply rate limiting
                if state_change > 0:
                    new_gripper_state = self.current_gripper_state + max_change
                else:
                    new_gripper_state = self.current_gripper_state - max_change

            # Enhanced interpolation for 60Hz
            if len(self.gripper_buffer) >= 6:  # At least 100ms of data at 60Hz
                # Use exponential weighted average with more recent bias
                weights = np.exp(
                    -np.arange(len(self.gripper_buffer)) * 0.3
                )  # Faster decay for 60Hz
                weights = weights / np.sum(weights)
                interpolated_state = np.average(
                    list(self.gripper_buffer), weights=weights
                )

                # Adaptive smoothing based on detection confidence
                # If recent values are stable, use more smoothing
                recent_values = list(self.gripper_buffer)[-6:]  # Last 100ms
                variance = np.var(recent_values)

                if variance < 0.01:  # Low variance, high confidence
                    alpha = min(0.3, dt / self.interpolation_window)  # More smoothing
                else:  # High variance, low confidence
                    alpha = min(0.8, dt / self.interpolation_window)  # Less smoothing

                self.current_gripper_state = (
                    1 - alpha
                ) * self.current_gripper_state + alpha * interpolated_state
            else:
                # Simple smoothing for initial frames
                alpha = min(0.5, dt / self.interpolation_window)
                self.current_gripper_state = (
                    1 - alpha
                ) * self.current_gripper_state + alpha * new_gripper_state

            self.last_update_time = timestamp

            # Performance monitoring for 60Hz
            if self.enable_performance_monitoring:
                self.update_count += 1
                current_time = time.time()
                if (
                    current_time - self.last_performance_log >= 5.0
                ):  # Log every 5 seconds
                    fps = self.update_count / (current_time - self.last_performance_log)
                    print(
                        f"[GripperInterpolator] Performance: {fps:.1f} FPS, Buffer: {len(self.gripper_buffer)}"
                    )
                    self.update_count = 0
                    self.last_performance_log = current_time

            return self.current_gripper_state

    def get_smoothed_state(self) -> float:
        """
        Get the current smoothed gripper state.

        Returns:
            float: Current interpolated gripper state
        """
        with self.lock:
            return self.current_gripper_state

    def reset(self, gripper_state: float = None):
        """
        Reset the interpolator to a specific state.

        Args:
            gripper_state: State to reset to (uses default if None)
        """
        with self.lock:
            if gripper_state is None:
                gripper_state = self.default_gripper_state

            self.gripper_buffer.clear()
            self.timestamp_buffer.clear()
            self.current_gripper_state = gripper_state
            self.last_update_time = time.time()


# Global interpolator instance optimized for 60Hz frame rate
_gripper_interpolator = RealTimeGripperInterpolator(
    buffer_size=30,  # Keep more samples for 60Hz (0.5 seconds of data)
    max_change_rate=2.0,  # Allow faster changes for 60Hz
    default_gripper_state=0.0,
    interpolation_window=0.1,  # Shorter window for faster response at 60Hz
    enable_performance_monitoring=True,  # Monitor performance at 60Hz
)


def image_check(shape: tuple):
    def decorator(func):
        @wraps(func)
        def wrapper(image: np.ndarray | pa.Array, *args, **kwargs):
            # Convert pyarrow.Array to numpy
            if isinstance(image, pa.Array):
                image = image.to_numpy()

            # Ensure it's a numpy array
            if not isinstance(image, np.ndarray):
                raise TypeError("Image must be a NumPy array or PyArrow Array.")

            # Attempt reshape if flat with known channel count
            if image.ndim == 1 and shape[-1] == 3:
                if image.size % 3 != 0:
                    raise ValueError("Flat image array size is not divisible by 3.")
                image = image.reshape((-1, 3))

            # Validate shape ends with desired channel dimension
            if image.shape[-1] != shape[-1]:
                raise ValueError(
                    f"Image must end with shape[-1]={shape[-1]}, got {image.shape}"
                )

            return func(image, *args, **kwargs)

        return wrapper

    return decorator


@image_check(shape=(..., 3))
def detect_gripper_from_image(
    image: np.ndarray,
    camera_info: dict,
    marker_length: float = 16.0,
    umi_min_width: float = 45.0,
    umi_max_width: float = 130.0,
    # wsg_min_width: float = 45.0,
    # wsg_max_width: float = 145.0,
    if_debug: bool = False,
    use_interpolation: bool = True,
    interpolator: RealTimeGripperInterpolator = None,
) -> float:
    """
    Detect the gripper from the image using ArUco markers with real-time interpolation.

    Args:
        image (np.ndarray): The input image.
        camera_info (dict): Camera intrinsics with 'camera_matrix' and 'distortion_coefficients'.
        marker_length (float): Physical size of ArUco marker (in mm).
        umi_max_width (float): Maximum width of UMI gripper (in mm).
        wsg_max_width (float): Maximum width of WSG gripper (in mm).
        if_debug (bool): Whether to visualize marker detection and distance.
        use_interpolation (bool): Whether to use real-time interpolation for smooth transitions.
        interpolator (RealTimeGripperInterpolator): Custom interpolator instance. If None and use_interpolation is True, uses global interpolator.

    Returns:
        float: Gripper state in [0, 1] based on real-world distance between two markers.
    """

    # Intrinsics
    K = np.array(camera_info["camera_matrix"]).reshape(3, 3)
    D = np.array(camera_info["distortion_coefficients"])

    # Undistort image
    h, w = image.shape[:2]
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 1, (w, h))
    # undistorted = cv2.undistort(image, K, D, None, new_K)

    # ArUco detection
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    corners, ids, _ = detector.detectMarkers(image)

    if ids is None or len(ids) < 2:
        print(colored("Less than two ArUco markers detected.", "red"))
        if use_interpolation:
            # Use interpolated state when detection fails
            if interpolator is not None:
                return interpolator.get_smoothed_state()
            else:
                return _gripper_interpolator.get_smoothed_state()
        return 0.0

    # Pose estimation
    try:
        # Use solvePnP for pose estimation (OpenCV 4.7+ replacement)
        rvecs, tvecs = [], []
        for corner in corners:
            # Define 3D object points for the marker (assuming marker is on XY plane at Z=0)
            object_points = np.array([
                [-marker_length/2, marker_length/2, 0],
                [marker_length/2, marker_length/2, 0],
                [marker_length/2, -marker_length/2, 0],
                [-marker_length/2, -marker_length/2, 0]
            ], dtype=np.float32)
            
            # Solve PnP to get pose
            success, rvec, tvec = cv2.solvePnP(object_points, corner[0], K, D)
            if success:
                rvecs.append(rvec)
                tvecs.append(tvec)
        
        # Convert to numpy arrays for compatibility
        rvecs = np.array(rvecs) if rvecs else np.array([])
        tvecs = np.array(tvecs) if tvecs else np.array([])
        if len(tvecs) < 2:
            print(colored("Failed to estimate pose for at least 2 markers.", "red"))
            if use_interpolation:
                if interpolator is not None:
                    return interpolator.get_smoothed_state()
                else:
                    return _gripper_interpolator.get_smoothed_state()
            return 0.0
        tvec1, tvec2 = tvecs[0][0], tvecs[1][0]
    except Exception as e:
        print(colored(f"Error in pose estimation: {e}", "red"))
        if use_interpolation:
            if interpolator is not None:
                return interpolator.get_smoothed_state()
            else:
                return _gripper_interpolator.get_smoothed_state()
        return 0.0

    # Distance calculation
    try:
        real_distance = np.linalg.norm(tvec1 - tvec2)
        gripper_state = np.clip(
            (umi_max_width - real_distance) / (umi_max_width - umi_min_width), 0.0, 1.0
        )
    except Exception as e:
        print(colored(f"Error in distance calculation: {e}", "red"))
        if use_interpolation:
            if interpolator is not None:
                return interpolator.get_smoothed_state()
            else:
                return _gripper_interpolator.get_smoothed_state()
        return 0.0

    # Apply real-time interpolation if enabled
    if use_interpolation:
        if interpolator is not None:
            gripper_state = interpolator.update(gripper_state)
        else:
            gripper_state = _gripper_interpolator.update(gripper_state)

    if if_debug:
        # Calculate the transformation matrix from tag to camera
        rvec1, rvec2 = rvecs[0][0], rvecs[1][0]
        R_tag_to_camera1, _ = cv2.Rodrigues(rvec1)
        T_tag_to_camera1 = np.eye(4)
        T_tag_to_camera1[:3, :3] = R_tag_to_camera1
        T_tag_to_camera1[:3, 3] = tvec1.flatten()
        print(f"T_tag_to_camera1: {T_tag_to_camera1}")
        R_tag_to_camera2, _ = cv2.Rodrigues(rvec2)
        T_tag_to_camera2 = np.eye(4)
        T_tag_to_camera2[:3, :3] = R_tag_to_camera2
        T_tag_to_camera2[:3, 3] = tvec2.flatten()
        print(f"T_tag_to_camera2: {T_tag_to_camera2}")

        # Calculate distance from each tag to camera
        distance_tag1_to_camera = np.linalg.norm(tvec1)
        distance_tag2_to_camera = np.linalg.norm(tvec2)
        print(f"Distance tag1 to camera: {distance_tag1_to_camera:.2f} mm")
        print(f"Distance tag2 to camera: {distance_tag2_to_camera:.2f} mm")

        vis = image.copy()
        cv2.aruco.drawDetectedMarkers(vis, corners, ids)

        for i in range(min(2, len(corners))):
            cv2.drawFrameAxes(vis, K, D, rvecs[i], tvecs[i], marker_length * 0.5)

        center1 = tuple(np.mean(corners[0][0], axis=0).astype(int))
        center2 = tuple(np.mean(corners[1][0], axis=0).astype(int))
        cv2.line(vis, center1, center2, (0, 255, 0), 2)
        cv2.putText(
            vis,
            f"{real_distance:.1f} mm",
            (center1[0] + 200, center1[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )

        print(colored(f"Detected gripper distance: {real_distance:.1f} mm", "green"))
        print(colored(f"Normalized gripper state: {gripper_state:.2f}", "cyan"))

        # Show using matplotlib (non-blocking)
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        plt.imshow(vis_rgb)
        plt.title(f"Gripper State: {gripper_state:.2f}")
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    return float(gripper_state)


def reset_gripper_interpolator(gripper_state: float = None):
    """
    Reset the global gripper interpolator.

    Args:
        gripper_state: State to reset to (uses default if None)
    """
    global _gripper_interpolator
    _gripper_interpolator.reset(gripper_state)


def create_gripper_interpolator(
    buffer_size: int = 30,
    max_change_rate: float = 2.0,
    default_gripper_state: float = 0.0,
    interpolation_window: float = 0.1,
    enable_performance_monitoring: bool = False,
) -> RealTimeGripperInterpolator:
    """
    Create a new gripper interpolator instance for independent gripper detection.

    Args:
        buffer_size: Number of recent gripper states to keep in buffer (default optimized for 60Hz)
        max_change_rate: Maximum allowed change per second (default optimized for 60Hz)
        default_gripper_state: Default state when no valid detection
        interpolation_window: Time window for interpolation in seconds (default optimized for 60Hz)
        enable_performance_monitoring: Whether to enable performance monitoring

    Returns:
        RealTimeGripperInterpolator: New interpolator instance
    """
    return RealTimeGripperInterpolator(
        buffer_size=buffer_size,
        max_change_rate=max_change_rate,
        default_gripper_state=default_gripper_state,
        interpolation_window=interpolation_window,
        enable_performance_monitoring=enable_performance_monitoring,
    )


def test_detect_gripper_from_image():
    image = cv2.imread(
        "/home/house1/junhao/rndcode/projects/robot_data_collection/scripts/test2.png"
    )
    camera_info = yaml.load(
        open(
            "/home/house1/junhao/rndcode/projects/robot_data_collection/config/umi/camera_right_info.yaml"
        ),
        Loader=yaml.SafeLoader,
    )
    image = np.array(image)
    detect_gripper_from_image(image, camera_info, if_debug=True)


def test_detect_gripper_from_image_with_interpolation():
    image = cv2.imread(
        "/home/house1/junhao/rndcode/projects/robot_data_collection/scripts/test2.png"
    )
    camera_info = yaml.load(
        open(
            "/home/house1/junhao/rndcode/projects/robot_data_collection/config/umi/camera_info.yaml"
        ),
        Loader=yaml.SafeLoader,
    )
    image = np.array(image)
    detect_gripper_from_image(image, camera_info, if_debug=True, use_interpolation=True)


def test_multiple_interpolators():
    """Test that multiple interpolator instances work independently."""
    # Create two separate interpolator instances
    interpolator_left = create_gripper_interpolator(enable_performance_monitoring=False)
    interpolator_right = create_gripper_interpolator(
        enable_performance_monitoring=False
    )

    # Test that they maintain independent states
    left_state = interpolator_left.update(0.8)
    right_state = interpolator_right.update(0.2)

    print(f"Left interpolator state: {left_state:.3f}")
    print(f"Right interpolator state: {right_state:.3f}")

    # Update them with different values
    left_state = interpolator_left.update(0.9)
    right_state = interpolator_right.update(0.1)

    print(f"Left interpolator state after update: {left_state:.3f}")
    print(f"Right interpolator state after update: {right_state:.3f}")

    # Verify they are different
    assert abs(left_state - right_state) > 0.1, (
        "Interpolators should maintain independent states"
    )
    print("✓ Multiple interpolator instances work independently!")


if __name__ == "__main__":
    # 60fps takes 0.047 seconds at house1
    duration = timeit.timeit(
        test_detect_gripper_from_image_with_interpolation, number=10
    )
    print(f"Average time per call: {duration / 10:.6f} seconds")

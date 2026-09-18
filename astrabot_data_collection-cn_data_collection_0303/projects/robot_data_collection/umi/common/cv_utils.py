import numpy as np
import cv2
import time
from functools import wraps
from dataclasses import dataclass, field
import logging
import pyarrow as pa
import draccus
from robot_data_collection.umi.hardware.quest_umi import QuestUmi
from robot_common.utils.utils_fn import init_logging


@dataclass
class QuestUmiSetupConfig:
    """Configuration for calibration process."""

    camera_id: int = 1  # Camera device ID
    image_shape: tuple[int, int] = (640, 480)  # Target resolution
    chessboard_size: tuple[int, int] = (10, 7)  # Inner corners
    square_size: float = 22.0  # Square size in mm
    show_corners: bool = True  # Display detected corners
    max_images: int = 20  # Max calibration images
    log_level: str = "INFO"  # Logging level
    quest_umi: QuestUmi = field(default_factory=QuestUmi)

    def __post_init__(self):
        init_logging(self.log_level)
        self.logger = logging.getLogger(__name__)

    def validate(self) -> None:
        """Validate configuration parameters."""
        if self.chessboard_size[0] <= 0 or self.chessboard_size[1] <= 0:
            raise ValueError("Chessboard size must be positive integers")
        if self.square_size <= 0:
            raise ValueError("Square size must be positive")
        if self.max_images <= 0:
            raise ValueError("Max images must be positive")
        if self.max_images < 5:
            self.logger.warning(
                "At least 5 images are recommended for reliable calibration"
            )


################################################################################
# Common utils
################################################################################
def image_check(shape: tuple[int, ...]):
    """Decorator to validate image shape and type."""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Handle both instance methods (self, image, ...) and functions (image, ...)
            if len(args) >= 2 and hasattr(args[0], "__dict__"):
                # Instance method: args[0] is self, args[1] is image
                self, image = args[0], args[1]
                remaining_args = args[2:]
            elif len(args) >= 1:
                # Function: args[0] is image
                image = args[0]
                remaining_args = args[1:]
            else:
                raise ValueError("No image argument provided")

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

            # Call the original function with the validated image
            if len(args) >= 2 and hasattr(args[0], "__dict__"):
                # Instance method
                return func(self, image, *remaining_args, **kwargs)
            else:
                # Function
                return func(image, *remaining_args, **kwargs)

        return wrapper

    return decorator


################################################################################
# Tag detection
################################################################################
@draccus.wrap()
def visual_tag_frame(cfg: QuestUmiSetupConfig):
    K = np.array(
        cfg.quest_umi.camera.camera_info_640_480["camera_matrix"], dtype=np.float32
    )
    D = np.array(
        cfg.quest_umi.camera.camera_info_640_480["distortion_coefficients"],
        dtype=np.float32,
    )

    # The physical size of the ArUco marker's side in meters
    # Measure your printed tag and update this value
    marker_length = cfg.quest_umi.tag_left.tag_size  # mm

    # Initialize ArUco dictionary and detector
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    # Initialize webcam
    cap = cv2.VideoCapture(cfg.camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.image_shape[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.image_shape[1])
    if not cap.isOpened():
        cfg.logger.error("Error: Could not open webcam.")
        exit()

    cfg.logger.info("Starting camera feed. Point the camera at an ArUco tag.")
    cfg.logger.info("Press 'q' to quit.")

    while True:
        # Read a frame from the camera
        ret, frame = cap.read()
        if not ret:
            break

        # Detect ArUco markers
        corners, ids, _ = detector.detectMarkers(frame)

        # If markers are detected, draw their axes
        if ids is not None:
            # Draw a box around the detected markers
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

            # Estimate pose for each marker using solvePnP (OpenCV 4.7+ replacement)
            rvecs, tvecs = [], []
            for corner in corners:
                # Define 3D object points for the marker (assuming marker is on XY plane at Z=0)
                object_points = np.array(
                    [
                        [-marker_length / 2, marker_length / 2, 0],
                        [marker_length / 2, marker_length / 2, 0],
                        [marker_length / 2, -marker_length / 2, 0],
                        [-marker_length / 2, -marker_length / 2, 0],
                    ],
                    dtype=np.float32,
                )

                # Solve PnP to get pose
                success, rvec, tvec = cv2.solvePnP(object_points, corner[0], K, D)
                if success:
                    rvecs.append(rvec)
                    tvecs.append(tvec)

            # Draw the coordinate axes for each marker
            for i in range(len(ids)):
                cv2.drawFrameAxes(frame, K, D, rvecs[i], tvecs[i], marker_length * 0.75)

        # Display the resulting frame
        cv2.imshow("ArUco Frame Visualization", frame)

        # Exit loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


@image_check(shape=(..., 3))
def detect_tags_and_estimate_poses(
    image: np.ndarray, K: np.ndarray, D: np.ndarray, marker_length: float = 16.0
):
    """
    Detect all ArUco Tags in the image and estimate their poses.
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    corners, ids, _ = detector.detectMarkers(image)

    if ids is None:
        return None, None, None, None

    # Use solvePnP for pose estimation (OpenCV 4.7+ replacement for estimatePoseSingleMarkers)
    rvecs, tvecs = [], []
    for corner in corners:
        # Define 3D object points for the marker (assuming marker is on XY plane at Z=0)
        object_points = np.array(
            [
                [-marker_length / 2, marker_length / 2, 0],
                [marker_length / 2, marker_length / 2, 0],
                [marker_length / 2, -marker_length / 2, 0],
                [-marker_length / 2, -marker_length / 2, 0],
            ],
            dtype=np.float32,
        )

        # Solve PnP to get pose
        success, rvec, tvec = cv2.solvePnP(object_points, corner[0], K, D)
        if success:
            rvecs.append(rvec)
            tvecs.append(tvec)

    # Convert to numpy arrays for compatibility with existing code
    rvecs = np.array(rvecs) if rvecs else None
    tvecs = np.array(tvecs) if tvecs else None
    return corners, ids, rvecs, tvecs


################################################################################
# Camera Calibration
################################################################################
@draccus.wrap()
def calibrate_camera(cfg: QuestUmiSetupConfig):
    """
    Two-stage camera calibration:
    1. Capture calibration images
    2. Perform calibration using chessboard pattern
    """
    # Display setup info
    cfg.logger.info("Two-stage Camera Calibration")
    cfg.logger.info(f"Chessboard inner corners: {cfg.chessboard_size}")
    cfg.logger.info(f"Chessboard square size: {cfg.square_size} mm")
    cfg.logger.info("Instructions:")
    cfg.logger.info(
        f"  - Press Enter to capture and save a frame for calibration ({cfg.max_images} required)."
    )
    cfg.logger.info("  - Press 'q' to quit early.")
    cfg.logger.info("-" * 30)

    # Initialize camera
    cap = cv2.VideoCapture(cfg.camera_id)
    if not cap.isOpened():
        cfg.logger.error("Could not open camera.")
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.image_shape[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.image_shape[1])

    # Capture loop variables
    images = []
    max_retries = 100
    retries = 0

    cfg.logger.info("Camera opened. Ready to capture frames.")

    # Main capture loop
    while len(images) < cfg.max_images and retries < max_retries:
        ret, img = cap.read()
        if not ret:
            cfg.logger.warning("Could not read frame from camera.")
            time.sleep(0.1)
            retries += 1
            continue

        retries = 0

        # Display camera feed
        h, w = img.shape[:2]
        scale_factor = 800 / w if w > 800 else 1.0
        display_img = cv2.resize(img, None, fx=scale_factor, fy=scale_factor)
        cv2.imshow("Camera Preview", display_img)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            cfg.logger.info("Quitting without calibration.")
            break
        elif key in [13, 10]:  # Enter key
            images.append(img.copy())
            cfg.logger.info(f"Captured frame {len(images)}/{cfg.max_images}")
            cv2.waitKey(200)

    cap.release()
    cv2.destroyAllWindows()

    if len(images) < 5:
        cfg.logger.error("Not enough images for calibration (need at least 5).")
        return None

    cfg.logger.info(f"\n{len(images)} images captured. Proceeding to calibration...")

    # Prepare 3D object points
    objp = np.zeros((cfg.chessboard_size[0] * cfg.chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[
        0 : cfg.chessboard_size[0], 0 : cfg.chessboard_size[1]
    ].T.reshape(-1, 2)
    objp = objp * cfg.square_size

    objpoints = []
    imgpoints = []
    image_size = None

    cfg.logger.info("\nDetecting chessboard corners in saved frames...")

    # Process each image
    for idx, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]

        # Detect corners
        found, corners = cv2.findChessboardCorners(
            gray,
            cfg.chessboard_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_FAST_CHECK
            + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )

        if found:
            objpoints.append(objp)
            # Refine corner positions
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(corners2)

            cfg.logger.info(f"  [Valid] Frame {idx + 1}: Corners found!")

            if cfg.show_corners:
                cv2.drawChessboardCorners(img, cfg.chessboard_size, corners2, found)
                h, w = img.shape[:2]
                scale_factor = 800 / w if w > 800 else 1.0
                display_img = cv2.resize(img, None, fx=scale_factor, fy=scale_factor)
                cv2.imshow("Detected Corners", display_img)
                cv2.waitKey(200)
        else:
            cfg.logger.warning(f"  [Invalid] Frame {idx + 1}: No corners detected.")

    if cfg.show_corners:
        cv2.destroyAllWindows()

    if len(objpoints) < 5:
        cfg.logger.error("Not enough valid images for calibration (less than 5).")
        return None

    # Perform calibration
    cfg.logger.info(f"\nCalibrating camera using {len(objpoints)} valid images...")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    if ret:
        # Display results
        cfg.logger.info("\nCalibration successful!")
        cfg.logger.info("=" * 50)
        cfg.logger.info("Camera Intrinsic Matrix:")
        cfg.logger.info(str(np.round(mtx, 4)))
        cfg.logger.info("\nDistortion Coefficients:")
        cfg.logger.info(str(np.round(dist, 4)))
        cfg.logger.info("=" * 50)

        # Calculate reprojection error
        mean_error = 0
        for i in range(len(objpoints)):
            imgpoints2, _ = cv2.projectPoints(
                objpoints[i], rvecs[i], tvecs[i], mtx, dist
            )
            error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            mean_error += error
        reprojection_error = mean_error / len(objpoints)
        cfg.logger.info(f"\nMean Reprojection Error: {reprojection_error:.4f} pixels")

        return {
            "camera_matrix": mtx.tolist(),
            "distortion_coefficients": dist.tolist(),
            "reprojection_error": reprojection_error,
        }
    else:
        cfg.logger.error(
            "Calibration failed. Please check the chessboard parameters and image quality."
        )
        return None

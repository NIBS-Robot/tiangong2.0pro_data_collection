import yaml
import numpy as np
import cv2
import click
import time
# from dataclasses import dataclass

# 1. calibrate intrinsic matrix of the camera {K_right_camera} / {D_right_camera}
# 2. detect the tag at right finger and get {T_tag_to_camera_frame}
# 3. measured the coodinates of the right finger tip at the tag frame {T_right_finger_tip_to_tag_frame}
# 4. output the transformation matrix {T_right_finger_tag_to_camera_frame}
# 5. plot finger tip at camera image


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
    
    # Convert to numpy arrays for compatibility with existing code
    rvecs = np.array(rvecs) if rvecs else None
    tvecs = np.array(tvecs) if tvecs else None
    return corners, ids, rvecs, tvecs


def run_realtime_detection(camera_info_path: str, camera_index: int = 0):
    # 1. Load camera parameters
    try:
        with open(camera_info_path) as f:
            camera_info = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Camera configuration file not found at {camera_info_path}")
        return

    K = np.array(camera_info["camera_matrix"]).reshape(3, 3)
    D = np.array(camera_info["distortion_coefficients"])
    marker_length = 16.0  # mm

    # --- Configuration section ---
    # Define which ID corresponds to which gripper. Please modify according to your physical Tags.
    TAG_TO_GRIPPER_ID = {
        0: "left",  # Assume ID 0 is left gripper
        1: "right",  # Assume ID 1 is right gripper
    }

    # Define 3D offset of each gripper tip relative to its corresponding Tag (x, y, z)
    TIP_OFFSETS_IN_TAG_FRAME = {
        "left": np.array([22.0, 114.0, -15.0], dtype=np.float32),
        "right": np.array([-22.0, 114.0, -15.0], dtype=np.float32),
    }

    # Define different display colors for different grippers (B, G, R)
    GRIPPER_COLORS = {
        "left": (0, 255, 0),  # Green
        "right": (255, 0, 0),  # Blue
    }
    # --- Configuration end ---

    # 2. Initialize camera
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: Unable to open camera {camera_index}")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Unable to receive frame, exiting...")
            break

        # 3. Detect all Tags and estimate poses
        corners, ids, rvecs, tvecs = detect_tags_and_estimate_poses(
            frame, K, D, marker_length
        )

        vis = frame.copy()
        tip_poses_in_camera = {}  # Store calculated tip pose matrices

        # 4. Process each detected Tag
        if ids is not None:
            for i in range(len(ids)):
                tag_id = ids[i][0]

                # Check if this Tag ID is one of our defined gripper Tags
                if tag_id in TAG_TO_GRIPPER_ID:
                    gripper_name = TAG_TO_GRIPPER_ID[tag_id]
                    p_tip_in_tag_frame = TIP_OFFSETS_IN_TAG_FRAME[gripper_name]
                    color = GRIPPER_COLORS[gripper_name]

                    rvec_tag = rvecs[i]
                    tvec_tag = tvecs[i]

                    # Visualize the Tag itself
                    cv2.aruco.drawDetectedMarkers(vis, corners[i : i + 1])
                    cv2.drawFrameAxes(
                        vis, K, D, rvec_tag, tvec_tag, marker_length * 0.75, 2
                    )

                    # --- Calculate and visualize corresponding gripper tip coordinate system ---
                    # a. Calculate 4x4 matrix from Tag to camera
                    R_tag_to_camera, _ = cv2.Rodrigues(rvec_tag)
                    T_tag_to_camera = np.eye(4)
                    T_tag_to_camera[:3, :3] = R_tag_to_camera
                    T_tag_to_camera[:3, 3] = tvec_tag.flatten()

                    # b. Calculate 4x4 matrix from gripper tip to Tag (pure translation)
                    T_tip_to_tag = np.eye(4)
                    T_tip_to_tag[:3, 3] = p_tip_in_tag_frame

                    # c. Calculate final gripper tip to camera 4x4 matrix
                    T_tip_to_camera = T_tag_to_camera @ T_tip_to_tag
                    tip_poses_in_camera[gripper_name] = T_tip_to_camera

                    # d. Extract rvec and tvec for drawing
                    R_tip = T_tip_to_camera[:3, :3]
                    tvec_tip = T_tip_to_camera[:3, 3]
                    rvec_tip, _ = cv2.Rodrigues(R_tip)

                    # e. Draw gripper tip coordinate system
                    cv2.drawFrameAxes(vis, K, D, rvec_tip, tvec_tip, 10.0, 3)

                    # f. Add text label
                    label_pos_2d, _ = cv2.projectPoints(
                        tvec_tip, np.zeros(3), np.zeros(3), K, D
                    )
                    label_pos_2d = tuple(label_pos_2d[0][0].astype(int))
                    cv2.putText(
                        vis,
                        f"{gripper_name.capitalize()} Tip",
                        (label_pos_2d[0] + 10, label_pos_2d[1]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

        # 5. Output calculated pose matrices to terminal
        print("\033[H\033[J", end="")
        print("--- Gripper Tip Poses in Camera Frame ---")
        if "left" in tip_poses_in_camera:
            print("\nLeft Tip Pose (T_left_tip_to_camera):")
            print(np.round(tip_poses_in_camera["left"], 2))
        else:
            print("\nLeft Tip Pose: Not Detected")

        if "right" in tip_poses_in_camera:
            print("\nRight Tip Pose (T_right_tip_to_camera):")
            print(np.round(tip_poses_in_camera["right"], 2))
        else:
            print("\nRight Tip Pose: Not Detected")
        print("\nPress 'q' in the camera window to quit.")

        # 6. Display result image
        cv2.imshow("Dual Gripper Tip Tracking", vis)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()


def visual_tag_frame():
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float32)
    D = np.zeros(5, dtype=np.float32)  # Assuming no distortion for this example

    # The physical size of the ArUco marker's side in meters
    # Measure your printed tag and update this value
    marker_length = 0.016  # 5 cm

    # --- 2. SCRIPT SETUP ---

    # Initialize ArUco dictionary and detector
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        exit()

    print("Starting camera feed. Point the camera at an ArUco tag.")
    print("Press 'q' to quit.")

    # --- 3. REAL-TIME DETECTION LOOP ---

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

            # Draw the coordinate axes for each marker
            for i in range(len(ids)):
                cv2.drawFrameAxes(frame, K, D, rvecs[i], tvecs[i], marker_length * 0.75)

        # Display the resulting frame
        cv2.imshow("ArUco Frame Visualization", frame)

        # Exit loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # --- 4. CLEANUP ---
    cap.release()
    cv2.destroyAllWindows()
    print("Script finished.")


@click.command()
@click.option(
    "--chessboard-size",
    nargs=2,
    type=int,
    default=(10, 7),
    metavar="<width> <height>",
    show_default=True,
    help="Number of inner corners per chessboard row and column",
)
@click.option(
    "--square-size",
    type=float,
    default=22,
    show_default=True,
    help="Chessboard square size in mm",
)
@click.option(
    "--show-corners/--no-show-corners",
    default=True,
    show_default=True,
    help="Show detected corners",
)
@click.option(
    "--max-images",
    type=int,
    default=20,
    show_default=True,
    help="Maximum number of images to capture",
)
def calibrate_camera(chessboard_size, square_size, show_corners, max_images):
    """
    Two-stage camera calibration:
    1. Take exactly #max_images images by pressing Enter to save each.
    2. Automatically proceed to calibration using these 15 images.
    """
    print("Two-stage Camera Calibration")
    print(f"Chessboard inner corners: {chessboard_size}")
    print(f"Chessboard square size: {square_size} mm")
    print("Instructions:")
    print(
        f"  - Press Enter to capture and save a frame for calibration ({max_images} required)."
    )
    print("  - Press 'q' to quit early.")
    print("-" * 30)

    images = []  # Saved images for calibration
    max_retries = 100
    retries = 0
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Optional: Check if the resolution was set correctly
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"Attempting to use resolution: {width}x{height}")

    print("Camera opened. Ready to capture frames.")
    while len(images) < max_images and retries < max_retries:
        ret, img = cap.read()
        if not ret:
            print("Warning: Could not read frame from camera.")
            time.sleep(0.1)
            retries += 1
            continue
        retries = 0
        h, w = img.shape[:2]
        scale_factor = 800 / w if w > 800 else 1.0
        display_img = cv2.resize(img, None, fx=scale_factor, fy=scale_factor)
        cv2.imshow("Camera Preview", display_img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("Quitting without calibration.")
            cap.release()
            cv2.destroyAllWindows()
            return
        elif key == 13 or key == 10:  # Enter key (cross-platform)
            images.append(img.copy())
            print(f"Captured frame {len(images)}/{max_images} for calibration.")
            # Give a short visual feedback
            cv2.waitKey(200)
    print(f"\n{max_images} images captured. Proceeding to calibration...")
    cap.release()
    cv2.destroyAllWindows()

    # Only now do detection and calibration
    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : chessboard_size[0], 0 : chessboard_size[1]].T.reshape(
        -1, 2
    )
    objp = objp * square_size
    objpoints = []  # 3D points in real world space
    imgpoints = []  # 2D points in image plane.
    image_size = None

    print("\nDetecting chessboard corners in saved frames...")
    for idx, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(
            gray,
            chessboard_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_FAST_CHECK
            + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if found:
            objpoints.append(objp)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(corners2)
            print(f"  [Valid] Frame {idx + 1}: Corners found!")
            if show_corners:
                cv2.drawChessboardCorners(img, chessboard_size, corners2, found)
                h, w = img.shape[:2]
                scale_factor = 800 / w if w > 800 else 1.0
                display_img = cv2.resize(img, None, fx=scale_factor, fy=scale_factor)
                cv2.imshow("Detected Corners", display_img)
                cv2.waitKey(200)
        else:
            print(f"  [Invalid] Frame {idx + 1}: No corners detected.")
    if show_corners:
        cv2.destroyAllWindows()

    if len(objpoints) < 5:
        print(
            "\nError: Not enough valid images for calibration (less than 5). Please provide more clear chessboard images."
        )
        return

    print(f"\nCalibrating camera using {len(objpoints)} valid images...")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    if ret:
        print("\nCalibration successful!")
        print("=" * 50)
        print("Camera Intrinsic Matrix:")
        print(np.round(mtx, 4))
        print("\nDistortion Coefficients:")
        print(np.round(dist, 4))
        print("=" * 50)
        mean_error = 0
        for i in range(len(objpoints)):
            imgpoints2, _ = cv2.projectPoints(
                objpoints[i], rvecs[i], tvecs[i], mtx, dist
            )
            error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            mean_error += error
        reprojection_error = mean_error / len(objpoints)
        print(f"\nMean Reprojection Error: {reprojection_error:.4f} pixels")
        print("(The closer this value is to 0, the more accurate the calibration)")
        data = {"camera_matrix": mtx.tolist(), "distortion_coefficients": dist.tolist()}
        with open("camera_info.yaml", "w") as f:
            yaml.dump(data, f, sort_keys=False)
        print(
            "\nCalibration results have been saved to 'camera_info.yaml' in OpenCV YAML format."
        )
    else:
        print(
            "\nCalibration failed. Please check the chessboard parameters and image quality."
        )


if __name__ == "__main__":
    camera_info_path = "camera_info.yaml"
    run_realtime_detection(camera_info_path=camera_info_path, camera_index=0)
    # visual_tag_frame()
    # calibrate_camera()

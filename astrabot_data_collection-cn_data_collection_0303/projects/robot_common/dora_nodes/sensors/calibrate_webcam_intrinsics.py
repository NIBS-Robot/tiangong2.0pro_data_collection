"""
Calibrate webcam intrinsics using checkerboard pattern.
This provides the fx, fy, cx, cy, and distortion coefficients needed for hand-eye calibration.

Supports both standard pinhole cameras and fisheye/wide-angle lenses.

Usage:
    # Standard camera
    python calibrate_webcam_intrinsics.py --camera /dev/video0 --width 640 --height 480

    # Fisheye camera
    python calibrate_webcam_intrinsics.py --camera /dev/video0 --fisheye --width 640 --height 480

Instructions:
    1. Print a checkerboard pattern (e.g., 9x6 inner corners, 25mm squares)
    2. Run this script
    3. Press SPACE to capture images (capture 15-20 images from different angles)
    4. Press 'q' when done to compute calibration
"""

import cv2
import numpy as np
import argparse
import json
import os
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate webcam intrinsics using checkerboard"
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="/dev/video0",
        help="Camera device path or ID",
    )
    parser.add_argument("--width", type=int, default=640, help="Image width")
    parser.add_argument("--height", type=int, default=480, help="Image height")
    parser.add_argument(
        "--checkerboard",
        type=str,
        default="9,6",
        help="Checkerboard inner corners (width,height)",
    )
    parser.add_argument(
        "--square_size",
        type=float,
        default=25.0,
        help="Checkerboard square size in mm",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="camera_intrinsics.json",
        help="Output JSON file",
    )
    parser.add_argument(
        "--fisheye",
        action="store_true",
        help="Use fisheye calibration model (for wide-angle/fisheye lenses)",
    )

    args = parser.parse_args()

    # Parse checkerboard size
    cb_width, cb_height = map(int, args.checkerboard.split(","))
    checkerboard_size = (cb_width, cb_height)

    # Camera ID handling
    camera_id = (
        args.camera
        if args.camera.startswith("/dev/")
        else int(args.camera)
    )

    # Initialize camera
    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {camera_id}")
        return

    print(f"Camera opened: {camera_id}")
    print(f"Resolution: {args.width}x{args.height}")
    print(f"Checkerboard: {cb_width}x{cb_height} inner corners")
    print(f"Square size: {args.square_size} mm")
    print(f"Calibration mode: {'FISHEYE' if args.fisheye else 'STANDARD (pinhole)'}")
    print("\n" + "=" * 60)
    print("INSTRUCTIONS:")
    print("  - Press SPACE to capture an image")
    print("  - Capture 15-20 images from different angles and distances")
    print("  - Move checkerboard to cover different parts of the image")
    print("  - Tilt checkerboard at various angles")
    print("  - Press 'q' when done to compute calibration")
    print("=" * 60 + "\n")

    # Termination criteria for corner refinement
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Prepare object points (0,0,0), (1,0,0), (2,0,0) ...
    objp = np.zeros((cb_height * cb_width, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cb_width, 0:cb_height].T.reshape(-1, 2)
    objp *= args.square_size  # Scale by square size

    # Arrays to store object points and image points
    objpoints = []  # 3D points in real world space
    imgpoints = []  # 2D points in image plane
    captured_images = []

    capture_count = 0
    last_detected = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        display_frame = frame.copy()

        # Find checkerboard corners
        ret_corners, corners = cv2.findChessboardCorners(
            gray, checkerboard_size, None
        )

        if ret_corners:
            # Refine corner locations
            corners_refined = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), criteria
            )

            # Draw corners
            cv2.drawChessboardCorners(
                display_frame, checkerboard_size, corners_refined, ret_corners
            )

            # Show status
            cv2.putText(
                display_frame,
                "Checkerboard detected! Press SPACE to capture",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            last_detected = True

        else:
            cv2.putText(
                display_frame,
                "No checkerboard detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
            last_detected = False

        # Show capture count
        cv2.putText(
            display_frame,
            f"Captured: {capture_count}/15+ images",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Camera Calibration", display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):  # Space to capture
            if ret_corners:
                objpoints.append(objp)
                imgpoints.append(corners_refined)
                captured_images.append(frame.copy())
                capture_count += 1
                print(f"✓ Captured image {capture_count}")
            else:
                print("✗ Cannot capture - no checkerboard detected")

        elif key == ord("q"):  # Quit and calibrate
            break

    cap.release()
    cv2.destroyAllWindows()

    # Perform calibration
    if capture_count < 5:
        print(f"\n✗ Error: Need at least 5 images, only captured {capture_count}")
        return

    print(f"\n{'=' * 60}")
    print(f"Computing {'FISHEYE' if args.fisheye else 'STANDARD'} calibration from {capture_count} images...")
    print(f"{'=' * 60}\n")

    image_size = gray.shape[::-1]
    is_fisheye = args.fisheye

    if is_fisheye:
        # Fisheye calibration
        # Prepare data in fisheye format
        objpoints_fisheye = [objp.reshape(1, -1, 3).astype(np.float64) for objp in objpoints]
        imgpoints_fisheye = [pts.reshape(1, -1, 2).astype(np.float64) for pts in imgpoints]

        # Initialize matrices
        camera_matrix = np.zeros((3, 3))
        dist_coeffs = np.zeros((4, 1))  # Fisheye uses 4 coefficients (k1, k2, k3, k4)

        # Calibration flags
        calibration_flags = (
            cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
            + cv2.fisheye.CALIB_CHECK_COND
            + cv2.fisheye.CALIB_FIX_SKEW
        )

        try:
            ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.fisheye.calibrate(
                objpoints_fisheye,
                imgpoints_fisheye,
                image_size,
                camera_matrix,
                dist_coeffs,
                flags=calibration_flags,
                criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6),
            )
        except cv2.error as e:
            print(f"✗ Fisheye calibration failed: {e}")
            print("  Try capturing more images with the checkerboard in different positions.")
            return

    else:
        # Standard pinhole calibration
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            objpoints, imgpoints, image_size, None, None
        )

    if not ret:
        print("✗ Calibration failed!")
        return

    # Print results
    print("✓ Calibration successful!\n")
    print("Camera Matrix (K):")
    print(camera_matrix)
    print(f"\nDistortion Coefficients ({'fisheye k1-k4' if is_fisheye else 'standard'}):")
    print(dist_coeffs.ravel())

    # Extract parameters
    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
    dist_list = dist_coeffs.ravel().tolist()

    print(f"\n{'=' * 60}")
    print("VALUES TO USE IN YAML:")
    print(f"{'=' * 60}")
    print(f"  FX: {fx:.2f}")
    print(f"  FY: {fy:.2f}")
    print(f"  CX: {cx:.2f}")
    print(f"  CY: {cy:.2f}")
    print(f"  DIST_COEFFS: \"{','.join([f'{d:.6f}' for d in dist_list])}\"")
    if is_fisheye:
        print(f"  MODEL: fisheye")
    print(f"{'=' * 60}\n")

    # Calculate reprojection error
    mean_error = 0
    if is_fisheye:
        for i in range(len(objpoints_fisheye)):
            imgpoints2, _ = cv2.fisheye.projectPoints(
                objpoints_fisheye[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
            )
            error = cv2.norm(imgpoints_fisheye[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            mean_error += error
        mean_error /= len(objpoints_fisheye)
    else:
        for i in range(len(objpoints)):
            imgpoints2, _ = cv2.projectPoints(
                objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
            )
            error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            mean_error += error
        mean_error /= len(objpoints)

    print(f"Mean reprojection error: {mean_error:.3f} pixels")
    if mean_error < 0.5:
        print("✓ Excellent calibration quality!")
    elif mean_error < 1.0:
        print("✓ Good calibration quality")
    else:
        print("⚠ Warning: High reprojection error. Consider recapturing images.")

    # Sanity check focal lengths (only for standard model)
    if not is_fisheye:
        expected_fx_min = args.width * 0.6  # ~384 for 640 width
        expected_fx_max = args.width * 1.5  # ~960 for 640 width
        if fx < expected_fx_min or fx > expected_fx_max:
            print(f"\n⚠ WARNING: Focal length fx={fx:.1f} seems unusual for {args.width}px width.")
            print(f"  Expected range: {expected_fx_min:.0f} - {expected_fx_max:.0f}")
            print("  This may indicate a fisheye/wide-angle lens. Try --fisheye flag.")
            print("  Or double-check your --checkerboard parameter matches your pattern!")

    # Save to JSON
    intrinsics_data = {
        "camera_id": str(camera_id),
        "resolution": {"width": args.width, "height": args.height},
        "calibration_date": datetime.now().isoformat(),
        "num_images": capture_count,
        "reprojection_error": mean_error,
        "model": "fisheye" if is_fisheye else "pinhole",
        "camera_matrix": {
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        },
        "distortion_coefficients": dist_list,
        "camera_matrix_array": camera_matrix.tolist(),
        "dist_coeffs_array": dist_coeffs.tolist(),
    }

    with open(args.output, "w") as f:
        json.dump(intrinsics_data, f, indent=2)

    print(f"\n✓ Saved calibration to: {args.output}")

    # Show undistortion example
    print("\nShowing undistortion example (press any key to close)...")
    if captured_images:
        test_img = captured_images[0]
        h, w = test_img.shape[:2]

        if is_fisheye:
            # Fisheye undistortion
            # Create new camera matrix for undistortion (balance=0 crops to valid, balance=1 keeps all)
            new_camera_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                camera_matrix, dist_coeffs, (w, h), np.eye(3), balance=0.0
            )
            map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                camera_matrix, dist_coeffs, np.eye(3), new_camera_matrix, (w, h), cv2.CV_16SC2
            )
            undistorted_cropped = cv2.remap(
                test_img, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )

            # Also show with balance=0.5 for comparison
            new_camera_matrix_full = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                camera_matrix, dist_coeffs, (w, h), np.eye(3), balance=0.5
            )
            map1_full, map2_full = cv2.fisheye.initUndistortRectifyMap(
                camera_matrix, dist_coeffs, np.eye(3), new_camera_matrix_full, (w, h), cv2.CV_16SC2
            )
            undistorted_balanced = cv2.remap(
                test_img, map1_full, map2_full, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )

            # Stack images side by side
            comparison = np.hstack((test_img, undistorted_cropped))
            cv2.putText(
                comparison,
                "Original (fisheye)",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                comparison,
                "Undistorted (cropped)",
                (w + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Fisheye Undistortion", comparison)
            print("Press any key to see balanced version, or 'q' to quit...")
            key = cv2.waitKey(0) & 0xFF

            if key != ord("q"):
                comparison2 = np.hstack((test_img, undistorted_balanced))
                cv2.putText(
                    comparison2,
                    "Original (fisheye)",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    comparison2,
                    "Undistorted (balanced)",
                    (w + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Fisheye Undistortion", comparison2)
                cv2.waitKey(0)

        else:
            # Standard pinhole undistortion
            # Method 1: Simple undistortion without new camera matrix (preserves size)
            undistorted_simple = cv2.undistort(test_img, camera_matrix, dist_coeffs)

            # Method 2: With alpha=0 (crops to valid region only, no black borders)
            new_camera_matrix_crop, roi = cv2.getOptimalNewCameraMatrix(
                camera_matrix, dist_coeffs, (w, h), 0, (w, h)
            )
            undistorted_cropped = cv2.undistort(
                test_img, camera_matrix, dist_coeffs, None, new_camera_matrix_crop
            )
            # Apply ROI crop
            x, y, roi_w, roi_h = roi
            if roi_w > 0 and roi_h > 0:
                undistorted_cropped = undistorted_cropped[y : y + roi_h, x : x + roi_w]
                # Resize back to original size for comparison
                undistorted_cropped = cv2.resize(undistorted_cropped, (w, h))

            # Stack images side by side
            comparison = np.hstack((test_img, undistorted_simple))
            cv2.putText(
                comparison,
                "Original",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                comparison,
                "Undistorted (simple)",
                (w + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Before/After Undistortion", comparison)
            print("Press any key to see cropped version, or 'q' to quit...")
            key = cv2.waitKey(0) & 0xFF

            if key != ord("q"):
                comparison2 = np.hstack((test_img, undistorted_cropped))
                cv2.putText(
                    comparison2,
                    "Original",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    comparison2,
                    "Undistorted (cropped)",
                    (w + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Before/After Undistortion", comparison2)
                cv2.waitKey(0)

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

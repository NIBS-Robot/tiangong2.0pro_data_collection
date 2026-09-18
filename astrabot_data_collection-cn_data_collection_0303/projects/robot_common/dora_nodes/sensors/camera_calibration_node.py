"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-03-26 14:32:09
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-02 17:47:38
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/camera_calibration_node.py
Description: Camera calibration node that receives images from RealSense and performs hand-eye calibration
"""

from dora import Node
import numpy as np
import cv2
import json
import os
from datetime import datetime
from robot_common.utils.camera_calibrate import (
    HandEyeCalibrator,
    EYE_IN_HAND,
    EYE_TO_HAND,
)
from robot_common.utils.transform_util import Transform
import pyarrow as pa

# Create and show window
VISUALIZE = int(os.getenv("VISUALIZE", "1"))
# Default calibration type - can be overridden
CALIBRATION_TYPE = str(os.getenv("CALIBRATION_TYPE", EYE_IN_HAND))
print(f"CALIBRATION_TYPE: {CALIBRATION_TYPE}")
# Tag size in millimeters (If using apriltag for calibration)
TAG_SIZE = float(os.getenv("TAG_SIZE", "50"))
# Camera name for distinguishing multiple cameras
CAMERA_NAME = str(os.getenv("CAMERA_NAME", "camera"))


class CameraCalibration:
    def __init__(self, calibration_type=None, camera_name=None):
        # Initialize camera matrix and distortion from the first received intrinsics
        self.camera_matrix = None
        self.dist_coeffs = None
        self.calibrator = None

        # Set calibration type and camera name
        self.calibration_type = calibration_type or CALIBRATION_TYPE
        self.camera_name = camera_name or CAMERA_NAME
        print(f"Initialized camera '{self.camera_name}' with calibration type: {self.calibration_type}")

        # Create directory for saving calibration data (separate per camera)
        self.save_dir = os.path.join(os.getcwd(), f"calibration_data_{self.camera_name}")
        self.image_dir = os.path.join(self.save_dir, "images")
        self.pose_dir = os.path.join(self.save_dir, "poses")
        os.makedirs(self.image_dir, exist_ok=True)
        os.makedirs(self.pose_dir, exist_ok=True)

        # Initialize state variables
        self.image_count = 0
        self.current_image = None
        self.robot_poses = []
        self.last_quality_metrics = None

        # Fixed transformation from tag to end-effector (used for eye-to-hand calibration)
        # This could be configured via environment variables if needed
        self.tag_to_ee = np.array(
            [[0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
        )

    def pose_to_matrix(self, pose):
        """Convert 6D pose (x,y,z,roll,pitch,yaw) to 4x4 transformation matrix
        
        Note: xArm returns poses as [x, y, z, roll, pitch, yaw] where the Euler
        angles follow the ZYX (Roll-Pitch-Yaw) convention and are in reversed order.
        """
        # Create translation vector
        transform = Transform.from_rep(pose, from_rep="euler", to_rep="matrix", seq="ZYX", degrees=False, euler_in_rpy=True)
        return transform.as_matrix()

    def capture_frame(self):
        """Capture and save current frame and robot pose"""
        if self.current_image is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_path = os.path.join(self.image_dir, f"calib_{timestamp}.png")

            # Convert BGR to RGB before saving
            rgb_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            cv2.imwrite(image_path, rgb_image)

            # Save the latest robot pose
            if self.robot_poses:
                # Create a mutable copy of the pose array
                robot_pose_6d = np.array(self.robot_poses[-1], dtype=np.float64)
                print(f"robot_pose_pos+ypr: {robot_pose_6d}")
                robot_pose_6d[:3] /= 1000  # convert to meter
                #print(f"robot_pose_6d: {robot_pose_6d}")
                # Convert 6D pose to 4x4 matrix
                robot_pose_matrix = self.pose_to_matrix(robot_pose_6d)
                pose_path = os.path.join(self.pose_dir, f"pose_{timestamp}.npy")
                np.save(pose_path, robot_pose_matrix)

                self.image_count += 1
                print(f"Saved image {self.image_count} and pose")
            else:
                print("No robot pose available")

    def perform_calibration(self):
        """Perform the hand-eye calibration using saved images and poses"""
        print(f"Starting calibration with type {self.calibration_type}...")

        # Get all saved images and poses
        image_files = sorted(os.listdir(self.image_dir))
        pose_files = sorted(os.listdir(self.pose_dir))

        if len(image_files) != len(pose_files):
            print("Error: Number of images and poses don't match!")
            return

        # Initialize calibrator if not already done
        if self.calibrator is None and self.camera_matrix is not None:
            self.calibrator = HandEyeCalibrator(self.camera_matrix, self.dist_coeffs)

        # Process each image-pose pair
        for img_file, pose_file in zip(image_files, pose_files):
            # Load image and pose
            image = cv2.imread(os.path.join(self.image_dir, img_file))
            robot_pose = np.load(os.path.join(self.pose_dir, pose_file))

            # Add to calibrator
            success = self.calibrator.add_pose_pair(
                image, robot_pose, target_size=TAG_SIZE / 1000
            )
            assert TAG_SIZE == 100, "TAG_SIZE must be 100"
            if not success:
                print(f"Failed to detect AprilTag in {img_file}")
                continue

        try:
            transformation = self.calibrator.compute_calibration(
                calibration_type=self.calibration_type
            )
            result_description = f"Camera to {self.calibration_type} transformation"

            # Compute calibration quality
            quality_metrics = self.calibrator.compute_calibration_quality(
                transformation, self.calibration_type
            )

            # Print quality metrics
            print("\n" + "=" * 60)
            print("CALIBRATION QUALITY METRICS")
            print("=" * 60)
            print(f"  Quality Assessment: {quality_metrics['quality']}")
            print(f"  Number of poses used: {quality_metrics['num_pose_pairs']}")
            print(f"  Number of comparisons: {quality_metrics['num_comparisons']}")
            print(f"  Mean rotation error: {quality_metrics['mean_rotation_error_deg']:.3f} degrees")
            print(f"  Max rotation error: {quality_metrics['max_rotation_error_deg']:.3f} degrees")
            print(f"  Mean translation error: {quality_metrics['mean_translation_error_mm']:.3f} mm")
            print(f"  Max translation error: {quality_metrics['max_translation_error_mm']:.3f} mm")
            print("=" * 60)

            if quality_metrics['quality'] == "EXCELLENT":
                print("Excellent calibration! Results are highly reliable.")
            elif quality_metrics['quality'] == "GOOD":
                print("Good calibration. Results should be reliable for most applications.")
            elif quality_metrics['quality'] == "ACCEPTABLE":
                print("Acceptable calibration. Consider recapturing with more diverse poses.")
            else:
                print("Warning: Poor calibration quality. Recommend recapturing with:")
                print("  - More images (15-20 recommended)")
                print("  - More diverse robot poses")
                print("  - Better lighting conditions")
                print("  - Ensuring tag is fully visible in all frames")
            print("")

            # Save calibration results with quality metrics
            output_file = os.path.join(
                self.save_dir, f"{self.calibration_type}_calibration.json"
            )
            self.calibrator.save_calibration(
                output_file, transformation, self.calibration_type, quality_metrics
            )

            print(f"{result_description} matrix:")
            print(transformation)

            # Return both transformation and quality metrics
            self.last_quality_metrics = quality_metrics
            return transformation

        except Exception as e:
            print(f"Calibration failed: {str(e)}")
            return None

    def set_calibration_type(self, calibration_type):
        """Set or update the calibration type"""
        if calibration_type in [EYE_IN_HAND, EYE_TO_HAND]:
            self.calibration_type = calibration_type
            print(f"Calibration type set to: {self.calibration_type}")
            return True
        else:
            print(f"Invalid calibration type: {calibration_type}")
            return False

    def set_tag_to_ee_transform(self, tag_to_ee):
        """Set or update the tag to end-effector transformation for eye-to-hand calibration"""
        if isinstance(tag_to_ee, list):
            tag_to_ee = np.array(tag_to_ee)

        if isinstance(tag_to_ee, np.ndarray) and tag_to_ee.shape == (4, 4):
            self.tag_to_ee = tag_to_ee
            print("Updated tag to end-effector transformation")
            return True
        else:
            print("Invalid tag to end-effector transformation")
            return False

    def visualize_frame(self, image):
        """Visualize the current frame with AprilTag detection highlighted in red"""
        if self.calibrator is None:
            # Show image without detection visualization
            cv2.imshow(f"Camera Calibration - {self.camera_name}", image)
            return
        
        # Use the calibrator's visualization method
        vis_image = self.calibrator.visualize_detection(
            image, target_size=TAG_SIZE / 1000
        )
        
        # Add status text
        cv2.putText(
            vis_image,
            f"Captured: {self.image_count} images",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        cv2.putText(
            vis_image,
            f"Press 'c' to capture, 'q' to quit",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
        
        cv2.imshow(f"Camera Calibration - {self.camera_name}", vis_image)
        cv2.waitKey(1)


def main():
    calibration = CameraCalibration()
    node = Node()
    """Main loop for the node"""
    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "image":
                try:
                    # Get image shape from metadata
                    shape = event["metadata"]["shape"]
                    # Convert PyArrow array to numpy array and reshape
                    image_data = event["value"].to_numpy()
                    image = image_data.reshape(shape)
                    calibration.current_image = image
                    
                    # Visualize with AprilTag detection if enabled
                    if VISUALIZE:
                        calibration.visualize_frame(image)

                except Exception as e:
                    print(f"Error processing image: {str(e)}")
                    continue

            elif event["id"] == "intrinsics":
                try:
                    # Convert PyArrow to string first
                    intrinsics_str = event["value"][0].as_py()
                    # Parse the string as JSON
                    intrinsics = json.loads(intrinsics_str)
                    # Get Intrinsics
                    fx = float(intrinsics["fx"])
                    fy = float(intrinsics["fy"])
                    ppx = float(intrinsics["ppx"])
                    ppy = float(intrinsics["ppy"])
                    # Get distortion coefficients
                    dist_coeffs = np.array(intrinsics["coeffs"], dtype=np.float32)
                    K = np.array([[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]])
                    calibration.camera_matrix = K
                    calibration.dist_coeffs = dist_coeffs
                    
                    # Initialize calibrator for visualization
                    if calibration.calibrator is None:
                        calibration.calibrator = HandEyeCalibrator(K, dist_coeffs)
                        print(f"Initialized calibrator for {calibration.camera_name}")

                except Exception as e:
                    print(f"Error processing intrinsics: {str(e)}")
                    continue

            elif event["id"] == "robot_pose":
                try:
                    # Convert PyArrow array to numpy array and reshape
                    pose_data = event["value"].to_numpy()
                    calibration.robot_poses.append(pose_data)

                except Exception as e:
                    print(f"Error processing robot pose: {str(e)}")
                    continue

            elif event["id"] == "capture_trigger":
                try:
                    calibration.capture_frame()
                except Exception as e:
                    print(f"Error processing capture trigger: {str(e)}")
                    continue

            elif event["id"] == "calibrate_trigger":
                try:
                    if calibration.image_count >= 3:
                        transformation = calibration.perform_calibration()
                        print(f"transformation: {transformation}")
                        if transformation is not None:
                            # Send the calibration result through Dora
                            node.send_output(
                                "calibration_result",
                                pa.array(transformation.ravel()),
                                metadata={
                                    "shape": transformation.shape,
                                    "type": calibration.calibration_type,
                                },
                            )
                    else:
                        print("Need at least 3 images for calibration")
                except Exception as e:
                    print(f"Error processing calibrate trigger: {str(e)}")
                    continue


if __name__ == "__main__":
    main()

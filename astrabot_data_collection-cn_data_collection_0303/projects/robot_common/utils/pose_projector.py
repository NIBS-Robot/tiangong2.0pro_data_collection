"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-08-22
Description: Project end-effector poses from robot frame to camera frame and visualize them in images
"""

import cv2
import numpy as np
import pandas as pd
import json
import os
import glob
from typing import Tuple, Optional


class PoseProjector:
    def __init__(self, camera_config_path: str, arm_side: str = "RIGHT"):
        """Initialize the pose projector with camera configuration.

        Args:
            camera_config_path: Path to JSON file containing camera parameters
            arm_side: Which arm to track ("LEFT" or "RIGHT")
        """
        self.arm_side = arm_side.upper()
        if self.arm_side not in ["LEFT", "RIGHT"]:
            raise ValueError("arm_side must be 'LEFT' or 'RIGHT'")

        self.load_camera_config(camera_config_path)

    def load_camera_config(self, config_path: str):
        """Load camera intrinsic and extrinsic parameters from JSON file.

        Expected JSON format:
        {
            "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
            "distortion_coefficients": [k1, k2, p1, p2, k3],
            "transformation_matrix": [[r11, r12, r13, tx], [r21, r22, r23, ty], [r31, r32, r33, tz], [0, 0, 0, 1]]
        }
        """
        with open(config_path, "r") as f:
            config = json.load(f)

        self.camera_matrix = np.array(config["camera_matrix"], dtype=np.float32)
        # TODO: This is a hack to get the camera matrix to work with the image size.
        self.camera_matrix[0, 0] = self.camera_matrix[0, 0] / 2
        self.camera_matrix[1, 1] = self.camera_matrix[1, 1] / 1.5
        self.camera_matrix[0, 2] = self.camera_matrix[0, 2] / 2
        self.camera_matrix[1, 2] = self.camera_matrix[1, 2] / 1.5
        self.dist_coeffs = np.array(config["distortion_coefficients"], dtype=np.float32)

        # Transformation matrix from the calibration (typically camera-to-robot or robot-to-camera)
        # This needs to be verified based on your calibration setup
        self.transformation_matrix = np.array(
            config["transformation_matrix"], dtype=np.float32
        )

        print(f"Loaded camera config from {config_path}")
        print(f"Camera matrix: {self.camera_matrix}")
        print(f"Distortion coeffs: {self.dist_coeffs}")
        print(f"Transformation matrix: {self.transformation_matrix}")
        print(
            "Note: Verify if transformation matrix is robot-to-camera or camera-to-robot"
        )

    def load_ee_poses(self, parquet_path: str) -> pd.DataFrame:
        """Load end-effector poses from parquet file.

        Args:
            parquet_path: Path to parquet file containing EE poses

        Returns:
            DataFrame with pose data
        """
        df = pd.read_parquet(parquet_path)
        print(f"Loaded {len(df)} poses from {parquet_path}")
        print(f"Columns: {df.columns.tolist()}")

        # Check if required columns exist
        ee_pose_column = f"observation_states_ee_pose_{self.arm_side.lower()}"
        if ee_pose_column not in df.columns:
            raise ValueError(f"Column '{ee_pose_column}' not found in parquet file")

        print(f"Using {self.arm_side} arm poses from column: {ee_pose_column}")
        return df

    def transform_pose_to_camera_frame(self, ee_pose_robot: np.ndarray) -> np.ndarray:
        """Transform end-effector pose from robot frame to camera frame.

        Args:
            ee_pose_robot: End-effector position in robot frame [x, y, z] (in mm)

        Returns:
            Position in camera frame [x, y, z] (in meters)
        """
        # Convert mm to meters
        ee_pose_robot_m = ee_pose_robot / 1000.0

        # Convert to homogeneous coordinates
        ee_pose_homo = np.append(ee_pose_robot_m, 1.0)

        # The transformation matrix is camera-to-robot, so we need to invert it
        # to transform from robot coordinates to camera coordinates
        robot_to_camera_matrix = np.linalg.inv(self.transformation_matrix)
        ee_pose_camera_homo = robot_to_camera_matrix @ ee_pose_homo

        # Return only x, y, z (remove homogeneous coordinate)
        return ee_pose_camera_homo[:3]

    def project_3d_to_image(self, point_3d_camera: np.ndarray) -> Tuple[int, int]:
        """Project 3D point in camera frame to image coordinates.

        Args:
            point_3d_camera: 3D point in camera frame [x, y, z] (in meters)

        Returns:
            Image coordinates (u, v) in pixels
        """
        # Use cv2.projectPoints for accurate projection with distortion correction
        point_3d = point_3d_camera.reshape(1, 1, 3)
        # print(f"Point 3D: {point_3d}")
        rvec = np.zeros(3)  # No additional rotation (point already in camera frame)
        tvec = np.zeros(3)  # No additional translation

        projected_points, _ = cv2.projectPoints(
            point_3d, rvec, tvec, self.camera_matrix, self.dist_coeffs
        )

        u, v = projected_points[0, 0]
        # print(f"Projected point: {u}, {v}")
        # breakpoint()
        return int(u), int(v)

    def visualize_poses_on_image(
        self, image_path: str, df: pd.DataFrame, output_path: Optional[str] = None
    ) -> np.ndarray:
        """Visualize end-effector poses projected onto an image.

        Args:
            image_path: Path to the input image
            df: DataFrame containing pose data
            output_path: Optional path to save the output image

        Returns:
            Image with projected poses drawn
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")

        height, width = image.shape[:2]

        # Process each pose in the dataframe
        for idx, row in df.iterrows():
            # Extract x, y, z from the first three columns (assuming they are EE positions)
            ee_pose_robot = np.array([row.iloc[0], row.iloc[1], row.iloc[2]])

            # Transform to camera frame
            ee_pose_camera = self.transform_pose_to_camera_frame(ee_pose_robot)

            # Check if point is in front of camera (positive Z)
            if ee_pose_camera[2] <= 0:
                continue

            # Project to image coordinates
            u, v = self.project_3d_to_image(ee_pose_camera)

            # Check if projection is within image bounds
            if 0 <= u < width and 0 <= v < height:
                # Draw point
                cv2.circle(image, (u, v), 5, (0, 255, 0), -1)  # Green filled circle

                # Add text label with pose index and depth
                text = f"{idx}: {ee_pose_camera[2]:.3f}m"
                cv2.putText(
                    image,
                    text,
                    (u + 10, v - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )

        # Save output image if path provided
        if output_path:
            cv2.imwrite(output_path, image)
            print(f"Saved visualization to {output_path}")

        return image

    def visualize_pose_on_frame(
        self, frame: np.ndarray, pose_data: pd.Series
    ) -> np.ndarray:
        """Visualize a single end-effector pose on a video frame.

        Args:
            frame: Video frame as numpy array
            pose_data: Single row from DataFrame containing pose data

        Returns:
            Frame with projected pose drawn
        """
        height, width = frame.shape[:2]

        # Get the appropriate EE pose column based on arm side
        ee_pose_column = f"observation_states_ee_pose_{self.arm_side.lower()}"

        # Extract the pose data (assuming it's a list/array with [x, y, z, ...])
        ee_pose_data = pose_data[ee_pose_column]

        # Handle different data formats
        if isinstance(ee_pose_data, (list, tuple, np.ndarray)):
            # Take first 3 elements as x, y, z
            ee_pose_robot = np.array(ee_pose_data[:3])
        else:
            # If it's a single value or string, try to parse it
            print(f"Warning: Unexpected pose data format: {type(ee_pose_data)}")
            return frame

        # Transform to camera frame
        ee_pose_camera = self.transform_pose_to_camera_frame(ee_pose_robot)

        # Check if point is in front of camera (positive Z)
        if ee_pose_camera[2] <= 0:
            return frame

        # Project to image coordinates
        u, v = self.project_3d_to_image(ee_pose_camera)

        # Check if projection is within image bounds
        if 0 <= u < width and 0 <= v < height:
            # Choose color based on arm side
            color = (
                (0, 255, 0) if self.arm_side == "RIGHT" else (255, 0, 0)
            )  # Green for right, blue for left

            # Draw point
            cv2.circle(frame, (u, v), 8, color, -1)  # Filled circle

            # Add text label with depth and arm side
            text = f"{self.arm_side} {ee_pose_camera[2]:.3f}m"
            cv2.putText(
                frame, text, (u + 15, v - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

        return frame

    def process_video(
        self, video_path: str, parquet_path: str, output_path: Optional[str] = None
    ):
        """Process a video with pose projections where frame index matches parquet row index.

        Args:
            video_path: Path to input video file
            parquet_path: Path to parquet file with pose data
            output_path: Optional path to save output video
        """
        # Load poses
        df = self.load_ee_poses(parquet_path)

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video: {width}x{height} @ {fps} FPS, {total_frames} frames")
        print(f"Pose data: {len(df)} rows")

        # Setup video writer if output path provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"Will save output to: {output_path}")

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Check if we have pose data for this frame
            if frame_idx < len(df):
                # Get pose data for current frame
                pose_data = df.iloc[frame_idx]

                # Project pose onto frame
                frame_with_pose = self.visualize_pose_on_frame(frame, pose_data)
            else:
                # No pose data for this frame
                frame_with_pose = frame

            # Write frame if output video specified
            if writer is not None:
                writer.write(frame_with_pose)

            # Display progress
            if frame_idx % 100 == 0:  # Print every 100 frames
                print(f"Processed frame {frame_idx}/{total_frames}")

            frame_idx += 1

        # Cleanup
        cap.release()
        if writer is not None:
            writer.release()

        print(f"Video processing complete. Processed {frame_idx} frames.")

    def process_image_sequence(
        self, images_dir: str, parquet_path: str, output_dir: Optional[str] = None
    ):
        """Process a sequence of images with pose projections.

        Args:
            images_dir: Directory containing input images
            parquet_path: Path to parquet file with pose data
            output_dir: Optional directory to save output images
        """
        # Load poses
        df = self.load_ee_poses(parquet_path)

        # Get all image files
        image_files = glob.glob(os.path.join(images_dir, "*.png")) + glob.glob(
            os.path.join(images_dir, "*.jpg")
        )
        image_files.sort()

        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        print(f"Processing {len(image_files)} images...")

        for i, image_path in enumerate(image_files):
            # Use corresponding row from parquet (frame index = row index)
            if i < len(df):
                pose_data = df.iloc[i]
                frame = cv2.imread(image_path)
                if frame is not None:
                    projected_frame = self.visualize_pose_on_frame(frame, pose_data)

                    if output_dir:
                        output_path = os.path.join(
                            output_dir,
                            f"projected_{self.arm_side.lower()}_{os.path.basename(image_path)}",
                        )
                        cv2.imwrite(output_path, projected_frame)

            print(
                f"Processed image {i + 1}/{len(image_files)}: {os.path.basename(image_path)}"
            )

    def process_folder(
        self,
        video_folder: str,
        parquet_folder: str,
        output_folder: Optional[str] = None,
    ):
        """Process folders of videos and parquet files with matching names.

        Args:
            video_folder: Directory containing video files
            parquet_folder: Directory containing parquet files
            output_folder: Optional directory to save output videos
        """
        # Get all video files
        video_extensions = ["*.mp4", "*.avi", "*.mov", "*.mkv"]
        video_files = []
        for ext in video_extensions:
            video_files.extend(glob.glob(os.path.join(video_folder, ext)))
        video_files.sort()

        # Get all parquet files
        parquet_files = glob.glob(os.path.join(parquet_folder, "*.parquet"))
        parquet_files.sort()

        print(f"Found {len(video_files)} video files in {video_folder}")
        print(f"Found {len(parquet_files)} parquet files in {parquet_folder}")

        # Create output directory if specified
        if output_folder and not os.path.exists(output_folder):
            os.makedirs(output_folder)

        # Match videos with parquet files by filename (without extension)
        processed_count = 0

        for video_file in video_files:
            video_basename = os.path.splitext(os.path.basename(video_file))[0]

            # Look for matching parquet file
            matching_parquet = None
            for parquet_file in parquet_files:
                parquet_basename = os.path.splitext(os.path.basename(parquet_file))[0]
                if parquet_basename == video_basename:
                    matching_parquet = parquet_file
                    break

            if matching_parquet is None:
                print(f"Warning: No matching parquet file found for {video_basename}")
                continue

            # Set up output path with same filename as input
            if output_folder:
                video_extension = os.path.splitext(video_file)[
                    1
                ]  # Get original extension
                output_path = os.path.join(
                    output_folder, f"{video_basename}{video_extension}"
                )
            else:
                output_path = None

            print(f"\nProcessing {video_basename}...")
            print(f"Video: {video_file}")
            print(f"Parquet: {matching_parquet}")
            if output_path:
                print(f"Output: {output_path}")

            try:
                # Process this video-parquet pair
                self.process_video(video_file, matching_parquet, output_path)
                processed_count += 1
                print(f"Successfully processed {video_basename}")
            except Exception as e:
                print(f"Error processing {video_basename}: {e}")
                continue

        print(
            f"\nBatch processing complete! Successfully processed {processed_count}/{len(video_files)} files"
        )


def main():
    """Main function for testing the pose projector."""

    # Initialize projector - specify which arm to track
    projector = PoseProjector("zed_mini.json", arm_side="RIGHT")

    # Example usage for single video processing:
    # projector.process_video(
    #     video_path="/home/qtus/Downloads/episode_000000.mp4",
    #     parquet_path="/home/qtus/Downloads/episode_000000.parquet",
    #     output_path="/home/qtus/Downloads/episode_000000_right_projected.mp4"
    # )

    # Example usage for batch folder processing:
    projector.process_folder(
        video_folder="/home/qtus/Downloads/videos",  # Contains: episode_000000.mp4, episode_000001.mp4, etc.
        parquet_folder="/home/qtus/Downloads/data",  # Contains: episode_000000.parquet, episode_000001.parquet, etc.
        output_folder="/home/qtus/Downloads/output",  # Will contain: episode_000000.mp4, episode_000001.mp4, etc. (with poses projected)
    )

    # You can also create a LEFT arm projector:
    # projector_left = PoseProjector('zed_mini.json', arm_side="LEFT")
    # projector_left.process_folder(...)

    # Example usage for image sequence:
    # projector.process_image_sequence(
    #     images_dir="/path/to/images",
    #     parquet_path="/path/to/poses.parquet",
    #     output_dir="/path/to/output"
    # )

    print("PoseProjector initialized successfully!")
    print("Usage examples:")
    print("# Initialize with arm selection:")
    print("projector_right = PoseProjector('config.json', arm_side='RIGHT')")
    print("projector_left = PoseProjector('config.json', arm_side='LEFT')")
    print("# For single video processing:")
    print("projector.process_video('input.mp4', 'poses.parquet', 'output.mp4')")
    print("# For batch folder processing:")
    print("projector.process_folder('videos/', 'data/', 'output/')")
    print("# For image sequence:")
    print("projector.process_image_sequence('images/', 'poses.parquet', 'output/')")


if __name__ == "__main__":
    main()

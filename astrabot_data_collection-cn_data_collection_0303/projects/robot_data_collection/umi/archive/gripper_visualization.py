import cv2
import numpy as np
from typing import Dict, Optional, Tuple, Any
from robot_data_collection.umi.common.cv_utils import detect_tags_and_estimate_poses
from robot_data_collection.umi.hardware.quest_umi import QuestUmiLeft, QuestUmiRight


class GripperVisualizer:
    """
    Base class for gripper visualization functionality.
    Supports real-time detection, deployment visualization, and dataset visualization.
    """

    def __init__(self, quest_umi_type: str = "quest_umi_left"):
        """
        Initialize the gripper visualizer.

        Args:
            quest_umi_type: Type of Quest UMI setup ("quest_umi_left" or "quest_umi_right")
        """
        self.quest_umi_type = quest_umi_type
        self.quest_umi = self._initialize_quest_umi()
        self.config = self._load_configuration()

    def _initialize_quest_umi(self):
        """Initialize Quest UMI configuration."""
        try:
            if self.quest_umi_type == "quest_umi_left":
                return QuestUmiLeft()
            elif self.quest_umi_type == "quest_umi_right":
                return QuestUmiRight()
            else:
                raise ValueError(
                    f"Unknown quest_umi_type '{self.quest_umi_type}'. Use 'quest_umi_left' or 'quest_umi_right'"
                )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Quest UMI configuration: {e}")

    def _load_configuration(self) -> Dict[str, Any]:
        """Load all configuration parameters from Quest UMI."""
        # Get camera parameters
        camera_info = self.quest_umi.get_camera_info(640, 480)  # Default resolution
        K = np.array(camera_info["camera_matrix"]).reshape(3, 3)
        D = np.array(camera_info["distortion_coefficients"])

        # Get tag information
        left_tag_info = self.quest_umi.get_left_tag_info()
        right_tag_info = self.quest_umi.get_right_tag_info()
        marker_length = left_tag_info["tag_size"]  # Use left tag size as reference

        # Get transform information
        fixed_transform = self.quest_umi.get_fixed_transform()

        # Build configuration
        config = {
            "camera_matrix": K,
            "distortion_coefficients": D,
            "marker_length": marker_length,
            "tag_to_gripper_id": {
                left_tag_info["tag_id"]: "left",
                right_tag_info["tag_id"]: "right",
            },
            "tip_offsets_in_tag_frame": {
                "left": fixed_transform.T_left_finger_to_tag[:3, 3],
                "right": fixed_transform.T_right_finger_to_tag[:3, 3],
            },
            "gripper_colors": {
                "left": (0, 255, 0),  # Green
                "right": (255, 0, 0),  # Blue
            },
            "tag_info": {
                "left": left_tag_info,
                "right": right_tag_info,
            },
        }

        return config

    def print_configuration(self):
        """Print the loaded configuration."""
        print(f"Quest UMI Configuration: {self.quest_umi_type}")
        print(
            f"Left Tag ID: {self.config['tag_info']['left']['tag_id']}, Right Tag ID: {self.config['tag_info']['right']['tag_id']}"
        )
        print(f"Marker Length: {self.config['marker_length']} mm")
        print(f"Left Tip Offset: {self.config['tip_offsets_in_tag_frame']['left']}")
        print(f"Right Tip Offset: {self.config['tip_offsets_in_tag_frame']['right']}")

    def detect_tags_in_frame(
        self, frame: np.ndarray
    ) -> Tuple[
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]:
        """
        Detect tags in a given frame.

        Args:
            frame: Input image frame

        Returns:
            Tuple of (corners, ids, rvecs, tvecs) from tag detection
        """
        return detect_tags_and_estimate_poses(
            frame,
            self.config["camera_matrix"],
            self.config["distortion_coefficients"],
            self.config["marker_length"],
        )

    def calculate_tip_poses(
        self, corners: np.ndarray, ids: np.ndarray, rvecs: np.ndarray, tvecs: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Calculate gripper tip poses from detected tags.

        Args:
            corners: Detected tag corners
            ids: Detected tag IDs
            rvecs: Tag rotation vectors
            tvecs: Tag translation vectors

        Returns:
            Dictionary mapping gripper names to their 4x4 pose matrices
        """
        tip_poses_in_camera = {}

        if ids is not None:
            for i in range(len(ids)):
                tag_id = ids[i][0]

                if tag_id in self.config["tag_to_gripper_id"]:
                    gripper_name = self.config["tag_to_gripper_id"][tag_id]
                    p_tip_in_tag_frame = self.config["tip_offsets_in_tag_frame"][
                        gripper_name
                    ]

                    rvec_tag = rvecs[i]
                    tvec_tag = tvecs[i]

                    # Calculate 4x4 matrix from Tag to camera
                    R_tag_to_camera, _ = cv2.Rodrigues(rvec_tag)
                    T_tag_to_camera = np.eye(4)
                    T_tag_to_camera[:3, :3] = R_tag_to_camera
                    T_tag_to_camera[:3, 3] = tvec_tag.flatten()

                    # Calculate 4x4 matrix from gripper tip to Tag (pure translation)
                    T_tip_to_tag = np.eye(4)
                    T_tip_to_tag[:3, 3] = p_tip_in_tag_frame

                    # Calculate final gripper tip to camera 4x4 matrix
                    T_tip_to_camera = T_tag_to_camera @ T_tip_to_tag
                    tip_poses_in_camera[gripper_name] = T_tip_to_camera

        return tip_poses_in_camera

    def visualize_frame(
        self,
        frame: np.ndarray,
        corners: np.ndarray,
        ids: np.ndarray,
        rvecs: np.ndarray,
        tvecs: np.ndarray,
        tip_poses_in_camera: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """
        Visualize detection results on a frame.

        Args:
            frame: Input image frame
            corners: Detected tag corners
            ids: Detected tag IDs
            rvecs: Tag rotation vectors
            tvecs: Tag translation vectors
            tip_poses_in_camera: Calculated tip poses

        Returns:
            Visualization image
        """
        vis = frame.copy()

        if ids is not None:
            for i in range(len(ids)):
                tag_id = ids[i][0]

                if tag_id in self.config["tag_to_gripper_id"]:
                    gripper_name = self.config["tag_to_gripper_id"][tag_id]
                    color = self.config["gripper_colors"][gripper_name]

                    rvec_tag = rvecs[i]
                    tvec_tag = tvecs[i]

                    # Visualize the Tag itself
                    cv2.aruco.drawDetectedMarkers(vis, corners[i : i + 1])
                    cv2.drawFrameAxes(
                        vis,
                        self.config["camera_matrix"],
                        self.config["distortion_coefficients"],
                        rvec_tag,
                        tvec_tag,
                        self.config["marker_length"] * 0.75,
                        2,
                    )

                    # Visualize gripper tip if pose is available
                    if gripper_name in tip_poses_in_camera:
                        T_tip_to_camera = tip_poses_in_camera[gripper_name]

                        # Extract rvec and tvec for drawing
                        R_tip = T_tip_to_camera[:3, :3]
                        tvec_tip = T_tip_to_camera[:3, 3]
                        rvec_tip, _ = cv2.Rodrigues(R_tip)

                        # Draw gripper tip coordinate system
                        cv2.drawFrameAxes(
                            vis,
                            self.config["camera_matrix"],
                            self.config["distortion_coefficients"],
                            rvec_tip,
                            tvec_tip,
                            10.0,
                            3,
                        )

                        # Add text label
                        label_pos_2d, _ = cv2.projectPoints(
                            tvec_tip,
                            np.zeros(3),
                            np.zeros(3),
                            self.config["camera_matrix"],
                            self.config["distortion_coefficients"],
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

        return vis

    def print_pose_info(self, tip_poses_in_camera: Dict[str, np.ndarray]):
        """
        Print pose information to terminal.

        Args:
            tip_poses_in_camera: Calculated tip poses
        """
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


class RealtimeGripperVisualizer(GripperVisualizer):
    """Real-time gripper visualization using camera feed."""

    def __init__(self, quest_umi_type: str = "quest_umi_left", camera_index: int = 0):
        super().__init__(quest_umi_type)
        self.camera_index = camera_index

    def run_realtime_detection(self, camera_index: int = 0):
        """
        Run real-time gripper tip detection and visualization.

        Args:
            camera_index: Camera device index
        """
        self.print_configuration()

        # Initialize camera
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"Error: Unable to open camera {self.camera_index}")
            return

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Unable to receive frame, exiting...")
                    break

                # Detect tags
                corners, ids, rvecs, tvecs = self.detect_tags_in_frame(frame)

                # Calculate tip poses
                tip_poses_in_camera = self.calculate_tip_poses(
                    corners, ids, rvecs, tvecs
                )

                # Visualize results
                vis = self.visualize_frame(
                    frame, corners, ids, rvecs, tvecs, tip_poses_in_camera
                )

                # Print pose information
                self.print_pose_info(tip_poses_in_camera)

                # Display result image
                cv2.imshow("Dual Gripper Tip Tracking", vis)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()


class DeployGripperVisualizer(GripperVisualizer):
    """Deployment visualization for gripper tracking."""

    def __init__(self, quest_umi_type: str = "quest_umi_left"):
        super().__init__(quest_umi_type)
        # Add deployment-specific configuration here
        self.deployment_config = {
            "save_video": False,
            "output_path": None,
            "fps": 30,
        }

    def set_deployment_config(
        self, save_video: bool = False, output_path: str = None, fps: int = 30
    ):
        """Set deployment configuration."""
        self.deployment_config.update(
            {
                "save_video": save_video,
                "output_path": output_path,
                "fps": fps,
            }
        )

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Process a single frame for deployment visualization.

        Args:
            frame: Input image frame

        Returns:
            Tuple of (visualization_image, tip_poses)
        """
        # Detect tags
        corners, ids, rvecs, tvecs = self.detect_tags_in_frame(frame)

        # Calculate tip poses
        tip_poses_in_camera = self.calculate_tip_poses(corners, ids, rvecs, tvecs)

        # Visualize results
        vis = self.visualize_frame(
            frame, corners, ids, rvecs, tvecs, tip_poses_in_camera
        )

        return vis, tip_poses_in_camera


class DatasetGripperVisualizer(GripperVisualizer):
    """Dataset visualization for gripper tracking."""

    def __init__(self, quest_umi_type: str = "quest_umi_left"):
        super().__init__(quest_umi_type)
        # Add dataset-specific configuration here
        self.dataset_config = {
            "data_path": None,
            "output_path": None,
            "save_annotations": False,
        }

    def set_dataset_config(
        self,
        data_path: str = None,
        output_path: str = None,
        save_annotations: bool = False,
    ):
        """Set dataset configuration."""
        self.dataset_config.update(
            {
                "data_path": data_path,
                "output_path": output_path,
                "save_annotations": save_annotations,
            }
        )

    def process_dataset_frame(
        self, frame: np.ndarray, frame_info: Dict[str, Any] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Process a single frame from dataset for visualization.

        Args:
            frame: Input image frame
            frame_info: Additional frame information (timestamp, metadata, etc.)

        Returns:
            Tuple of (visualization_image, detection_results)
        """
        # Detect tags
        corners, ids, rvecs, tvecs = self.detect_tags_in_frame(frame)

        # Calculate tip poses
        tip_poses_in_camera = self.calculate_tip_poses(corners, ids, rvecs, tvecs)

        # Visualize results
        vis = self.visualize_frame(
            frame, corners, ids, rvecs, tvecs, tip_poses_in_camera
        )

        # Prepare detection results
        detection_results = {
            "tip_poses": tip_poses_in_camera,
            "tag_corners": corners,
            "tag_ids": ids,
            "tag_rvecs": rvecs,
            "tag_tvecs": tvecs,
            "frame_info": frame_info or {},
        }

        return vis, detection_results


# Convenience functions for backward compatibility
def run_realtime_detection(
    quest_umi_type: str = "quest_umi_left", camera_index: int = 0
):
    """
    Run real-time gripper tip detection and visualization.

    Args:
        quest_umi_type: Type of Quest UMI setup ("quest_umi_left" or "quest_umi_right")
        camera_index: Camera device index
    """
    visualizer = RealtimeGripperVisualizer(quest_umi_type)
    visualizer.run_realtime_detection(camera_index)


if __name__ == "__main__":
    # Example usage
    run_realtime_detection("quest_umi_left", camera_index=0)

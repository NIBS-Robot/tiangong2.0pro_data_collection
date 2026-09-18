"""
3D Bounding Box Detection Helper Functions

This module provides helper functions for 3D object detection using RGB-D data,
GroundedSAM for segmentation, and Open3D for 3D bounding box estimation.

Author: JihaiZhao jihai518@gmail.com
Date: 2025-08-18 20:27:17
"""

import yaml
import numpy as np
import cv2
import h5py
from PIL import Image
import open3d as o3d
from cloud_intelligence.adapters.groundedSAM_adapter import GroundedSAMAdapter


# H5 file utility functions
def read_h5_rgb_images(
    h5_file_path: str, dataset_name: str = "rgb_images"
) -> np.ndarray:
    """Read RGB images from H5 file. Handles various formats"""
    with h5py.File(h5_file_path, "r") as f:
        if dataset_name not in f:
            raise KeyError(f"Dataset '{dataset_name}' not found in H5 file")
        return f[dataset_name][:]


def read_h5_depth_maps(
    h5_file_path: str, dataset_name: str = "depth_maps"
) -> np.ndarray:
    """Read depth maps from H5 file. Handles various formats"""
    with h5py.File(h5_file_path, "r") as f:
        if dataset_name not in f:
            raise KeyError(f"Dataset '{dataset_name}' not found in H5 file")
        return f[dataset_name][:]


def get_rgb_image_at_index(rgb_data: np.ndarray, index: int = 0) -> np.ndarray:
    """Extract RGB image from various formats and ensure RGB channel order"""
    if len(rgb_data.shape) == 4:
        # Format: (height, width, 3, num_images)
        if index >= rgb_data.shape[3]:
            raise IndexError(
                f"Index {index} out of range for {rgb_data.shape[3]} images"
            )
        return rgb_data[:, :, :, index]
    elif len(rgb_data.shape) == 3:
        # Format: (3, height, width) - CHW format, single image
        if rgb_data.shape[0] == 3:
            # Convert CHW to HWC (channels last)
            return np.transpose(rgb_data, (1, 2, 0))
        else:
            # Already HWC format
            return rgb_data
    else:
        raise ValueError(f"Unsupported RGB data shape: {rgb_data.shape}")


def get_depth_map_at_index(depth_data: np.ndarray, index: int = 0) -> np.ndarray:
    """Extract depth map from various formats"""
    if len(depth_data.shape) == 3:
        # Format: (height, width, num_images)
        if index >= depth_data.shape[2]:
            raise IndexError(
                f"Index {index} out of range for {depth_data.shape[2]} depth maps"
            )
        return depth_data[:, :, index]
    elif len(depth_data.shape) == 2:
        # Format: (height, width) - single depth map
        return depth_data
    else:
        raise ValueError(f"Unsupported depth data shape: {depth_data.shape}")


class Object3DDetector:
    """3D Object Detector using GroundedSAM and Open3D"""

    def __init__(self, config_path: str = None):
        # Path to the YAML file
        if config_path is None:
            config_path = "../../../../model_runtime/cloud_intelligence/cloud_intelligence/config/grounded_sam.yaml"

        # Read the YAML file
        with open(config_path, "r") as file:
            config = yaml.safe_load(file)

        self.segmenter = GroundedSAMAdapter(config)
        self.camera_intrinsics = None

    def project_2d_to_3d(self, x, y, depth_value):
        if self.camera_intrinsics is None:
            return None

        fx, fy = self.camera_intrinsics["fx"], self.camera_intrinsics["fy"]
        cx, cy = self.camera_intrinsics["ppx"], self.camera_intrinsics["ppy"]

        z = depth_value  # depth already in meters
        x_3d = (x - cx) * z / fx
        y_3d = (y - cy) * z / fy

        return np.array([x_3d, y_3d, z])

    def estimate_3d_bbox_from_mask_o3d(
        self, mask, depth_map, output_dir: str = "images/"
    ):
        """Estimate 3D bbox using Open3D's minimal oriented bounding box"""
        # Convert PIL mask to numpy array
        if hasattr(mask, "convert"):
            mask_array = np.array(mask.convert("L"))
        else:
            mask_array = np.array(mask)

        # Get mask coordinates where mask > 0 (object pixels)
        mask_coords = np.where(mask_array > 0)
        if len(mask_coords[0]) == 0:
            return None

        # Sample depth values only from masked pixels
        mask_depths = depth_map[mask_coords]
        mask_depths = mask_depths[mask_depths > 0]  # Remove invalid depths

        if len(mask_depths) == 0:
            return None

        # Get all 3D points from the mask
        y_coords, x_coords = mask_coords

        # Filter coordinates to match valid depths
        valid_indices = np.arange(len(mask_depths))
        y_coords_valid = y_coords[valid_indices]
        x_coords_valid = x_coords[valid_indices]

        # Project all valid mask pixels to 3D
        points_3d = []
        for i, (x, y, depth) in enumerate(
            zip(x_coords_valid, y_coords_valid, mask_depths)
        ):
            point_3d = self.project_2d_to_3d(x, y, depth)
            if point_3d is not None:
                points_3d.append(point_3d)

        if len(points_3d) < 10:  # Need enough points for meaningful bounding box
            return None

        points_3d = np.array(points_3d)

        # Create Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_3d)

        # Get minimal oriented bounding box
        obb = pcd.get_minimal_oriented_bounding_box()

        # Extract center, extent (dimensions), and rotation matrix
        center = np.array(obb.center)
        extent = np.array(obb.extent)  # dimensions along principal axes
        rotation_matrix = np.array(obb.R)  # 3x3 rotation matrix

        # Get the 8 corners of the oriented bounding box
        corners = np.array(obb.get_box_points())

        # Save combined point cloud and bounding box if output_dir is provided
        if output_dir:
            combined_path = f"{output_dir}pointcloud_with_bbox.ply"
            self._save_combined_ply(points_3d, corners, combined_path)

        return {
            "center": center,
            "dimensions": extent,
            "corners": corners,
            "rotation_matrix": rotation_matrix,
            "mask_pixels": len(points_3d),
            "depth_stats": {
                "min": np.min(mask_depths),
                "max": np.max(mask_depths),
                "median": np.median(mask_depths),
            },
        }

    def detect_3d_objects(
        self, image, depth_map, camera_intrinsics, prompt, output_dir: str = None
    ):
        self.camera_intrinsics = camera_intrinsics

        # Get 2D detections using GroundedSAM
        inputs = {"image": image, "prompt": prompt}
        detections_2d = self.segmenter.infer(inputs)

        # Convert to 3D
        detections_3d = []

        # Handle different possible output formats
        if "text_labels" in detections_2d:
            labels = detections_2d["text_labels"]
        elif "labels" in detections_2d:
            labels = detections_2d["labels"]
        else:
            # Create default labels
            labels = [prompt] * len(detections_2d["boxes"])

        # Get masks from GroundedSAM results
        masks = detections_2d.get("masks", [])

        for i, (box, score) in enumerate(
            zip(
                detections_2d["boxes"],
                detections_2d["scores"],
            )
        ):
            text_label = labels[i] if i < len(labels) else prompt

            # Use Open3D-based mask estimation
            if i < len(masks) and masks[i] is not None:
                bbox_3d = self.estimate_3d_bbox_from_mask_o3d(
                    masks[i], depth_map, output_dir
                )

            if bbox_3d is not None:
                detection_result = {
                    "bbox_2d": box.tolist(),
                    "bbox_3d": bbox_3d,
                    "score": score.item(),
                    "label": text_label,
                }

                # Add mask info if available
                if i < len(masks) and masks[i] is not None:
                    detection_result["mask"] = masks[i]
                    if "mask_pixels" in bbox_3d:
                        detection_result["mask_pixels"] = bbox_3d["mask_pixels"]
                    if "depth_stats" in bbox_3d:
                        detection_result["depth_stats"] = bbox_3d["depth_stats"]

                detections_3d.append(detection_result)

        return detections_3d


def _get_cube_edges_from_corners(corners):
    """
    Get proper cube edges from 8 corners using Open3D's GetBoxPoints() ordering.

    Open3D GetBoxPoints() returns corners in this specific order:
    points[0] = center_ - x_axis - y_axis - z_axis;  // (-, -, -)
    points[1] = center_ + x_axis - y_axis - z_axis;  // (+, -, -)
    points[2] = center_ - x_axis + y_axis - z_axis;  // (-, +, -)
    points[3] = center_ - x_axis - y_axis + z_axis;  // (-, -, +)
    points[4] = center_ + x_axis + y_axis + z_axis;  // (+, +, +)
    points[5] = center_ - x_axis + y_axis + z_axis;  // (-, +, +)
    points[6] = center_ + x_axis - y_axis + z_axis;  // (+, -, +)
    points[7] = center_ + x_axis + y_axis - z_axis;  // (+, +, -)

    This creates two faces with specific connectivity:
    Bottom face (z-): 0,1,7,2 (in cycle order)
    Top face (z+): 3,6,4,5 (in cycle order)
    Vertical edges: 0-3, 1-6, 7-4, 2-5

    Returns exactly 12 edges that form a proper bounding box wireframe.
    """
    edges = [
        # Bottom face (z- face): 0,1,7,2 in cycle
        (0, 1),
        (1, 7),
        (7, 2),
        (2, 0),
        # Top face (z+ face): 3,6,4,5 in cycle
        (3, 6),
        (6, 4),
        (4, 5),
        (5, 3),
        # Vertical edges connecting bottom to top
        (0, 3),
        (1, 6),
        (7, 4),
        (2, 5),
    ]

    return edges


def draw_3d_bbox_on_image(image, detections_3d, camera_intrinsics):
    image_with_3d = image.copy()

    for detection in detections_3d:
        bbox_3d = detection["bbox_3d"]
        label = detection["label"]
        score = detection["score"]
        center = bbox_3d["center"]
        dimensions = bbox_3d["dimensions"]

        # Use oriented corners from PCA if available, otherwise create axis-aligned corners
        if "corners" in bbox_3d and bbox_3d["corners"] is not None:
            # Use the oriented corners from PCA
            corners_3d_world = bbox_3d["corners"]
            # print(f"corners_3d_world: {corners_3d_world}")
        else:
            # Fallback to axis-aligned corners
            dx, dy, dz = dimensions / 2
            cx, cy, cz = center

            corners_3d_world = np.array(
                [
                    [cx - dx, cy - dy, cz - dz],  # 0: bottom-front-left
                    [cx + dx, cy - dy, cz - dz],  # 1: bottom-front-right
                    [cx + dx, cy + dy, cz - dz],  # 2: bottom-back-right
                    [cx - dx, cy + dy, cz - dz],  # 3: bottom-back-left
                    [cx - dx, cy - dy, cz + dz],  # 4: top-front-left
                    [cx + dx, cy - dy, cz + dz],  # 5: top-front-right
                    [cx + dx, cy + dy, cz + dz],  # 6: top-back-right
                    [cx - dx, cy + dy, cz + dz],  # 7: top-back-left
                ]
            )

        # Project 3D corners to 2D
        fx, fy = camera_intrinsics["fx"], camera_intrinsics["fy"]
        cx_cam, cy_cam = camera_intrinsics["ppx"], camera_intrinsics["ppy"]

        corners_2d = []
        for corner in corners_3d_world:
            x_3d, y_3d, z_3d = corner
            if z_3d > 0.01:  # Avoid division by zero
                x_2d = int(fx * x_3d / z_3d + cx_cam)
                y_2d = int(fy * y_3d / z_3d + cy_cam)
                corners_2d.append([x_2d, y_2d])
            else:
                corners_2d.append([0, 0])

        if len(corners_2d) == 8:
            corners_2d = np.array(corners_2d)

            # Proper cube edge detection based on geometric structure
            edges = _get_cube_edges_from_corners(corners_3d_world)

            # Draw all edges with the same color
            color = (0, 255, 0)  # Green for all edges
            for start, end in edges:
                pt1 = tuple(corners_2d[start])
                pt2 = tuple(corners_2d[end])
                cv2.line(image_with_3d, pt1, pt2, color, 2)

            # Draw center point
            center_2d = np.mean(corners_2d, axis=0).astype(int)
            cv2.circle(image_with_3d, tuple(center_2d), 5, (255, 255, 255), -1)

        # Highlight mask region in blue instead of drawing 2D bbox
        if "mask" in detection and detection["mask"] is not None:
            mask = detection["mask"]
            # Convert PIL mask to numpy array
            if hasattr(mask, "convert"):
                mask_array = np.array(mask.convert("L"))
            else:
                mask_array = np.array(mask)

            # Create blue highlight overlay
            mask_overlay = np.zeros_like(image_with_3d)
            mask_overlay[mask_array > 0] = [255, 0, 0]  # Blue in BGR format

            # Fuse mask overlay with original image (30% opacity)
            alpha = 0.3
            image_with_3d = cv2.addWeighted(
                image_with_3d, 1 - alpha, mask_overlay, alpha, 0
            )

            # Add mask contour outline for better visibility
            contours, _ = cv2.findContours(
                mask_array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(
                image_with_3d, contours, -1, (255, 0, 0), 2
            )  # Blue contour
        else:
            # Fallback to 2D bbox if no mask available
            bbox_2d = detection["bbox_2d"]
            x1, y1, x2, y2 = [int(coord) for coord in bbox_2d]
            cv2.rectangle(image_with_3d, (x1, y1), (x2, y2), (255, 255, 0), 1)

        # Add text info - position text based on mask or bbox
        text = f"{label}: {score:.3f}"
        text2 = f"Pos: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})"
        text3 = f"Size: ({dimensions[0]:.2f}, {dimensions[1]:.2f}, {dimensions[2]:.2f})"

        # Find text position from mask or bbox
        if "mask" in detection and detection["mask"] is not None:
            # Use mask bounding box for text position
            mask_array = np.array(detection["mask"].convert("L"))
            y_coords, x_coords = np.where(mask_array > 0)
            text_x, text_y = np.min(x_coords), np.min(y_coords)
        else:
            # Use 2D bbox for text position
            bbox_2d = detection["bbox_2d"]
            text_x, text_y = int(bbox_2d[0]), int(bbox_2d[1])

        cv2.putText(
            image_with_3d,
            text,
            (text_x, text_y - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),  # White text for better visibility
            2,  # Thicker outline
        )
        cv2.putText(
            image_with_3d,
            text,
            (text_x, text_y - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),  # Black text
            1,
        )
        cv2.putText(
            image_with_3d,
            text2,
            (text_x, text_y - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            image_with_3d,
            text2,
            (text_x, text_y - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1,
        )
        cv2.putText(
            image_with_3d,
            text3,
            (text_x, text_y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            image_with_3d,
            text3,
            (text_x, text_y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1,
        )

    return image_with_3d


def process_h5_file(
    detector,
    h5_file_path: str,
    camera_intrinsics: dict,
    prompt: str,
    rgb_dataset: str = "rgb_images",
    depth_dataset: str = "depth_maps",
    output_dir: str = "images/",
):
    """Process H5 file containing RGB images and depth maps for 3D object detection"""
    try:
        # Read RGB and depth data from H5 file
        rgb_data = read_h5_rgb_images(h5_file_path, rgb_dataset)
        depth_data = read_h5_depth_maps(h5_file_path, depth_dataset)

        # Extract RGB image and depth map (single images in this case)
        rgb_image = get_rgb_image_at_index(rgb_data, 0)
        depth_map = get_depth_map_at_index(depth_data, 0)

        # Save the original RGB image
        rgb_display = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"{output_dir}original_rgb_from_h5.jpg", rgb_display)

        # Ensure RGB image is in correct format for GroundedSAM
        if rgb_image.max() <= 1.0:
            # Values are normalized to 0-1, convert to 0-255
            rgb_image = (rgb_image * 255).astype(np.uint8)
        else:
            # Values should already be 0-255
            rgb_image = rgb_image.astype(np.uint8)

        # Convert numpy array to PIL Image for GroundedSAM
        pil_image = Image.fromarray(rgb_image)

        # Perform 3D object detection
        detections_3d = detector.detect_3d_objects(
            pil_image, depth_map, camera_intrinsics, prompt, output_dir
        )

        # Draw 3D bounding boxes if any detections found
        if detections_3d:
            annotated_image = draw_3d_bbox_on_image(
                rgb_image, detections_3d, camera_intrinsics
            )

            # Save annotated result
            output_path = f"{output_dir}3d_bbox_result_h5.jpg"
            cv2.imwrite(output_path, cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

            print(f"Found {len(detections_3d)} objects:")
            for detection in detections_3d:
                center = detection["bbox_3d"]["center"]
                dims = detection["bbox_3d"]["dimensions"]
                base_info = (
                    f"  {detection['label']}: pos=({center[0]:.2f},{center[1]:.2f},{center[2]:.2f}) "
                    f"size=({dims[0]:.2f},{dims[1]:.2f},{dims[2]:.2f}) conf={detection['score']:.3f}"
                )

                # Add mask-based accuracy info if available
                if "mask_pixels" in detection:
                    mask_info = f" [mask: {detection['mask_pixels']} pixels"
                    if "depth_stats" in detection:
                        depth_stats = detection["depth_stats"]
                        mask_info += f", depth: {depth_stats['median']:.2f}m ±{(depth_stats['max'] - depth_stats['min']) / 2:.2f}"

                    # Add Open3D info if available
                    if "rotation_matrix" in detection["bbox_3d"]:
                        mask_info += f", Open3D OBB"

                    mask_info += "]"
                    base_info += mask_info

                print(base_info)
            print(f"Result saved to: {output_path}")
        else:
            print("No objects detected")

        return {
            "detections_3d": detections_3d,
            "annotated_image_path": output_path if detections_3d else None,
            "rgb_shape": rgb_image.shape,
            "depth_shape": depth_map.shape,
        }

    except Exception as e:
        print(f"Error processing H5 file: {e}")
        return None

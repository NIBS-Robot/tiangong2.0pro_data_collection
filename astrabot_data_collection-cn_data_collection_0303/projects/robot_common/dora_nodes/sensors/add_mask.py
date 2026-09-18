"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-30 14:39:49
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-30 14:52:37
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/add_mask.py
Description: Enhanced mask node that works with local annotation interface
"""

import numpy as np
from dora import Node
import json
import pyarrow as pa
import cv2
import os


def create_mask_around_point(mask, x, y, pixel_size=15):
    """Create a pixel_size x pixel_size mask around point (x, y) for 3-channel grayscale mask"""
    height, width = mask.shape[:2]
    half_size = pixel_size // 2

    # Calculate bounds with boundary checking
    y_min = max(0, y - half_size)
    y_max = min(height, y + half_size + 1)
    x_min = max(0, x - half_size)
    x_max = min(width, x + half_size + 1)

    # Set the region to white (255, 255, 255) for grayscale mask in 3 channels
    mask[y_min:y_max, x_min:x_max, :] = 255  # All channels set to 255 (white)

    return mask


def create_mask_from_boundaries(mask, boundaries):
    """Create mask using precise cell boundaries from corner detection"""
    left = int(boundaries["left"])
    top = int(boundaries["top"])
    right = int(boundaries["right"])
    bottom = int(boundaries["bottom"])

    # Ensure boundaries are within image bounds
    height, width = mask.shape[:2]
    left = max(0, left)
    top = max(0, top)
    right = min(width, right)
    bottom = min(height, bottom)

    # Set the cell region to white
    mask[top:bottom, left:right, :] = 255

    return mask


def main():
    node = Node()
    all_points = []
    image_height, image_width = 480, 640
    pixel_size = int(
        os.getenv("PIXEL_SIZE", 15)
    )  # Configurable mask size parameter from env

    print(f"[AddMask] Node started. Mask size: {pixel_size}x{pixel_size} pixels")

    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "image":
                image = event["value"]
                image = image.to_numpy()

                # Update image dimensions from actual image
                shape = event["metadata"]["shape"]
                image = image.reshape(shape)
                image_height, image_width = shape[0], shape[1]

                # Always create a fresh mask (3 channels for mask output)
                mask = np.zeros((image_height, image_width, 3), dtype=np.uint8)

                # Create visualization
                vis_image = image.copy()
                # Create mask overlay for visualization with boxes
                if all_points:  # Only if there are points
                    for i, point in enumerate(all_points):
                        # Reset visualization for subsequent points (i > 0)
                        if i > 0:
                            vis_image = image.copy()
                            mask = np.zeros(
                                (image_height, image_width, 3), dtype=np.uint8
                            )

                        boundaries = None

                        if len(point) == 4:  # [action_type, x, y, boundaries]
                            action_type, px, py, boundaries = point
                        elif (
                            len(point) == 3
                        ):  # [action_type, x, y] or [x, y, boundaries]
                            if isinstance(point[2], dict):  # [x, y, boundaries]
                                px, py, boundaries = point
                                action_type = None
                            else:  # [action_type, x, y]
                                action_type, px, py = point
                        elif len(point) == 2:  # [x, y]
                            px, py = point
                            action_type = None
                        else:
                            continue  # Skip invalid points

                        # Use precise boundaries ONLY for PLACE actions
                        if (
                            action_type == "place"
                            and boundaries
                            and "left" in boundaries
                        ):
                            mask = create_mask_from_boundaries(mask, boundaries)
                            # Get actual cell dimensions for visualization
                            cell_left = int(boundaries["left"])
                            cell_top = int(boundaries["top"])
                            cell_right = int(boundaries["right"])
                            cell_bottom = int(boundaries["bottom"])
                        else:
                            # Use fixed size for PICK actions, manual clicks, or when no boundaries
                            mask = create_mask_around_point(
                                mask, px, py, pixel_size=pixel_size
                            )
                            # Use fixed size for visualization
                            box_size = pixel_size
                            half_size = box_size // 2
                            cell_left, cell_top = px - half_size, py - half_size
                            cell_right, cell_bottom = px + half_size, py + half_size

                        # Draw visualization based on action type
                        if action_type is not None:
                            if action_type == "pick":
                                # Green bounding box rectangle for pick action
                                cv2.rectangle(
                                    vis_image,
                                    (cell_left, cell_top),
                                    (cell_right, cell_bottom),
                                    (0, 255, 0),
                                    1,
                                )
                                # Add center point for reference
                                center_x = (cell_left + cell_right) // 2
                                center_y = (cell_top + cell_bottom) // 2
                                cv2.circle(
                                    vis_image, (center_x, center_y), 2, (0, 255, 0), -1
                                )
                            elif action_type == "place":
                                # Red bounding box rectangle for place action
                                cv2.rectangle(
                                    vis_image,
                                    (cell_left, cell_top),
                                    (cell_right, cell_bottom),
                                    (255, 0, 0),
                                    1,
                                )
                                # Add center point for reference
                                center_x = (cell_left + cell_right) // 2
                                center_y = (cell_top + cell_bottom) // 2
                                cv2.circle(
                                    vis_image, (center_x, center_y), 2, (255, 0, 0), -1
                                )
                        else:
                            if i == 0:
                                # For points without action type, just draw the mask
                                # cv2.circle(vis_image, (px, py), 1, (0, 255, 0), -1)
                                cv2.rectangle(
                                    vis_image,
                                    (cell_left, cell_top),
                                    (cell_right, cell_bottom),
                                    (0, 255, 0),
                                    2,
                                )
                            else:
                                # cv2.circle(vis_image, (px, py), 1, (255, 0, 0), -1)
                                cv2.rectangle(
                                    vis_image,
                                    (cell_left, cell_top),
                                    (cell_right, cell_bottom),
                                    (255, 0, 0),
                                    2,
                                )

                # Send the mask as output (3 channels)
                node.send_output(
                    "mask", pa.array(mask.ravel()), metadata={"shape": shape}
                )
                node.send_output(
                    "image_vis", pa.array(vis_image.ravel()), metadata={"shape": shape}
                )

            elif event["id"] == "uv_data":
                if event["value"]:
                    # Get coordinate data string
                    coord_data_str = event["value"][0].as_py()

                    try:
                        # Parse JSON and get coordinates
                        coord_data = json.loads(coord_data_str)

                        # Get pixel coordinates directly (no need to multiply by image dimensions)
                        x = int(coord_data["intersectionPoint"]["x"])
                        y = int(coord_data["intersectionPoint"]["y"])
                        action_type = coord_data.get("action_type")

                        # Check for enhanced boundary information from corner detection
                        cell_boundaries = coord_data.get("cell_boundaries")
                        precise_boundaries = coord_data.get("precise_boundaries")

                        # Validate coordinates
                        if 0 <= x < image_width and 0 <= y < image_height:
                            # Store point with boundary information if available
                            if action_type is not None:
                                point = [action_type, x, y]
                            else:
                                point = [x, y]

                            # Add boundary information if available
                            if (
                                cell_boundaries
                                and cell_boundaries.get("source") == "corner_detection"
                            ):
                                point.append(cell_boundaries)
                                print(
                                    f"[AddMask] Added point with corner detection boundaries: ({x}, {y})"
                                )
                            elif (
                                precise_boundaries
                                and precise_boundaries.get("source")
                                == "corner_detection"
                            ):
                                point.append(precise_boundaries)
                                print(
                                    f"[AddMask] Added point with precise boundaries: ({x}, {y})"
                                )
                            else:
                                print(
                                    f"[AddMask] Added pixel point {len(all_points) + 1}: ({x}, {y})"
                                )

                            all_points.append(point)
                        else:
                            print(f"[AddMask] Invalid pixel coordinates: ({x}, {y})")

                    except (json.JSONDecodeError, KeyError, ValueError) as e:
                        print(f"[AddMask] Error parsing coordinate data: {e}")

            elif event["id"] == "reset":
                all_points = []
                print("[AddMask] Reset: cleared all points")

            elif event["id"] == "reset_image":
                all_points = []
                print("[AddMask] Reset: cleared all points")

            elif event["id"] == "delete_point":
                pressed = event["value"][0].as_py()
                print(f"[AddMask] Delete point: {pressed}")
                if pressed:
                    if all_points:
                        removed_point = all_points.pop()
                        print(
                            f"[AddMask] Deleted last point: {removed_point} (remaining: {len(all_points)})"
                        )
                    else:
                        print("[AddMask] No points to delete")

            elif event["id"] == "stop":
                break

    print("[AddMask] Node stopped")


if __name__ == "__main__":
    main()

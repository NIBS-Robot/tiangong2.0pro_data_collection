"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-09 17:46:52
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-16 11:17:08
FilePath: /code/projects/robot_learning/robot_learning/dora_node/perception/pix_loc.py
Description: Convert pixel coordinates to physical coordinates using heightmap
"""

from dora import Node
import numpy as np
import pyarrow as pa
import os
import cv2
import threading
import glob

# Load height map
base_heightmap_path = str(os.getenv("HEIGHTMAP_PATH"))

# Get the directory and find newest image
heightmap_dir = base_heightmap_path + "/height"  # Use the path directly as directory
color_dir = base_heightmap_path + "/color"  # Use the path directly as directory

# Create poses directory if it doesn't exist
poses_dir = os.path.join(os.path.dirname(base_heightmap_path), "poses")
os.makedirs(poses_dir, exist_ok=True)
poses_file = os.path.join(poses_dir, "robot_pose.txt")

# Ensure the same parameters as in fused_heightmap.py
# the size therefore should be 240 * 400
bounds = np.array([[0.240, 0.500], [-0.205, 0.228], [0.0, 0.5]])
pix_size = 0.001083


def pixel_to_physical(u, v, height, bounds, pix_size):
    """Convert pixel coordinates to physical coordinates

    Args:
        u, v: Pixel coordinates
        height: Height value at the pixel (raw value)
        bounds: Physical space boundaries [[xmin, xmax], [ymin, ymax], [zmin, zmax]]
        pix_size: Pixel physical size (meters)

    Returns:
        x, y, z: Physical coordinates (meters)
    """
    # Calculate physical coordinates
    x = bounds[0, 0] + u * pix_size
    y = bounds[1, 0] + v * pix_size

    # Unnormalize height value from 0-255 to 0-0.4 meters range
    if isinstance(height, np.uint8) or (
        isinstance(height, np.ndarray) and height.dtype == np.uint8
    ):
        # If the height is in 0-255 range (uint8), unnormalize it
        z = (height / 255.0) * (bounds[2, 1] - bounds[2, 0]) + bounds[2, 0]
    else:
        # If the height is already in the correct range, use it directly
        z = height

    # Convert to mm
    x = x * 1000
    y = y * 1000
    z = z * 1000
    # due to the worksapce
    z -= 30
    return x, y, z


def physical_to_pixel(x, y, bounds, pix_size):
    """Convert physical coordinates to pixel coordinates

    Args:
        x, y, z: Physical coordinates
        bounds: Physical space boundaries [[xmin, xmax], [ymin, ymax], [zmin, zmax]]
        pix_size: Pixel physical size (meters)

    Returns:
        u, v: Pixel coordinates
    """
    # Calculate pixel coordinates
    u = (x - bounds[0, 0]) / pix_size
    v = (y - bounds[1, 0]) / pix_size

    return u, v


# Start visualization in a separate thread
def start_visualization():
    # Load color image
    color_img = cv2.imread(color_path)
    height_img = cv2.imread(heightmap_path, cv2.IMREAD_GRAYSCALE)
    print(f"[PixLoc] Height image: {height_img}")
    # Count non-zero values in height image
    if height_img is not None:
        non_zero_count = np.count_nonzero(height_img)
        total_pixels = height_img.size
        print(f"[PixLoc] Number of non-zero height values: {non_zero_count}")
        print(f"[PixLoc] Total pixels: {total_pixels}")
        print(
            f"[PixLoc] Percentage of non-zero pixels: {(non_zero_count / total_pixels) * 100:.2f}%"
        )

    if color_img is not None and height_img is not None:
        # 设置窗口
        cv2.namedWindow("Color Map", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Depth Map", cv2.WINDOW_NORMAL)

        # Set larger window sizes (width, height)
        cv2.resizeWindow("Color Map", 800, 600)
        cv2.resizeWindow("Depth Map", 800, 600)

        # 显示颜色图
        cv2.imshow("Color Map", color_img)

        # 创建彩色编码的深度图用于可视化
        depth_colored = cv2.applyColorMap(height_img, cv2.COLORMAP_JET)
        cv2.imshow("Depth Map", depth_colored)

        print("[PixLoc] Press any key to continue...")
        cv2.waitKey(0)
    else:
        print("Error: Could not load images for visualization")


# Find newest image in each directory
heightmap_path = max(
    glob.glob(os.path.join(heightmap_dir, "*.png")),
    key=os.path.getctime,
    default=base_heightmap_path,
)
color_path = max(
    glob.glob(os.path.join(color_dir, "*.png")),
    key=os.path.getctime,
    default=base_heightmap_path,
)
# Start visualization if both images exist
if os.path.exists(color_path) and os.path.exists(heightmap_path):
    vis_thread = threading.Thread(target=start_visualization)
    vis_thread.daemon = True  # Thread will exit when main program exits
    vis_thread.start()

# load heightmap
if os.path.exists(heightmap_path):
    print(f"[PixLoc] Loading heightmap from: {heightmap_path}")
    height_image = cv2.imread(
        heightmap_path, cv2.IMREAD_ANYDEPTH
    )  # Use ANYDEPTH to preserve the original depth values
    if height_image is not None:
        print(
            f"[PixLoc] Heightmap loaded, shape: {height_image.shape}, dtype: {height_image.dtype}"
        )
        print(
            f"[PixLoc] Heightmap min: {np.min(height_image)}, max: {np.max(height_image)}"
        )

        # Check if we need to normalize the height map
        if height_image.dtype == np.uint8:
            # It's already in 0-255 range, no need to normalize
            print(f"[PixLoc] Height map is already in 0-255 range (uint8)")
        else:
            # For other data types, check if normalization is needed
            print(
                f"[PixLoc] Height map has non-uint8 format, will unnormalize to physical heights during processing"
            )
    else:
        print(f"[PixLoc] ERROR: Failed to load heightmap from {heightmap_path}")
        height_image = None
else:
    print(f"[PixLoc] ERROR: Heightmap file not found: {heightmap_path}")
    height_image = None

node = Node()
pick = False
place = False
action_before = None
# main loop
for event in node:
    if event["id"] == "stop":
        cv2.destroyAllWindows()
        break

    elif event["id"] == "ee_pose":
        ee_pose = event["value"].to_numpy(zero_copy_only=False)

    elif event["id"] == "prepare_grasp":
        initial_pose = np.append(ee_pose, 0.0)
        prepare_pose = np.array([500, -50, 500, 3.1415926, 0, 0, 0])
        action_before = prepare_pose.copy()
        action = np.array([initial_pose, prepare_pose])
        # Send in the format expected by action_buffer_node.py's action_pred handler
        event["metadata"]["is_valid"] = True
        event["metadata"]["action_step"] = 2  # Exactly 2 steps
        print(f"[PixLoc] Action: {action}")
        node.send_output(
            "action",
            pa.array(action.ravel().tolist(), type=pa.float64()),
            metadata=event["metadata"],
        )

    # uv_data is the pixel coordinates of the object to be picked
    elif event["id"] == "uv_data":
        # Process UV coordinates, convert to physical coordinates
        uv_data = event["value"].to_numpy(zero_copy_only=False)[0]
        if isinstance(uv_data, str) and " " in uv_data:
            try:
                values = uv_data.strip().split()
                u, v, z, gripper_position = (
                    int(values[0]),
                    int(values[1]),
                    int(values[2]),
                    int(values[3]),
                )
                if gripper_position == 0:
                    pick = False
                    place = True
                else:
                    pick = True
                    place = False
                theta = float(values[4])
                print(f"[PixLoc] Received UV coordinates: ({u}, {v}, {theta})")
            except (ValueError, IndexError):
                print(f"[PixLoc] WARNING: Invalid UV coordinates format: {uv_data}")
                u, v, z, gripper_position, theta = None, None, None, None, None

        if (
            height_image is not None
            and u is not None
            and v is not None
            and 0 <= v < height_image.shape[0]
            and 0 <= u < height_image.shape[1]
        ):
            # Get the height value at this pixel
            height_value = height_image[v, u]
            print(f"[PixLoc] Height value: {height_value}")
            # Convert to physical coordinates
            x, y, _ = pixel_to_physical(u, v, height_value, bounds, pix_size)
            print(f"[PixLoc] Physical coordinates: ({x:.4f}, {y:.4f}, {z:.4f})")

            # gripper to ee height
            # z += 120

            print(
                f"[PixLoc] Pixel ({u}, {v}) with height {height_value} -> Physical coordinates: ({x:.4f}, {y:.4f}, {z:.4f})"
            )

            # Send physical coordinates
            physical_coords = np.array([x, y, z], dtype=np.float32)
            node.send_output("physical_coords", pa.array(physical_coords))
            initial_pose = np.append(ee_pose, action_before[6])
            roll, pitch, yaw = ee_pose[3:6]
            target_pose = np.array([x, y, z, 3.1415926, 0, theta, gripper_position])
            action_before = target_pose.copy()
            action = np.array([initial_pose, target_pose])
            # Send in the format expected by action_buffer_node.py's action_pred handler
            event["metadata"]["is_valid"] = True
            event["metadata"]["action_step"] = 2  # Exactly 2 steps
            print(f"[PixLoc] Action: {action}")
            node.send_output(
                "action",
                pa.array(action.ravel().tolist(), type=pa.float64()),
                metadata=event["metadata"],
            )
        else:
            print(
                f"[PixLoc] WARNING: Invalid pixel coordinates or heightmap not loaded"
            )

    elif event["id"] == "save_robot_pose":
        print(f"[PixLoc] Current Robot pose: {ee_pose}")
        # save robot pose to file
        if pick:
            with open(poses_file, "a") as f:  # Changed from "w" to "a" for append
                f.write("p0" + str(ee_pose) + "\n")
            pick = False
        elif place:
            with open(poses_file, "a") as f:  # Changed from "w" to "a" for append
                f.write("p1" + str(ee_pose) + "\n")
            place = False
        print(f"[PixLoc] Robot pose saved to {poses_file}")

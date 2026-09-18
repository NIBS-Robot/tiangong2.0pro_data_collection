"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-08 19:30:53
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-12 17:04:24
FilePath: /code/projects/robot_learning/robot_learning/dora_node/perception/fused_heightmap.py
Description: dora node for fused heightmap
"""

from dora import Node
from robot_common.utils.fused_heightmap import get_fused_heightmap
import numpy as np
import pyarrow as pa
import os
import cv2
import time


def load_hand_eye_calibration(file_path):
    """Load hand-eye calibration from a file"""

    # Check if file exists
    if not os.path.exists(file_path):
        print(f"[CalibrationNode] Hand-eye calibration file not found: {file_path}")
        return False

    # Load calibration data
    import json

    with open(file_path, "r") as f:
        hand_eye_data = json.load(f)

    # Set calibration parameters for JSON format
    try:
        # here the unit is meter
        camera_to_ee = np.array(hand_eye_data["transformation_matrix"])
        camera_to_ee[:3, 3] = camera_to_ee[:3, 3] * 1000  # convert to mm
        intrinsic_matrix = np.array(hand_eye_data["camera_matrix"])
        distortion_coefficients = np.array(hand_eye_data["distortion_coefficients"])
        print(f"[CalibrationNode] Camera to end-effector: {camera_to_ee}")
        print(f"[CalibrationNode] Intrinsic matrix: {intrinsic_matrix}")
        print(f"[CalibrationNode] Distortion coefficients: {distortion_coefficients}")
    except Exception as e:
        print(f"[CalibrationNode] Error loading hand-eye calibration: {e}")
        return False
    config = {
        "intrinsics": intrinsic_matrix,
        "distortion_coefficients": distortion_coefficients,
        "camera_to_ee": camera_to_ee,
    }
    return config


def pose_to_matrix(pose):
    """Convert a 6D pose [x, y, z, roll, pitch, yaw] to a 4x4 transformation matrix"""
    x, y, z, roll, pitch, yaw = pose[:6]

    # Create rotation matrix from Euler angles
    Rx = np.array(
        [[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]
    )

    Ry = np.array(
        [
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)],
        ]
    )

    Rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    )

    # Combine rotations
    R = np.dot(Rz, np.dot(Ry, Rx))

    # Create transformation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]

    return T


hand_eye_calibration_file = str(os.getenv("HAND_EYE_CALIBRATION_PATH"))
print(f"[FusedHeightmap] Hand-eye calibration file: {hand_eye_calibration_file}")

base_config = None
if os.path.exists(hand_eye_calibration_file):
    base_config = load_hand_eye_calibration(hand_eye_calibration_file)

node = Node()
color_list = []
depth_list = []
configs_list = []


# 添加鼠标回调函数，用于显示像素坐标和值
def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        # 获取图像字典
        images = param
        color_map = images.get("color", None)
        height_map = images.get("height", None)

        # 打印像素坐标
        print(f"[FusedHeightmap] Pixel coordinates: ({x}, {y})")

        # 打印颜色图像像素值
        if (
            color_map is not None
            and 0 <= y < color_map.shape[0]
            and 0 <= x < color_map.shape[1]
        ):
            if len(color_map.shape) == 3:  # 彩色图像
                pixel_value = color_map[y, x]
                print(f"[FusedHeightmap] Color value at ({x}, {y}): {pixel_value}")
            else:  # 灰度图像
                pixel_value = color_map[y, x]
                print(f"[FusedHeightmap] Color value at ({x}, {y}): {pixel_value}")

        # 打印高度图像素值
        if (
            height_map is not None
            and 0 <= y < height_map.shape[0]
            and 0 <= x < height_map.shape[1]
        ):
            height_value = height_map[y, x]
            print(f"[FusedHeightmap] Height value at ({x}, {y}): {height_value}")

            # 转换像素坐标到物理坐标（如果有bounds和pix_size）
            if "bounds" in images and "pix_size" in images:
                bounds = images["bounds"]
                pix_size = images["pix_size"]

                # 计算物理坐标 (假设图像原点在左上角，物理坐标原点在bounds的最小值处)
                physical_x = bounds[0, 0] + x * pix_size
                physical_y = bounds[1, 0] + y * pix_size
                physical_z = height_value  # 高度值

                print(
                    f"[FusedHeightmap] Physical coordinates: ({physical_x:.4f}, {physical_y:.4f}, {physical_z:.4f}) meters"
                )


for event in node:
    if event["id"] == "stop":
        break
    elif event["id"] == "image":
        image = event["value"].to_numpy(zero_copy_only=False)
        image = image.reshape(event["metadata"]["shape"])
        # # Crop the image to remove edge artifacts
        # h, w = image.shape[:2]
        # crop_h = 220
        # crop_w = 0
        # image = image[0 : h - crop_h, crop_w : w - crop_w]

    elif event["id"] == "depth":
        depth_image = event["value"].to_numpy(zero_copy_only=False)
        # 创建depth_image的可写副本
        depth_image = depth_image.copy()
        # filter out the depth image
        depth_image[depth_image < 0.1] = 0.0
        depth_image[depth_image > 0.5] = 0.0

        depth_image = depth_image.reshape(event["metadata"]["shape"])
        # # Crop the depth image to remove edge artifacts
        # h, w = depth_image.shape[:2]
        # crop_h = 220
        # crop_w = 0
        # depth_image = depth_image[0 : h - crop_h, crop_w : w - crop_w]

        depth_processed = depth_image.copy()

        # morphological operation
        # create a binary mask (valid depth region)
        valid_mask = (depth_processed > 0).astype(np.uint8)

        # apply open operation to remove small noise
        kernel = np.ones((5, 5), np.uint8)
        valid_mask = cv2.morphologyEx(valid_mask, cv2.MORPH_OPEN, kernel)

        # apply close operation to fill small holes
        valid_mask = cv2.morphologyEx(valid_mask, cv2.MORPH_CLOSE, kernel)

        # apply mask to the original depth image
        depth_processed = depth_processed * valid_mask

        # use the processed depth image
        depth_image = depth_processed

    elif event["id"] == "ee_pose":
        # Get the end effector pose
        ee_pose_array = event["value"].to_numpy(zero_copy_only=False)
        ee_pose_matrix = pose_to_matrix(ee_pose_array)
        camera_to_base = ee_pose_matrix @ base_config["camera_to_ee"]
        camera_to_base[:3, 3] = camera_to_base[:3, 3] / 1000.0  # convert to meter

    elif event["id"] == "capture":
        # append the image, depth image, and config to the lists
        color_list.append(image)
        print(f"[FusedHeightmap] image shape: {image.shape}")
        depth_list.append(depth_image)
        print(f"[FusedHeightmap] depth_image shape: {depth_image.shape}")
        print(f"[FusedHeightmap] color_list: {len(color_list)}")
        print(f"[FusedHeightmap] depth_list: {len(depth_list)}")

        # 调整相机内参以匹配裁剪后的图像
        # 当裁剪图像时，主点(cx, cy)需要相应调整

        if base_config:
            # Create a new config dictionary for this view
            adjusted_intrinsics = np.array(base_config["intrinsics"]).copy()
            # adjusted_intrinsics[0, 2] = adjusted_intrinsics[0, 2] - crop_w / 2
            # adjusted_intrinsics[1, 2] = adjusted_intrinsics[1, 2] - crop_h / 2
            print(f"[FusedHeightmap] adjusted_intrinsics: {adjusted_intrinsics}")

            if base_config:
                # Create a new config dictionary for this view
                config = {
                    "intrinsics": adjusted_intrinsics,
                    "extrinsics": camera_to_base,
                    "distortion_coefficients": base_config["distortion_coefficients"],
                }
            print(f"[FusedHeightmap] extrinsics: {camera_to_base}")
            # print(f"[FusedHeightmap] extrinsics: {config['extrinsics']}")
            configs_list.append(config)  # Make a copy to ensure each config is unique

    elif event["id"] == "fused_heightmap":
        obs = {"color": color_list, "depth": depth_list}

        # # the size therefore should be 240 * 400
        # bounds = np.array([[0.22, 0.485], [-0.2208, 0.2208], [0.0, 0.4]])
        # pix_size = 0.001104167

        # the size therefore should be 240 * 400
        bounds = np.array([[0.240, 0.500], [-0.205, 0.228], [0.0, 0.5]])
        pix_size = 0.001083
        crop_w = 0
        crop_h = 220

        # Pass the list of configs to get_fused_heightmap
        cmap, hmap = get_fused_heightmap(
            obs, configs_list, bounds, pix_size, crop_w, crop_h
        )

        # Debug information
        print(f"[FusedHeightmap] Color map shape: {cmap.shape}, dtype: {cmap.dtype}")
        print(f"[FusedHeightmap] Color map min: {np.min(cmap)}, max: {np.max(cmap)}")
        print(f"[FusedHeightmap] Height map shape: {hmap.shape}, dtype: {hmap.dtype}")
        print(f"[FusedHeightmap] Height map min: {np.min(hmap)}, max: {np.max(hmap)}")
        print(f"[FusedHeightmap] Using Z bounds: {bounds[2, 0]} to {bounds[2, 1]}")

        # Check if images are valid
        if cmap.size == 0 or np.max(cmap) == np.min(cmap):
            print("[FusedHeightmap] WARNING: Color map is empty or constant!")
        if hmap.size == 0 or np.max(hmap) == np.min(hmap):
            print("[FusedHeightmap] WARNING: Height map is empty or constant!")

        # Make sure color map is in the right format (BGR for OpenCV)
        if len(cmap.shape) == 2:  # If grayscale
            print(f"[FusedHeightmap] cmap is grayscale")
            cmap_to_save = cmap.copy()
        elif cmap.dtype == np.float32 or cmap.dtype == np.float64:  # If float values
            print(f"[FusedHeightmap] cmap is float")
            cmap_to_save = (cmap * 255).astype(np.uint8)
        else:
            print(f"[FusedHeightmap] cmap is RGB")
            cmap_to_save = cmap.copy()

        # if the color map is RGB, convert it to BGR
        if len(cmap_to_save.shape) == 3 and cmap_to_save.shape[2] == 3:
            print(f"[FusedHeightmap] cmap is RGB, convert to BGR")
            cmap_to_save = cv2.cvtColor(cmap_to_save, cv2.COLOR_RGB2BGR)

        # Save the color map
        save_color_dir = "./heightmap/test/color"  # Save to current directory
        save_height_dir = "./heightmap/test/height"  # Save to current directory
        os.makedirs(save_color_dir, exist_ok=True)
        os.makedirs(save_height_dir, exist_ok=True)
        timestamp = int(time.time())

        # Save color map
        color_map_path = os.path.join(save_color_dir, f"color_map_{timestamp}.png")
        cv2.imwrite(color_map_path, cmap_to_save)
        print(f"[FusedHeightmap] Saved color map to {color_map_path}")

        # normalize the height map to 0-255 range based on bounds[2]
        # 使用物理深度范围(bounds[2])进行归一化，而不是基于heightmap自身的最大最小值
        z_min, z_max = bounds[2, 0], bounds[2, 1]

        # 限制heightmap中的值在物理范围内
        hmap_clipped = np.clip(hmap, 0, z_max - z_min)

        # 使用物理范围归一化到0-255
        if z_max > z_min:  # 确保有效的深度范围
            # 线性映射: [0, z_max-z_min] -> [0, 255]
            hmap_normalized = ((hmap_clipped) / (z_max - z_min) * 255).astype(np.uint8)
            print(
                f"[FusedHeightmap] Normalized using physical Z range: {z_min} to {z_max}"
            )
        else:
            # 如果物理范围无效，则使用传统方法
            hmap_normalized = cv2.normalize(hmap, None, 0, 255, cv2.NORM_MINMAX).astype(
                np.uint8
            )
            print(
                "[FusedHeightmap] WARNING: Invalid Z bounds, using min-max normalization instead"
            )

        # Save height map
        height_map_path = os.path.join(save_height_dir, f"height_map_{timestamp}.png")
        cv2.imwrite(height_map_path, hmap_normalized)
        print(f"[FusedHeightmap] Saved height map to {height_map_path}")

        # 使用cv2.imshow显示图像，并注册鼠标回调
        # 创建一个副本用于显示
        cmap_display = cmap_to_save.copy()
        hmap_display = cv2.applyColorMap(
            hmap_normalized, cv2.COLORMAP_JET
        )  # 为高度图添加伪彩色

        # 创建图像字典，传递给鼠标回调函数
        images_dict = {
            "color": cmap_to_save,
            "height": hmap_normalized,  # 使用原始高度图
            "bounds": bounds,
            "pix_size": pix_size,
        }

        # # 设置窗口和鼠标回调
        # cv2.namedWindow("Color Map", cv2.WINDOW_NORMAL)
        # cv2.setMouseCallback("Color Map", mouse_callback, images_dict)

        # cv2.namedWindow("Height Map", cv2.WINDOW_NORMAL)
        # cv2.setMouseCallback("Height Map", mouse_callback, images_dict)

        # # 显示图像
        # cv2.imshow("Color Map", cmap_display)
        # cv2.imshow("Height Map", hmap_display)

        # # 等待按键
        # print("[FusedHeightmap] Press any key to continue, or 'q' to quit...")
        # key = cv2.waitKey(0)
        # if key == ord("q"):
        #     cv2.destroyAllWindows()
        # else:
        #     cv2.destroyAllWindows()
        # Publish the maps
        # 修复维度匹配问题 - 确保hmap有正确的维度用于拼接
        if len(hmap.shape) == 2:  # 如果hmap是2D，添加一个维度
            hmap_for_concat = hmap[..., np.newaxis]  # (H, W) -> (H, W, 1)
        else:
            hmap_for_concat = hmap

        print(
            f"[FusedHeightmap] Before concat - cmap_to_save shape: {cmap_to_save.shape}, hmap shape: {hmap_for_concat.shape}"
        )

        # 使用axis=2进行通道拼接，而不是axis=1
        combined_map = np.concatenate([cmap_to_save, hmap_for_concat], axis=2)

        print(f"[FusedHeightmap] Combined map shape: {combined_map.shape}")

        node.send_output(
            "combined_map",
            pa.array(combined_map.ravel()),
            metadata={"shape": combined_map.shape},
        )

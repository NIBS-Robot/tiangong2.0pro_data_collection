# Copyright (c) 2021-2024, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

# 首先启动SimulationApp，避免模块导入冲突
from isaacsim import SimulationApp

# 在SimulationApp启动后导入其他模块
import numpy as np
import cv2



class XR1CameraSystem:

    USD_PATH = "/home/ubuntu/connor_ws/IsaacSim_ws/restaurant.usd"
    CHEST_CAMERA_PRIM_PATH = "/World/astrabot_xr1/base_footprint_link/Owl/camera"
    ZED_LEFT_CAMERA_PRIM_PATH = "/World/astrabot_xr1/base_footprint_link/ZED_X/base_link/ZED_X/CameraLeft"
    ZED_RIGHT_CAMERA_PRIM_PATH = "/World/astrabot_xr1/base_footprint_link/ZED_X/base_link/ZED_X/CameraRight"
    WRIST_LEFT_CAMERA_PRIM_PATH = "/World/astrabot_xr1/left_arm_7_link/SG2_AR0233C_5200_G2A_H100F1A/SG2_AR0233C_5200_G2A_H100F1A_01"
    WRIST_RIGHT_CAMERA_PRIM_PATH = "/World/astrabot_xr1/right_arm_7_link/SG2_AR0233C_5200_G2A_H100F1A/SG2_AR0233C_5200_G2A_H100F1A_01"


    TARGET_WIDTH = 640
    TARGET_HEIGHT = 480
    OWL_RAW_WIDTH = 640
    OWL_RAW_HEIGHT = 640

    def __init__(self, headless=False):
        # 检查是否已经有SimulationApp实例
        if not hasattr(self, 'simulation_app'):
            self.simulation_app = SimulationApp({"headless": headless})

        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.sensors.camera import Camera

        # 清除之前的World实例
        World.clear_instance()

        # 检查USD文件是否存在
        import os
        if not os.path.exists(self.USD_PATH):
            print(f"Warning: USD file not found at {self.USD_PATH}")
            print("Please check the USD_PATH in the class configuration.")
            return

        # 加载USD场景
        try:
            omni.usd.get_context().open_stage(self.USD_PATH)
        except Exception as e:
            print(f"Error loading USD file: {e}")
            return

        # 创建World实例
        self.my_world = World(stage_units_in_meters=1.0)

        # 等待USD加载完成
        self.my_world.reset()

        # 相机配置 - 使用chest_camera
        self.camera_configs = [
            ("chest_camera", self.CHEST_CAMERA_PRIM_PATH, (self.TARGET_WIDTH, self.TARGET_HEIGHT)),
            ("zed_left_camera", self.ZED_LEFT_CAMERA_PRIM_PATH, (self.TARGET_WIDTH, self.TARGET_HEIGHT)),
            ("zed_right_camera", self.ZED_RIGHT_CAMERA_PRIM_PATH, (self.TARGET_WIDTH, self.TARGET_HEIGHT)),
            ("wrist_left_camera", self.WRIST_LEFT_CAMERA_PRIM_PATH, (self.TARGET_WIDTH, self.TARGET_HEIGHT)),
            ("wrist_right_camera", self.WRIST_RIGHT_CAMERA_PRIM_PATH, (self.TARGET_WIDTH, self.TARGET_HEIGHT)),
        ]

        self.cameras = []
        for name, prim_path, res in self.camera_configs:
            try:
                cam = Camera(
                    prim_path=prim_path,
                    frequency=20,
                    resolution=res,
                )
                cam.initialize()
                self.cameras.append((name, cam, res))
                print(f"Successfully initialized camera: {name}")
            except Exception as e:
                print(f"Warning: Failed to initialize camera {name}: {e}")
                continue

        self.window_names = [name for name, _, _ in self.cameras]
        self._reset_needed = False
        self._step_count = 0

    def step(self):
        """推进仿真一步"""
        self.my_world.step(render=True)
        if self.my_world.is_stopped() and not self._reset_needed:
            self._reset_needed = True
        if self.my_world.is_playing():
            if self._reset_needed:
                self.my_world.reset()
                self._reset_needed = False
        self._step_count += 1

    def get_camera(self, name=None):
        """
        获取所有相机或指定相机的图像数据（BGR格式，分辨率为640x480）。
        返回: 
            - dict: {camera_name: image(np.ndarray)} 如果name为None
            - np.ndarray: 单个相机的图像
            - None: 如果未获取到图像
        """
        images = {}
        for cam_name, cam, res in self.cameras:
            try:
                rgba_data = cam.get_rgba()
                if rgba_data is None or rgba_data.size == 0:
                    images[cam_name] = None
                    continue

                # 只取RGB通道
                if len(rgba_data.shape) == 3:
                    camera_image = rgba_data[:, :, :3]
                elif len(rgba_data.shape) == 1:
                    n_pixels = rgba_data.size // 4
                    width, height = res
                    if n_pixels == width * height:
                        camera_image = rgba_data.reshape(height, width, 4)[:, :, :3]
                    else:
                        side = int(np.sqrt(n_pixels))
                        if side * side * 4 == rgba_data.size:
                            camera_image = rgba_data.reshape(side, side, 4)[:, :, :3]
                        else:
                            images[cam_name] = None
                            continue
                else:
                    images[cam_name] = None
                    continue

                if camera_image is None or camera_image.size == 0:
                    images[cam_name] = None
                    continue
                if camera_image.shape[0] == 0 or camera_image.shape[1] == 0:
                    images[cam_name] = None
                    continue

                # 特殊处理Owl Camera: 640x640 -> 640x480（缩放+加黑边）
                if cam_name == "Owl Camera":
                    src_h, src_w = camera_image.shape[:2]
                    scale = min(self.TARGET_WIDTH / src_w, self.TARGET_HEIGHT / src_h)
                    new_w = int(src_w * scale)
                    new_h = int(src_h * scale)
                    resized = cv2.resize(camera_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    canvas = np.zeros((self.TARGET_HEIGHT, self.TARGET_WIDTH, 3), dtype=resized.dtype)
                    y_offset = (self.TARGET_HEIGHT - new_h) // 2
                    x_offset = (self.TARGET_WIDTH - new_w) // 2
                    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w, :] = resized
                    save_image = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
                else:
                    save_image = cv2.cvtColor(camera_image, cv2.COLOR_RGB2BGR)
                images[cam_name] = save_image
            except Exception as e:
                images[cam_name] = None
                continue

        if name is None:
            return images
        else:
            return images.get(name, None)

    def close(self):
        """关闭仿真和所有窗口"""
        for name in self.window_names:
            try:
                cv2.destroyWindow(name)
            except Exception:
                pass
        self.simulation_app.close()

    def show_all_cameras(self):
        """
        实时显示所有相机画面，按q退出。主要用于调试。
        """
        while self.simulation_app.is_running():
            self.step()
            images = self.get_camera()
            for name, img in images.items():
                if img is not None:
                    cv2.imshow(name, img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("User requested to close all camera windows.")
                break
        self.close()

# 用法示例（调试/单独运行时可用）
if __name__ == "__main__":
    xr1_cam = XR1CameraSystem(headless=False)
    xr1_cam.show_all_cameras()

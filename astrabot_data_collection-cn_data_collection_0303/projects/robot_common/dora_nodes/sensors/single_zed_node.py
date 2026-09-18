# """
# Author: Zhexin Shen jefferyshen1015@gmail.com
# Date: 2025-05-14 11:14:12
# LastEditors: C.C che.chen@quantgroup.com
# LastEditTime: 2025-06-06 15:15:02
# FilePath: /code_cc/projects/robot_learning/robot_learning/dora_node/sensors/single_zed_node.py
# Description:

# """
# # uncomment this if you need to use numpy in your mamba environment
# # numpy version should be 1.26.4, version that higher than this will cause issues in zed sdk

# # import sysconfig
# # import sys

# import os
# import time
# from dora import Node

# # from statistics import mean
# import cv2
# from datetime import datetime
# from robot_common.utils.dora import DoraImageCodec, RGB8

# # from robot_common.robot_setups import RobotSetupConfig
# # from robot_common.constants import OBS_IMAGE_PREFIX
# import pyarrow as pa
# import json

# # from robot_runtime.dora import (
# #     DoraNodeChild,
# #     PythonSource,
# #     NodeInput,
# #     NodeOutput,
# #     TimerOutput,
# # )


# # class SingleZedNode(DoraNodeChild):
# #     def _source(self):
# #         return PythonSource(module="robot_common.dora_nodes.sensors.single_zed_node")

# #     def _inputs(self):
# #         return [
# #             NodeInput(name="tick", data_type="timer").with_source(
# #                 TimerOutput(interval="millis/33")
# #             ),
# #             NodeInput(name="episode_status"),
# #             NodeInput(name="stop"),
# #         ]

# #     def _outputs(self):
# #         self.left_eye = NodeOutput(data_type="image", name="left_image")
# #         self.right_eye = NodeOutput(data_type="image", name="right_image")
# #         return [
# #             self.left_eye,
# #             self.right_eye,
# #             NodeOutput(data_type="image", name="raw_left_image"),
# #             NodeOutput(data_type="image", name="raw_right_image"),
# #         ]

# #     # TODO: config


# def main():
#     import pyzed.sl as sl

#     # numpy_path_in_mamba = sysconfig.get_paths()["purelib"]
#     # sys.path.insert(0, numpy_path_in_mamba)
#     cv2.setNumThreads(1)

#     # -------------------------------------------------------------------------
#     # Environment Variables and Dynamic Configuration
#     # -------------------------------------------------------------------------

#     # def parse_node_id_and_get_config():
#     #     """
#     #     Parse NODE_ID environment variable to extract robot type and observation key,
#     #     then get the corresponding configuration from robot setup.

#     #     Expected NODE_ID format: {robot_type}_{observation_key}
#     #     e.g., "xarm_dual_observation_images_left_eye"

#     #     Returns:
#     #         tuple: (IMAGE_WIDTH, IMAGE_HEIGHT, FPS) from robot config
#     #     """
#     #     node_id = os.getenv("NODE_ID", "")

#     #     # Default fallback values
#     #     default_width, default_height, default_fps = 640, 480, 30

#     #     if not node_id:
#     #         print("[WARN] NODE_ID not set, using default camera configuration")
#     #         return default_width, default_height, default_fps

#     #     try:
#     #         # Parse NODE_ID to extract robot type and observation key
#     #         # Expected format: {robot_type}_{observation_key}
#     #         # e.g., "xarm_dual_observation_images_left_eye"

#     #         # Find the robot type by looking for known robot types
#     #         known_robot_types = ["xarm_dual", "xarm_wsg", "xarm_mobile_dual", "xarm_mobile_dual_mask", "evt1c_arm"]
#     #         robot_type = None
#     #         observation_key = None

#     #         for rt in known_robot_types:
#     #             if node_id.startswith(rt + "_"):
#     #                 robot_type = rt
#     #                 observation_key = node_id[len(rt) + 1:]  # Remove robot_type + "_"
#     #                 break

#     #         if not robot_type or not observation_key:
#     #             print(f"[WARN] Could not parse NODE_ID '{node_id}', using default camera configuration")
#     #             return default_width, default_height, default_fps

#     #         # Get robot setup configuration
#     #         robot_setup_config = RobotSetupConfig.get_task_config(robot_type)

#     #         # Look for the observation key in sensor features
#     #         sensor_features = robot_setup_config.sensor_features

#     #         if observation_key in sensor_features:
#     #             feature_meta = sensor_features[observation_key]
#     #             height, width, channels = feature_meta.shape  # Shape is (height, width, channels)
#     #             fps = feature_meta.fps

#     #             print(f"[INFO] Loaded camera config from robot setup '{robot_type}':")
#     #             print(f"  Observation key: {observation_key}")
#     #             print(f"  Resolution: {width}x{height}")
#     #             print(f"  FPS: {fps}")

#     #             return width, height, fps
#     #         else:
#     #             print(f"[WARN] Observation key '{observation_key}' not found in robot config '{robot_type}'")
#     #             print(f"  Available keys: {list(sensor_features.keys())}")
#     #             return default_width, default_height, default_fps

#     #     except Exception as e:
#     #         print(f"[ERROR] Failed to parse robot config from NODE_ID '{node_id}': {e}")
#     #         return default_width, default_height, default_fps

#     # # Get dynamic configuration from robot setup
#     # IMAGE_WIDTH, IMAGE_HEIGHT, FPS = parse_node_id_and_get_config()

#     # Other environment variables
#     IMAGE_WIDTH = int(os.getenv("IMAGE_WIDTH", "640"))
#     IMAGE_HEIGHT = int(os.getenv("IMAGE_HEIGHT", "480"))
#     FPS = int(os.getenv("FPS", "30"))  # Changed to match our config

#     CAMERA_ID = os.getenv("SERIAL_NUMBER", None)
#     output_dir = os.getenv("OUTPUT_DIR", "svo2_data/")
#     os.makedirs(output_dir, exist_ok=True)
#     bitrate = int(os.getenv("BITRATE", "2500"))
#     enable_recording_svo2 = int(os.getenv("ENABLE_RECORDING_SVO2", "0"))

#     # Auto-exposure
#     ENABLE_AUTO_EXPOSURE = bool(int(os.getenv("ENABLE_AUTO_EXPOSURE", "1")))
#     COLOR_EXPOSURE = int(
#         os.getenv("COLOR_EXPOSURE", "100")
#     )  # For manual exposure if auto is disabled

#     # (ZED does not have a separate depth exposure, so this may be ignored)
#     DEPTH_EXPOSURE = int(os.getenv("DEPTH_EXPOSURE", "100"))

#     # Visualization
#     VISUALIZE = bool(int(os.getenv("VISUALIZE", "0")))
#     # VISUALIZE_DEPTH = bool(int(os.getenv("VISUALIZE_DEPTH", "0")))
#     # DEPTH_FILTER = bool(int(os.getenv("DEPTH_FILTER", "1")))

#     # A simplified map of resolution strings to ZED resolution enums
#     ZED_RESOLUTION_STR = os.getenv(
#         "ZED_RESOLUTION", "HD720"
#     ).upper()  # Changed to HD720 to match our config
#     RESOLUTION_MAP = {
#         "HD2K": sl.RESOLUTION.HD2K,
#         "HD1080": sl.RESOLUTION.HD1080,
#         "HD720": sl.RESOLUTION.HD720,
#         "VGA": sl.RESOLUTION.VGA,
#     }
#     ZED_RESOLUTION = RESOLUTION_MAP.get(ZED_RESOLUTION_STR, sl.RESOLUTION.HD720)

#     # Depth mode (Quality, Performance, Ultra, etc.). Let's default to PERFORMANCE.
#     ZED_DEPTH_MODE_STR = os.getenv("ZED_DEPTH_MODE", "QUALITY").upper()
#     DEPTH_MODE_MAP = {
#         "NONE": sl.DEPTH_MODE.NONE,
#         "PERFORMANCE": sl.DEPTH_MODE.PERFORMANCE,
#         "QUALITY": sl.DEPTH_MODE.QUALITY,
#         "ULTRA": sl.DEPTH_MODE.ULTRA,
#     }
#     ZED_DEPTH_MODE = DEPTH_MODE_MAP.get(ZED_DEPTH_MODE_STR, sl.DEPTH_MODE.PERFORMANCE)
#     # Add variable to disable intrinsics
#     ENABLE_INTRINSICS = bool(int(os.getenv("ENABLE_INTRINSICS", "0")))
#     # Add variable to disable depth
#     SEND_DEPTH = bool(int(os.getenv("SEND_DEPTH", "0")))

#     # -------------------------------------------------------------------------
#     # Initialize the ZED Camera
#     # -------------------------------------------------------------------------
#     zed = sl.Camera()
#     init_params = sl.InitParameters(
#         camera_resolution=ZED_RESOLUTION,
#         camera_fps=FPS,
#         depth_mode=ZED_DEPTH_MODE,
#         coordinate_units=sl.UNIT.METER,  # Changed to meters to match our config
#         depth_minimum_distance=0.3,  # Changed to 0.3m to match our config
#         depth_maximum_distance=20.0,  # Changed to 20.0m to match zed2i max depth
#     )
#     if enable_recording_svo2:
#         init_params.async_image_retrieval = True

#     # If you have a specific serial number to open (for multiple ZEDs)
#     if CAMERA_ID is not None:
#         try:
#             print(f"[INFO] Opening ZED camera with serial number: {CAMERA_ID}")
#             init_params.set_from_serial_number(int(CAMERA_ID))
#         except ValueError:
#             print(f"[WARN] SERIAL_NUMBER={CAMERA_ID} is not an integer, ignoring...")

#     err = zed.open(init_params)
#     if err != sl.ERROR_CODE.SUCCESS:
#         raise RuntimeError(f"Failed to open ZED camera: {err}")

#     # -------------------------------------------------------------------------
#     # Get camera intrinsics
#     # -------------------------------------------------------------------------
#     if ENABLE_INTRINSICS:
#         # Get camera intrinsics
#         intrinsics = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
#         intrinsics_dict = {
#             "fx": float(intrinsics.fx),  # Explicitly convert to Python float
#             "fy": float(intrinsics.fy),
#             "ppx": float(intrinsics.cx),
#             "ppy": float(intrinsics.cy),
#             "coeffs": [
#                 float(c) for c in intrinsics.disto
#             ],  # Convert coeffs to list of floats
#         }

#     # -------------------------------------------------------------------------
#     # Configure Exposure
#     # -------------------------------------------------------------------------
#     if ENABLE_AUTO_EXPOSURE:
#         # Enable auto gain/exposure
#         zed.set_camera_settings(sl.VIDEO_SETTINGS.AEC_AGC, 1)
#     else:
#         # Disable auto
#         zed.set_camera_settings(sl.VIDEO_SETTINGS.AEC_AGC, 0)
#         # Set manual exposure (range typically [0..100] for ZED)
#         zed.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, COLOR_EXPOSURE)

#     if not ENABLE_AUTO_EXPOSURE and DEPTH_EXPOSURE != COLOR_EXPOSURE:
#         print(
#             "[WARN] ZED uses the same exposure for color/depth. DEPTH_EXPOSURE is not applied."
#         )

#     # -------------------------------------------------------------------------
#     # Runtime Parameters
#     # -------------------------------------------------------------------------
#     runtime_params = sl.RuntimeParameters()

#     # Create Mats for left, right, and depth
#     left_mat = sl.Mat()
#     right_mat = sl.Mat()
#     depth_mat = sl.Mat()

#     # -------------------------------------------------------------------------
#     # Print out some camera info
#     # -------------------------------------------------------------------------
#     camera_info = zed.get_camera_information()
#     print("================================================")
#     print("ZED Camera Info:")
#     print(f"  Model:      {camera_info.camera_model}")
#     print(f"  Serial:     {camera_info.serial_number}")
#     print(f"  Resolution: {ZED_RESOLUTION_STR}")
#     print(f"  FPS:        {FPS}")
#     print(f"  DepthMode:  {ZED_DEPTH_MODE_STR} (ENABLE_DEPTH={enable_recording_svo2})")
#     print(f"  AutoExp:    {ENABLE_AUTO_EXPOSURE}")
#     if not ENABLE_AUTO_EXPOSURE:
#         print(f"  Exposure:   {COLOR_EXPOSURE}")
#     print(f"  Visualization: {VISUALIZE}")
#     print("================================================")

#     # -------------------------------------------------------------------------
#     # Dora Node Main Loop
#     # -------------------------------------------------------------------------
#     node = Node()

#     # Initialize timing tracking
#     # frame_times = deque(maxlen=30)  # Keep last 30 frames for rolling average
#     # last_frame_time = time.time()

#     # Track previous episode status
#     # prev_episode_status = False

#     for event in node:
#         if event["id"] == "stop":
#             # Clean exit
#             if VISUALIZE:
#                 cv2.destroyAllWindows()
#             break

#         # Handle episode status changes
#         elif event["id"] == "episode_status":
#             try:
#                 current_status = event["value"][0].as_py()
#                 # print(current_status)
#                 if not enable_recording_svo2:
#                     continue
#                 # Check for transition from False to True
#                 if current_status:
#                     # Start new recording

#                     date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
#                     recording_params = sl.RecordingParameters()
#                     recording_params.compression_mode = sl.SVO_COMPRESSION_MODE.H264
#                     recording_params.bitrate = bitrate
#                     recording_params.video_filename = (
#                         output_dir + "/" + date_str + ".svo2"
#                     )
#                     err = zed.enable_recording(recording_params)
#                     if err != sl.ERROR_CODE.SUCCESS:
#                         print(f"[ERROR] Failed to start new ZED recording: {err}")
#                     else:
#                         print(
#                             f"[INFO] Started new SVO2 recording: {recording_params.video_filename}"
#                         )

#                 # Check for transition from True to False
#                 else:
#                     # Stop recording
#                     zed.disable_recording()
#                     print("[INFO] Stopped SVO2 recording")
#             except Exception as e:
#                 print(f"[ERROR] Error handling episode status: {e}")

#         # Grab a new frame from the ZED
#         if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
#             # Retrieve all images in one batch for better performance
#             zed.retrieve_image(
#                 left_mat, sl.VIEW.LEFT, sl.MEM.CPU, resolution=ZED_RESOLUTION
#             )
#             zed.retrieve_image(
#                 right_mat, sl.VIEW.RIGHT, sl.MEM.CPU, resolution=ZED_RESOLUTION
#             )

#             # Get raw frames at original resolution
#             raw_left_mat = sl.Mat()
#             raw_right_mat = sl.Mat()
#             zed.retrieve_image(raw_left_mat, sl.VIEW.LEFT_UNRECTIFIED, sl.MEM.CPU)
#             zed.retrieve_image(raw_right_mat, sl.VIEW.RIGHT_UNRECTIFIED, sl.MEM.CPU)

#             # Get data for rectified frames and resize them
#             left_bgra = left_mat.get_data()
#             right_bgra = right_mat.get_data()
#             left_bgra_resized = cv2.resize(left_bgra, (IMAGE_WIDTH, IMAGE_HEIGHT))
#             right_bgra_resized = cv2.resize(right_bgra, (IMAGE_WIDTH, IMAGE_HEIGHT))

#             # Get data for raw frames (keeping original resolution)
#             raw_left_bgra = raw_left_mat.get_data()
#             raw_right_bgra = raw_right_mat.get_data()

#             # Only do conversions if needed for visualization
#             if VISUALIZE:
#                 # Use direct BGR slicing instead of cvtColor for display
#                 cv2.imshow("ZED Left", left_bgra_resized[:, :, :3])
#                 cv2.imshow("ZED Right", right_bgra_resized[:, :, :3])
#                 cv2.waitKey(1)

#             # For sending data, convert only what's needed
#             left_rgb = cv2.cvtColor(left_bgra_resized, cv2.COLOR_BGRA2RGB)
#             right_rgb = cv2.cvtColor(right_bgra_resized, cv2.COLOR_BGRA2RGB)
#             raw_left_rgb = cv2.cvtColor(raw_left_bgra, cv2.COLOR_BGRA2RGB)
#             raw_right_rgb = cv2.cvtColor(raw_right_bgra, cv2.COLOR_BGRA2RGB)

#             left_data, left_meta = DoraImageCodec.encode_array(
#                 left_rgb, encoding=RGB8(), src_color_format="rgb"
#             )
#             right_data, right_meta = DoraImageCodec.encode_array(
#                 right_rgb, encoding=RGB8(), src_color_format="rgb"
#             )
#             raw_left_data, raw_left_meta = DoraImageCodec.encode_array(
#                 raw_left_rgb, encoding=RGB8(), src_color_format="rgb"
#             )
#             raw_right_data, raw_right_meta = DoraImageCodec.encode_array(
#                 raw_right_rgb, encoding=RGB8(), src_color_format="rgb"
#             )

#             # Send outputs
#             node.send_output("left_image", left_data, metadata=left_meta)
#             time.sleep(1e-4)
#             node.send_output("right_image", right_data, metadata=right_meta)
#             time.sleep(1e-4)
#             node.send_output("raw_left_image", raw_left_data, metadata=raw_left_meta)
#             time.sleep(1e-4)
#             node.send_output("raw_right_image", raw_right_data, metadata=raw_right_meta)
#             if ENABLE_INTRINSICS:
#                 node.send_output("intrinsics", pa.array([json.dumps(intrinsics_dict)]))
#             if SEND_DEPTH:
#                 zed.retrieve_measure(depth_mat, sl.MEASURE.DEPTH)
#                 depth_np = depth_mat.get_data()
#                 # print(f"depth_np shape: {depth_np.shape}")
#                 node.send_output(
#                     "depth",
#                     pa.array(depth_np.ravel()),
#                     metadata={"shape": depth_np.shape},
#                 )
#     # -------------------------------------------------------------------------
#     # Cleanup
#     # -------------------------------------------------------------------------
#     zed.close()
#     print("================================================")
#     print("ZED camera node stopped.")
#     print("================================================")


# if __name__ == "__main__":
#     main()

"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-05-14 11:14:12
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-06 15:15:02
FilePath: /code_cc/projects/robot_learning/robot_learning/dora_node/sensors/single_zed_node.py
Description:

"""
# uncomment this if you need to use numpy in your mamba environment
# numpy version should be 1.26.4, version that higher than this will cause issues in zed sdk

import sysconfig
import sys

import os
import time
import pyzed.sl as sl
from dora import Node
from collections import deque

# from statistics import mean
import cv2
from datetime import datetime
from robot_common.utils.dora import DoraImageCodec, RGB8
from robot_common.constants import OBS_IMAGE_PREFIX

numpy_path_in_mamba = sysconfig.get_paths()["purelib"]
sys.path.insert(0, numpy_path_in_mamba)
cv2.setNumThreads(1)


# Other environment variables
IMAGE_WIDTH = int(os.getenv("IMAGE_WIDTH", "640"))
IMAGE_HEIGHT = int(os.getenv("IMAGE_HEIGHT", "480"))
FPS = int(os.getenv("FPS", "30"))  # Changed to match our config

CAMERA_ID = os.getenv("SERIAL_NUMBER", None)
output_dir = os.getenv("OUTPUT_DIR", "svo2_data/")
os.makedirs(output_dir, exist_ok=True)
bitrate = int(os.getenv("BITRATE", "2500"))
enable_recording_svo2 = int(os.getenv("ENABLE_RECORDING_SVO2", "0"))


# Auto-exposure
ENABLE_AUTO_EXPOSURE = bool(int(os.getenv("ENABLE_AUTO_EXPOSURE", "1")))
COLOR_EXPOSURE = int(
    os.getenv("COLOR_EXPOSURE", "100")
)  # For manual exposure if auto is disabled

# (ZED does not have a separate depth exposure, so this may be ignored)
DEPTH_EXPOSURE = int(os.getenv("DEPTH_EXPOSURE", "100"))

# Visualization
VISUALIZE = bool(int(os.getenv("VISUALIZE", "0")))
VISUALIZE_DEPTH = bool(int(os.getenv("VISUALIZE_DEPTH", "0")))
DEPTH_FILTER = bool(int(os.getenv("DEPTH_FILTER", "1")))

# A simplified map of resolution strings to ZED resolution enums
ZED_RESOLUTION_STR = os.getenv("ZED_RESOLUTION", "HD720").upper()  # Changed to HD720 to match our config
RESOLUTION_MAP = {
    "HD2K": sl.RESOLUTION.HD2K,
    "HD1080": sl.RESOLUTION.HD1080,
    "HD720": sl.RESOLUTION.HD720,
    "VGA": sl.RESOLUTION.VGA,
}
ZED_RESOLUTION = RESOLUTION_MAP.get(ZED_RESOLUTION_STR, sl.RESOLUTION.HD720)

# Depth mode (Quality, Performance, Ultra, etc.). Let's default to PERFORMANCE.
ZED_DEPTH_MODE_STR = os.getenv("ZED_DEPTH_MODE", "QUALITY").upper()
DEPTH_MODE_MAP = {
    "NONE": sl.DEPTH_MODE.NONE,
    "PERFORMANCE": sl.DEPTH_MODE.PERFORMANCE,
    "QUALITY": sl.DEPTH_MODE.QUALITY,
    "ULTRA": sl.DEPTH_MODE.ULTRA,
}
ZED_DEPTH_MODE = DEPTH_MODE_MAP.get(ZED_DEPTH_MODE_STR, sl.DEPTH_MODE.PERFORMANCE)

# -------------------------------------------------------------------------
# Initialize the ZED Camera
# -------------------------------------------------------------------------
zed = sl.Camera()
init_params = sl.InitParameters(
    camera_resolution=ZED_RESOLUTION,
    camera_fps=FPS,
    depth_mode=ZED_DEPTH_MODE,
    coordinate_units=sl.UNIT.METER,  # Changed to meters to match our config
    depth_minimum_distance=0.3,  # Changed to 0.3m to match our config
    depth_maximum_distance=20.0,  # Changed to 20.0m to match zed2i max depth
)
if enable_recording_svo2:
    init_params.async_image_retrieval = True

# If you have a specific serial number to open (for multiple ZEDs)
if CAMERA_ID is not None:
    try:
        print(f"[INFO] Opening ZED camera with serial number: {CAMERA_ID}")
        init_params.set_from_serial_number(int(CAMERA_ID))
    except ValueError:
        print(f"[WARN] SERIAL_NUMBER={CAMERA_ID} is not an integer, ignoring...")

err = zed.open(init_params)
if err != sl.ERROR_CODE.SUCCESS:
    raise RuntimeError(f"Failed to open ZED camera: {err}")

# -------------------------------------------------------------------------
# Configure Exposure
# -------------------------------------------------------------------------
if ENABLE_AUTO_EXPOSURE:
    # Enable auto gain/exposure
    zed.set_camera_settings(sl.VIDEO_SETTINGS.AEC_AGC, 1)
else:
    # Disable auto
    zed.set_camera_settings(sl.VIDEO_SETTINGS.AEC_AGC, 0)
    # Set manual exposure (range typically [0..100] for ZED)
    zed.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, COLOR_EXPOSURE)

if not ENABLE_AUTO_EXPOSURE and DEPTH_EXPOSURE != COLOR_EXPOSURE:
    print(
        "[WARN] ZED uses the same exposure for color/depth. DEPTH_EXPOSURE is not applied."
    )

# -------------------------------------------------------------------------
# Runtime Parameters
# -------------------------------------------------------------------------
runtime_params = sl.RuntimeParameters()

# Create Mats for left, right, and depth
left_mat = sl.Mat()
right_mat = sl.Mat()
# depth_mat = sl.Mat()

# -------------------------------------------------------------------------
# Print out some camera info
# -------------------------------------------------------------------------
camera_info = zed.get_camera_information()
print("================================================")
print("ZED Camera Info:")
print(f"  Model:      {camera_info.camera_model}")
print(f"  Serial:     {camera_info.serial_number}")
print(f"  Resolution: {ZED_RESOLUTION_STR}")
print(f"  FPS:        {FPS}")
print(f"  DepthMode:  {ZED_DEPTH_MODE_STR} (ENABLE_DEPTH={enable_recording_svo2})")
print(f"  AutoExp:    {ENABLE_AUTO_EXPOSURE}")
if not ENABLE_AUTO_EXPOSURE:
    print(f"  Exposure:   {COLOR_EXPOSURE}")
print(f"  Visualization: {VISUALIZE}")
print("================================================")

# -------------------------------------------------------------------------
# Dora Node Main Loop
# -------------------------------------------------------------------------
node = Node()

# Initialize timing tracking
frame_times = deque(maxlen=30)  # Keep last 30 frames for rolling average
last_frame_time = time.time()

# Track previous episode status
prev_episode_status = False

# import tracemalloc

# tracemalloc.start()
# snapshot1 = tracemalloc.take_snapshot()

# # 在主循环中，每 100 帧对比一次
# frame_count = 0

for event in node:

    # frame_count += 1

    if event["id"] == "stop":
        # Clean exit
        if VISUALIZE:
            cv2.destroyAllWindows()
        break

    # Handle episode status changes
    # else:
    elif event["id"] == "episode_status":
        try:
            current_status = event["value"][0].as_py()
            # print(current_status)
            if not enable_recording_svo2:
                continue
            # Check for transition from False to True
            if current_status:
                # Start new recording

                date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                recording_params = sl.RecordingParameters()
                recording_params.compression_mode = sl.SVO_COMPRESSION_MODE.H264
                recording_params.bitrate = bitrate
                recording_params.video_filename = output_dir + "/" + date_str + ".svo2"
                err = zed.enable_recording(recording_params)
                if err != sl.ERROR_CODE.SUCCESS:
                    print(f"[ERROR] Failed to start new ZED recording: {err}")
                else:
                    print(
                        f"[INFO] Started new SVO2 recording: {recording_params.video_filename}"
                    )

            # Check for transition from True to False
            else:
                # Stop recording
                zed.disable_recording()
                print("[INFO] Stopped SVO2 recording")
        except Exception as e:
            print(f"[ERROR] Error handling episode status: {e}")

    # Grab a new frame from the ZED
    if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
        # Retrieve all images in one batch for better performance
        # zed.retrieve_image(
        #     left_mat, sl.VIEW.LEFT, sl.MEM.CPU, resolution=ZED_RESOLUTION
        # )
        # zed.retrieve_image(
        #     right_mat, sl.VIEW.RIGHT, sl.MEM.CPU, resolution=ZED_RESOLUTION
        # )
        zed.retrieve_image(
            left_mat, sl.VIEW.LEFT, sl.MEM.CPU
        )
        zed.retrieve_image(
            right_mat, sl.VIEW.RIGHT, sl.MEM.CPU
        )



        # Get raw frames at original resolution
        # raw_left_mat = sl.Mat()
        # raw_right_mat = sl.Mat()
        # zed.retrieve_image(raw_left_mat, sl.VIEW.LEFT_UNRECTIFIED, sl.MEM.CPU)
        # zed.retrieve_image(raw_right_mat, sl.VIEW.RIGHT_UNRECTIFIED, sl.MEM.CPU)

        # Get data for rectified frames and resize them
        left_bgra = left_mat.get_data()
        right_bgra = right_mat.get_data()
        left_bgra_resized = cv2.resize(left_bgra, (IMAGE_WIDTH, IMAGE_HEIGHT))
        right_bgra_resized = cv2.resize(right_bgra, (IMAGE_WIDTH, IMAGE_HEIGHT))

        # Get data for raw frames (keeping original resolution)
        # raw_left_bgra = raw_left_mat.get_data()
        # raw_right_bgra = raw_right_mat.get_data()

        # Only do conversions if needed for visualization
        if VISUALIZE:
            # Use direct BGR slicing instead of cvtColor for display
            cv2.imshow("ZED Left", left_bgra_resized[:, :, :3])
            cv2.imshow("ZED Right", right_bgra_resized[:, :, :3])
            cv2.waitKey(1)

        # For sending data, convert only what's needed
        left_rgb = cv2.cvtColor(left_bgra_resized, cv2.COLOR_BGRA2RGB)
        right_rgb = cv2.cvtColor(right_bgra_resized, cv2.COLOR_BGRA2RGB)
        # raw_left_rgb = cv2.cvtColor(raw_left_bgra, cv2.COLOR_BGRA2RGB)
        # raw_right_rgb = cv2.cvtColor(raw_right_bgra, cv2.COLOR_BGRA2RGB)

        left_data, left_meta = DoraImageCodec.encode_array(
            left_rgb, encoding=RGB8(), src_color_format="rgb"
        )
        right_data, right_meta = DoraImageCodec.encode_array(
            right_rgb, encoding=RGB8(), src_color_format="rgb"
        )
        # raw_left_data, raw_left_meta = DoraImageCodec.encode_array(
        #     raw_left_rgb, encoding=RGB8(), src_color_format="rgb"
        # )
        # raw_right_data, raw_right_meta = DoraImageCodec.encode_array(
        #     raw_right_rgb, encoding=RGB8(), src_color_format="rgb"
        # )

        # Send outputs
        node.send_output("left_image", left_data, metadata=left_meta)
        time.sleep(0.001)
        node.send_output("right_image", right_data, metadata=right_meta)
        time.sleep(0.001)
        # node.send_output("raw_left_image", raw_left_data, metadata=raw_left_meta)
        # time.sleep(1e-4)
        # node.send_output("raw_right_image", raw_right_data, metadata=raw_right_meta)
    # if frame_count % 100 == 0:
    #     snapshot2 = tracemalloc.take_snapshot()
    #     top_stats = snapshot2.compare_to(snapshot1, 'lineno')
    #     print("[tracemalloc] Top 10 memory increases:", flush=True)
    #     for stat in top_stats[:10]:
    #         print(stat, flush=True)
    #     snapshot1 = snapshot2  # 更新基线

# -------------------------------------------------------------------------
# Cleanup
# -------------------------------------------------------------------------
zed.close()
print("================================================")
print("ZED camera node stopped.")
print("================================================")


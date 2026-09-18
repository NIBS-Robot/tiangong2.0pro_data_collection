"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-29 12:09:51
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-12 11:37:58
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/single_realsense_node.py
Description: Dora node for realsense camera w/ camera params specified in the env field in yml graph.

"""

import pyrealsense2 as rs
import numpy as np
from dora import Node
import pyarrow as pa
import os
from robot_common.utils.dora import DoraImageCodec, RGB8
from robot_common.robot_setups import RobotSetupConfig
from robot_common.constants import OBS_IMAGE_PREFIX

# import time
import json

# =============Dynamic Configuration=============

# def parse_node_id_and_get_config():
#     """
#     Parse NODE_ID environment variable to extract robot type and observation key,
#     then get the corresponding configuration from robot setup.
    
#     Expected NODE_ID format: {robot_type}_{observation_key}
#     e.g., "xarm_mobile_dual_observation_images_left_wrist"
    
#     Returns:
#         tuple: (IMAGE_WIDTH, IMAGE_HEIGHT, FPS) from robot config
#     """
#     node_id = os.getenv("NODE_ID", "")
    
#     # Default fallback values
#     default_width, default_height, default_fps = 640, 480, 30
    
#     if not node_id:
#         print("[WARN] NODE_ID not set, using default RealSense configuration")
#         return default_width, default_height, default_fps
    
#     try:
#         # Parse NODE_ID to extract robot type and observation key
#         # Expected format: {robot_type}_{observation_key}
#         # e.g., "xarm_mobile_dual_observation_images_left_wrist"
        
#         # Find the robot type by looking for known robot types
#         known_robot_types = ["xarm_dual", "xarm_wsg", "xarm_mobile_dual", "xarm_mobile_dual_mask", "evt1c_arm"]
#         robot_type = None
#         observation_key = None
        
#         for rt in known_robot_types:
#             if node_id.startswith(rt + "_"):
#                 robot_type = rt
#                 observation_key = node_id[len(rt) + 1:]  # Remove robot_type + "_"
#                 break
        
#         if not robot_type or not observation_key:
#             print(f"[WARN] Could not parse NODE_ID '{node_id}', using default RealSense configuration")
#             return default_width, default_height, default_fps
        
#         # Get robot setup configuration
#         robot_setup_config = RobotSetupConfig.get_task_config(robot_type)
        
#         # Look for the observation key in sensor features
#         sensor_features = robot_setup_config.sensor_features
        
#         if observation_key in sensor_features:
#             feature_meta = sensor_features[observation_key]
#             height, width, channels = feature_meta.shape  # Shape is (height, width, channels)
#             fps = feature_meta.fps
            
#             print(f"[INFO] Loaded RealSense config from robot setup '{robot_type}':")
#             print(f"  Observation key: {observation_key}")
#             print(f"  Resolution: {width}x{height}")
#             print(f"  FPS: {fps}")
            
#             return width, height, fps
#         else:
#             print(f"[WARN] Observation key '{observation_key}' not found in robot config '{robot_type}'")
#             print(f"  Available keys: {list(sensor_features.keys())}")
#             return default_width, default_height, default_fps
            
#     except Exception as e:
#         print(f"[ERROR] Failed to parse robot config from NODE_ID '{node_id}': {e}")
#         return default_width, default_height, default_fps

# # Get dynamic configuration from robot setup
# IMAGE_WIDTH, IMAGE_HEIGHT, FPS = parse_node_id_and_get_config()
IMAGE_WIDTH = int(os.getenv("IMAGE_WIDTH", 640))
IMAGE_HEIGHT = int(os.getenv("IMAGE_HEIGHT", 480))
FPS = int(os.getenv("FPS", 30))
CAMERA_ID = os.getenv("SERIAL_NUMBER")
VISUALIZE = bool(int(os.getenv("VISUALIZE")))
if VISUALIZE:
    import cv2

    cv2.setNumThreads(1)
CAMERA_ID = str(CAMERA_ID)

ENABLE_AUTO_EXPOSURE = os.getenv("ENABLE_AUTO_EXPOSURE", 1)
COLOR_EXPOSURE = os.getenv("COLOR_EXPOSURE", 400)

ENABLE_DEPTH = int(os.getenv("ENABLE_DEPTH", 0))  # Convert to int explicitly

DEPTH_EXPOSURE = os.getenv("DEPTH_EXPOSURE", 100)

ENABLE_STEREO = int(os.getenv("ENABLE_STEREO", 0))

# Add depth visualization and processing options
VISUALIZE_DEPTH = bool(int(os.getenv("VISUALIZE_DEPTH", "0")))
DEPTH_SCALE = float(
    os.getenv("DEPTH_SCALE", "0.001")
)  # Default scale for most RealSense cameras
DEPTH_FILTER = bool(
    int(os.getenv("DEPTH_FILTER", "1"))
)  # Enable depth filtering by default

RESET_CAMERA = os.getenv("RESET_CAMERA", 1)

# Add to the environment variables section
ENABLE_POINTCLOUD = bool(int(os.getenv("ENABLE_POINTCLOUD", "0")))

# Point cloud cropping parameters
ENABLE_CROP = bool(int(os.getenv("ENABLE_CROP", "0")))

VISUALIZE_POINTCLOUD = bool(int(os.getenv("VISUALIZE_POINTCLOUD", "0")))

if VISUALIZE_POINTCLOUD:
    import open3d as o3d

    # Processing blocks
    pc = rs.pointcloud()
    colorizer = rs.colorizer()

    # Create Open3D visualization objects
    vis = o3d.visualization.Visualizer()
    vis.create_window("RealSense Point Cloud", width=IMAGE_WIDTH, height=IMAGE_HEIGHT)
    # Configure renderer
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0, 0, 0])
    opt.point_size = 2.0

    # Create initial point cloud
    pcd = o3d.geometry.PointCloud()
    vis.add_geometry(pcd)

    # Add coordinate frame for reference
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.3, origin=[0, 0, 0]
    )
    vis.add_geometry(coord_frame)
    # Configure view control
    view_control = vis.get_view_control()
    view_control.set_zoom(2)
    view_control.set_front([0, 0, 1])  # Looking along negative z-axis
    view_control.set_up([0, 1, 0])  # Up direction is negative y-axis

# Add to the environment variables section to disable intrinsics
ENABLE_INTRINSICS = bool(int(os.getenv("ENABLE_INTRINSICS", "0")))

pipe = rs.pipeline()
config = rs.config()
config.enable_device(CAMERA_ID)
config.enable_stream(rs.stream.color, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.rgb8, FPS)

# Enable stereo streams
if ENABLE_STEREO:
    config.enable_stream(
        rs.stream.infrared, 1, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.y8, FPS
    )  # Left
    config.enable_stream(
        rs.stream.infrared, 2, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.y8, FPS
    )  # Right

# Enable depth stream if ENABLE_DEPTH is 1.
if ENABLE_DEPTH:
    config.enable_stream(rs.stream.depth, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.z16, FPS)
    # Initialize depth filters if filtering is enabled
    if DEPTH_FILTER:
        # Decimation filter
        decimation = rs.decimation_filter()
        # Spatial filter
        spatial = rs.spatial_filter()
        # Temporal filter
        temporal = rs.temporal_filter()
        # Hole filling filter
        hole_filling = rs.hole_filling_filter()
        # Depth to disparity transform
        depth_to_disparity = rs.disparity_transform(True)
        # Disparity to depth transform
        disparity_to_depth = rs.disparity_transform(False)

# Start the pipeline with the configuration.
profile = pipe.start(config)
# Get depth scale for depth sensor
if ENABLE_DEPTH:
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    print(f"Depth Scale is: {depth_scale}")
    # Create an align object
    # rs.align allows us to perform alignment of depth frames to others frames
    # The "align_to" is the stream type to which we plan to align depth frames.
    align_to = rs.stream.color
    align = rs.align(align_to)

# Get Model name of the camera to set model specific params.
for dev in rs.context().query_devices():
    if dev.get_info(rs.camera_info.serial_number) == str(CAMERA_ID):
        model_name = dev.get_info(rs.camera_info.name)
        break

# Exposure settings.
# D405 is special - diabling auto exposure might sacrifice fps.
# not recommendeded to set exposure.
if model_name == "Intel RealSense D405":
    color_sensor = profile.get_device().first_depth_sensor()
else:
    color_sensor = profile.get_device().first_color_sensor()
if ENABLE_DEPTH:
    depth_sensor = profile.get_device().first_depth_sensor()

if not ENABLE_AUTO_EXPOSURE:
    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
    if COLOR_EXPOSURE:
        color_sensor.set_option(rs.option.exposure, COLOR_EXPOSURE)
        print("Color exposure set to", COLOR_EXPOSURE)
    if ENABLE_DEPTH:
        depth_sensor.set_option(rs.option.enable_auto_exposure, 0)
        depth_sensor.set_option(rs.option.exposure, DEPTH_EXPOSURE)
else:
    color_sensor.set_option(rs.option.enable_auto_exposure, 1)
    if ENABLE_DEPTH:
        depth_sensor.set_option(rs.option.enable_auto_exposure, 1)

# Get the actual fps, width, and height of the camera
color_stream = profile.get_stream(rs.stream.color)
color_profile = color_stream.as_video_stream_profile()
actual_fps = color_profile.fps()
actual_width = color_profile.width()
actual_height = color_profile.height()

# Get camera intrinsics
intrinsics = color_profile.get_intrinsics()
intrinsics_dict = {
    "fx": float(intrinsics.fx),  # Explicitly convert to Python float
    "fy": float(intrinsics.fy),
    "ppx": float(intrinsics.ppx),
    "ppy": float(intrinsics.ppy),
    "width": int(intrinsics.width),
    "height": int(intrinsics.height),
    "coeffs": [float(c) for c in intrinsics.coeffs],  # Convert coeffs to list of floats
}

# print("================================================")
# print("Camera model:", model_name, " Camera ID:", CAMERA_ID)
# print(f"Camera: Actual fps: {actual_fps}, Actual width: {actual_width}, Actual height: {actual_height}")
# print("Exposure settings:")
# print(f"Enable depth: {ENABLE_DEPTH}")
# print(f"Enable auto exposure: {ENABLE_AUTO_EXPOSURE}")
# if not ENABLE_AUTO_EXPOSURE:
#     print(f"Color exposure: {COLOR_EXPOSURE}")
#     if ENABLE_DEPTH:
#         print(f"Depth exposure: {DEPTH_EXPOSURE}")
# print("Visualize:", VISUALIZE)
# if ENABLE_DEPTH:
#     print("Depth Settings:")
#     print(f"Depth Scale: {depth_scale}")
#     print(f"Depth Filtering: {DEPTH_FILTER}")
#     print(f"Visualize Depth: {VISUALIZE_DEPTH}")
# print("================================================")


def process_depth_frame(depth_frame):
    """Process depth frame with optional filtering"""
    if DEPTH_FILTER:
        # Apply filters
        filtered = depth_to_disparity.process(depth_frame)
        filtered = spatial.process(filtered)
        filtered = temporal.process(filtered)
        filtered = disparity_to_depth.process(filtered)
        filtered = hole_filling.process(filtered)
        return filtered
    return depth_frame


send_pic = False
node = Node()
# # Event is triggered by the tickes.
for event in node:
    if event["id"] == "stop":
        if VISUALIZE or VISUALIZE_DEPTH:
            cv2.destroyAllWindows()
        break
    frames = pipe.wait_for_frames()
    # If depth is enabled, align the depth frame to color frame
    # Otherwise, use the color frame as is.
    if ENABLE_DEPTH:
        # Align the depth frame to color frame
        aligned_frames = align.process(frames)
        # Get aligned frames
        aligned_depth_frame = (
            aligned_frames.get_depth_frame()
        )  # aligned_depth_frame is a 640x480 depth image
        color_frame = aligned_frames.get_color_frame()

        if aligned_depth_frame:
            # Process depth frame
            if DEPTH_FILTER:
                aligned_depth_frame = process_depth_frame(aligned_depth_frame)

            # Convert depth frame to numpy array (in meters)
            depth_image = np.asanyarray(aligned_depth_frame.get_data()) * depth_scale

            # Filter out depth values greater than 1.0 meter
            depth_image[depth_image > 1.0] = 0.0

            # Send depth data
            node.send_output(
                "depth",
                pa.array(depth_image.ravel()),
                metadata={"shape": depth_image.shape},
            )

            if VISUALIZE_DEPTH:
                # Convert depth to colormap for visualization
                depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(
                        depth_image, alpha=255 / 2
                    ),  # Scale to 0-255, assume max depth of 2m
                    cv2.COLORMAP_JET,
                )
                cv2.imshow(f"{CAMERA_ID}_depth", depth_colormap)

            # Generate point cloud
            if ENABLE_POINTCLOUD:
                import time

                tic = time.time()
                # Create pointcloud object
                pc = rs.pointcloud()
                pc.map_to(color_frame)
                points = pc.calculate(aligned_depth_frame)

                # Get vertices and texture coordinates
                v, t = points.get_vertices(), points.get_texture_coordinates()

                # Convert the points to a numpy array (structured array)
                vertices = np.asanyarray(points.get_vertices())
                w, h = intrinsics.width, intrinsics.height
                # Convert structured array to regular numpy array
                # Extract xyz from the structured array fields
                xyz = np.zeros((len(vertices), 3), dtype=np.float32)
                xyz[:, 0] = vertices["f0"]  # x coordinate
                xyz[:, 1] = vertices["f1"]  # y coordinate
                xyz[:, 2] = vertices["f2"]  # z coordinate
                # Filter out invalid points (zeros or nans)
                valid_indices = np.where((xyz[:, 2] > 0) & (xyz[:, 2] < 1.0))[
                    0
                ]  # Only keep points within 5 meters
                if len(valid_indices) > 0:  # Make sure there are valid points
                    xyz = xyz[valid_indices]
                # Send point cloud data
                node.send_output(
                    "pcd", pa.array(xyz.ravel()), metadata={"shape": xyz.shape}
                )
                toc = time.time()
                print(f"Time taken to send point cloud: {toc - tic} seconds")

                if VISUALIZE_POINTCLOUD:
                    # Convert the points to a numpy array (structured array)
                    vertices = np.asanyarray(points.get_vertices())
                    w, h = intrinsics.width, intrinsics.height
                    # Convert structured array to regular numpy array
                    # Extract xyz from the structured array fields
                    xyz = np.zeros((len(vertices), 3), dtype=np.float32)
                    xyz[:, 0] = vertices["f0"]  # x coordinate
                    xyz[:, 1] = vertices["f1"]  # y coordinate
                    xyz[:, 2] = vertices["f2"]  # z coordinate

                    # Get texture coordinates for coloring
                    texcoords = np.asanyarray(points.get_texture_coordinates())
                    colors = np.zeros((len(texcoords), 3), dtype=np.float32)

                    # Get color image
                    color_image = np.asanyarray(color_frame.get_data())

                    # Map texture coordinates to colors
                    for i in range(len(texcoords)):
                        u, v = texcoords[i]["f0"], texcoords[i]["f1"]
                        # Convert to pixel coordinates
                        pixel_x = min(int(u * w), w - 1)
                        pixel_y = min(int(v * h), h - 1)
                        # Get color at that pixel (RGB)
                        colors[i] = color_image[pixel_y, pixel_x, ::-1] / 255.0

                    # Filter out invalid points (zeros or nans)
                    valid_indices = np.where((xyz[:, 2] > 0.1) & (xyz[:, 2] < 1.0))[
                        0
                    ]  # Only keep points within 0.1 to 1 meters
                    if len(valid_indices) > 0:  # Make sure there are valid points
                        xyz = xyz[valid_indices]
                        colors = colors[valid_indices]

                        # Create a new point cloud for filtering
                        temp_pcd = o3d.geometry.PointCloud()
                        temp_pcd.points = o3d.utility.Vector3dVector(xyz)
                        temp_pcd.colors = o3d.utility.Vector3dVector(colors)

                        # Apply outlier filtering first to get a cleaner point cloud
                        temp_pcd, _ = temp_pcd.remove_statistical_outlier(
                            nb_neighbors=30, std_ratio=1.0
                        )
                        temp_pcd, _ = temp_pcd.remove_radius_outlier(
                            nb_points=30, radius=0.03
                        )
                        # Apply bounding box cropping if enabled
                        if ENABLE_CROP:
                            if (
                                len(temp_pcd.points) > 10
                            ):  # Need enough points to create bbox
                                # Create bounding box from point cloud
                                auto_bbox = o3d.geometry.AxisAlignedBoundingBox.create_from_points(
                                    temp_pcd.points
                                )
                                # print(auto_bbox)
                                min_bound = np.array([-0.25, -0.25, -0.8])
                                max_bound = np.array([0.25, 0.25, -0.1])
                                auto_bbox = o3d.geometry.AxisAlignedBoundingBox(
                                    min_bound, max_bound
                                )
                                # # Scale the bounding box by AUTO_CROP_SCALE
                                # center = auto_bbox.get_center()
                                # extent = auto_bbox.get_extent() * 1.2
                                # min_bound = center - extent/2
                                # max_bound = center + extent/2

                                # scaled_bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
                                temp_pcd = temp_pcd.crop(auto_bbox)

                        # downsample the point cloud
                        pcd_vis = temp_pcd.voxel_down_sample(voxel_size=0.0015)

                        # Update the main point cloud with downsampled data
                        pcd.points = pcd_vis.points
                        pcd.colors = pcd_vis.colors

                        # Update visualization with downsampled point cloud
                        vis.update_geometry(pcd)

                        # Send point cloud data
                        node.send_output(
                            "pcd",
                            pa.array(pcd.points),
                            metadata={
                                "shape": len(pcd.points),
                                "dtype": str(type(pcd.points)),
                            },
                        )
                        node.send_output(
                            "pcd_colors",
                            pa.array(pcd.colors),
                            metadata={
                                "shape": len(pcd.colors),
                                "dtype": str(type(pcd.colors)),
                            },
                        )
                        o3d.io.write_point_cloud(os.path.join(f"pcd.ply"), pcd)
                    vis.poll_events()
                    vis.update_renderer()
    else:
        color_frame = frames.get_color_frame()

    color_images = np.asanyarray(color_frame.get_data())
    image, meta = DoraImageCodec.encode_array(
        color_images, encoding=RGB8(), src_color_format="rgb"
    )
    # Send color image data
    node.send_output("image", image, metadata=meta)

    # Convert intrinsics_dict to JSON string and send as array with single element
    if ENABLE_INTRINSICS:
        node.send_output("intrinsics", pa.array([json.dumps(intrinsics_dict)]))

    # Get and send stereo frames
    if ENABLE_STEREO:
        left_frame = frames.get_infrared_frame(1)
        right_frame = frames.get_infrared_frame(2)
        if not left_frame or not right_frame:
            continue

        left_image = np.asanyarray(left_frame.get_data())
        right_image = np.asanyarray(right_frame.get_data())
        preview = np.concatenate([left_image, right_image], axis=1)
        cv2.imshow("Stereo Preview", preview)

        left_image, left_meta = DoraImageCodec.encode_array(
            left_image, encoding=RGB8(), src_color_format="rgb"
        )
        right_image, right_meta = DoraImageCodec.encode_array(
            right_image, encoding=RGB8(), src_color_format="rgb"
        )

        node.send_output("left_image", left_image, metadata=left_meta)
        node.send_output("right_image", right_image, metadata=right_meta)

    if VISUALIZE:
        # Convert RGB to BGR for cv2 display
        color_images_bgr = cv2.cvtColor(color_images, cv2.COLOR_RGB2BGR)
        cv2.imshow(str(CAMERA_ID), color_images_bgr)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

if VISUALIZE or VISUALIZE_DEPTH:
    cv2.destroyAllWindows()

# Stop visualization thread if it's running
if VISUALIZE_POINTCLOUD:
    vis.destroy_window()

pipe.stop()

print("================================================")
print(f"Realsense {CAMERA_ID} stopped")
print("================================================")

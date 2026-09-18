#!/usr/bin/env python3

import os
import numpy as np
import cv2
import rerun as rr
from pathlib import Path
import argparse
import pyrealsense2 as rs

def get_realsense_intrinsics(width, height):
    """Get RealSense camera intrinsics from a running camera with specified resolution."""
    # Initialize pipeline
    pipe = rs.pipeline()
    config = rs.config()
    
    # Enable streams with specified resolution
    config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, 30)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, 30)
    
    # Start pipeline
    profile = pipe.start(config)
    
    # Get color stream profile
    color_profile = profile.get_stream(rs.stream.color)
    intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
    
    # Create intrinsics dictionary
    intrinsics_dict = {
        "fx": float(intrinsics.fx),
        "fy": float(intrinsics.fy),
        "cx": float(intrinsics.ppx),
        "cy": float(intrinsics.ppy),
        "width": int(intrinsics.width),
        "height": int(intrinsics.height)
    }
    
    # Stop pipeline
    pipe.stop()
    
    return intrinsics_dict

def load_depth_map(depth_path):
    """Load depth map from NPZ file and return depth data and its shape."""
    data = np.load(depth_path)
    # Assuming the depth data is stored in the first array in the NPZ file
    depth = data[data.files[0]]
    return depth, depth.shape

def depth_to_pointcloud(depth_map, fx, fy, cx, cy, depth_scale=0.001):
    """Convert depth map to point cloud using camera intrinsics."""
    height, width = depth_map.shape
    x, y = np.meshgrid(np.arange(width), np.arange(height))

    # Convert to camera coordinates
    x_cam = (x - cx) * depth_map * depth_scale / fx
    y_cam = (y - cy) * depth_map * depth_scale / fy
    z_cam = depth_map * depth_scale

    # Stack into point cloud
    points = np.stack([x_cam, y_cam, z_cam], axis=-1)
    points = points.reshape(-1, 3)

    # Remove points with zero depth
    valid_mask = points[:, 2] > 0
    points = points[valid_mask]

    return points

def setup_rerun_viewer():
    """Setup the rerun viewer with a nice layout for RealSense visualization."""
    # Initialize rerun with spawn=True to open the viewer
    rr.init("realsense_visualization", spawn=True)
    
    # Create a 2x2 grid layout
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # Add a camera view for the RGB image
    rr.log("world/rgb_view", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

    # Add a view for the depth image
    rr.log("world/depth_view", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

    # Add a 3D view for the point cloud
    rr.log("world/point_cloud_view", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

def main():
    parser = argparse.ArgumentParser(description="Visualize RealSense camera data using rerun")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the data directory")
    parser.add_argument("--episode", type=str, default="episode_000000", help="Episode to visualize")
    parser.add_argument("--start_frame", type=int, default=0, help="Starting frame number")
    parser.add_argument("--end_frame", type=int, default=558, help="Ending frame number")
    parser.add_argument("--fx", type=float, help="Camera focal length x")
    parser.add_argument("--fy", type=float, help="Camera focal length y")
    parser.add_argument("--cx", type=float, help="Camera principal point x")
    parser.add_argument("--cy", type=float, help="Camera principal point y")
    parser.add_argument("--depth_scale", type=float, default=0.001, help="Depth scale factor (default: 0.001 for meters)")
    args = parser.parse_args()

    # Paths to data
    base_path = Path(args.data_dir)
    rgb_dir = base_path / "images" / "observation_images_right_eye" / args.episode
    depth_dir = base_path / "depth" / "observation_depth" / args.episode

    # Check if directories exist
    if not rgb_dir.exists():
        print(f"RGB directory not found: {rgb_dir}")
        return
    if not depth_dir.exists():
        print(f"Depth directory not found: {depth_dir}")
        return

    # Get the first frame to determine resolution
    first_frame = f"frame_{args.start_frame:06d}"
    first_depth_path = depth_dir / f"{first_frame}.npz"
    if not first_depth_path.exists():
        print(f"First depth map not found: {first_depth_path}")
        return
    
    # Load first depth map to get resolution
    _, (height, width) = load_depth_map(first_depth_path)
    print(f"Detected resolution: {width}x{height}")

    # Get camera intrinsics with the detected resolution
    if all(v is not None for v in [args.fx, args.fy, args.cx, args.cy]):
        # Use provided intrinsics
        intrinsics = {
            "fx": args.fx,
            "fy": args.fy,
            "cx": args.cx,
            "cy": args.cy,
            "width": width,
            "height": height
        }
    else:
        # Get intrinsics from camera
        print("Getting camera intrinsics...")
        intrinsics = get_realsense_intrinsics(width, height)
        print(f"Camera intrinsics: {intrinsics}")

    # Setup the viewer layout
    setup_rerun_viewer()

    # Process each frame
    for frame_num in range(args.start_frame, args.end_frame + 1):
        frame_str = f"frame_{frame_num:06d}"

        # Load RGB image
        rgb_path = rgb_dir / f"{frame_str}.png"
        if not rgb_path.exists():
            print(f"RGB image not found: {rgb_path}")
            continue
        rgb = cv2.imread(str(rgb_path))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        # Load depth map
        depth_path = depth_dir / f"{frame_str}.npz"
        if not depth_path.exists():
            print(f"Depth map not found: {depth_path}")
            continue
        depth, _ = load_depth_map(depth_path)

        # Convert depth to point cloud
        points = depth_to_pointcloud(depth, intrinsics["fx"], intrinsics["fy"], 
                                   intrinsics["cx"], intrinsics["cy"], args.depth_scale)

        # Get colors for point cloud from RGB image
        height, width = depth.shape
        y, x = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
        # Create a mask for valid points
        valid_mask = depth.ravel() > 0
        # Get colors only for valid points
        colors = rgb[y.ravel()[valid_mask], x.ravel()[valid_mask]]

        # Set time for this frame
        rr.set_time_sequence("frame_index", frame_num)

        # Log RGB image
        rr.log("world/rgb_view/rgb", rr.Image(rgb))

        # Log depth image
        # Normalize depth for visualization
        depth_vis = depth.copy()
        # Only process valid depth values
        valid_mask = depth_vis > 0
        if np.any(valid_mask):
            # Get valid depth values
            valid_depths = depth_vis[valid_mask]
            
            # Simple normalization to 0-255 range
            min_depth = valid_depths.min()
            max_depth = valid_depths.max()
            depth_vis[valid_mask] = ((valid_depths - min_depth) / (max_depth - min_depth) * 255).astype(np.uint8)
        
        # Convert to grayscale (no colormap)
        depth_vis = np.stack([depth_vis] * 3, axis=-1)  # Convert to RGB by repeating the grayscale channel
        rr.log("world/depth_view/depth", rr.Image(depth_vis))

        # Log point cloud
        rr.log("world/point_cloud_view/point_cloud", rr.Points3D(points, colors=colors))

if __name__ == "__main__":
    main() 
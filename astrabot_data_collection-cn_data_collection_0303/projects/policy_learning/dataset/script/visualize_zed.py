#!/usr/bin/env python3

import os
import numpy as np
import cv2
import rerun as rr
from pathlib import Path
import argparse
import pyzed.sl as sl

def load_zed_calibration(calibration_path):
    """Load ZED camera calibration from NPZ file."""
    if not os.path.exists(calibration_path):
        raise FileNotFoundError(f"Calibration file not found: {calibration_path}")
    
    calibration = np.load(calibration_path, allow_pickle=True)
    
    # Get left camera intrinsics
    left_intrinsics = calibration['left_intrinsics']
    
    # Create intrinsics dictionary
    intrinsics = {
        "fx": left_intrinsics[0, 0],  # fx from first row, first column
        "fy": left_intrinsics[1, 1],  # fy from second row, second column
        "cx": left_intrinsics[0, 2],  # cx from first row, third column
        "cy": left_intrinsics[1, 2],  # cy from second row, third column
        "width": 1280,  # Default ZED Mini resolution
        "height": 720   # Default ZED Mini resolution
    }
    
    return intrinsics

# Load ZED camera intrinsics from calibration file
ZED_MINI_INTRINSICS = load_zed_calibration('zed_calibration_20250418_195435.npz')

def load_depth_map(depth_path):
    """Load depth map from NPZ file."""
    data = np.load(depth_path)
    # Assuming the depth data is stored in the first array in the NPZ file
    depth = data[data.files[0]]
    return depth

def depth_to_pointcloud(depth_map, fx, fy, cx, cy):
    """Convert depth map to point cloud using camera intrinsics."""
    height, width = depth_map.shape
    x, y = np.meshgrid(np.arange(width), np.arange(height))

    # Convert to camera coordinates
    x_cam = (x - cx) * depth_map / fx
    y_cam = (y - cy) * depth_map / fy
    z_cam = depth_map

    # Stack into point cloud
    points = np.stack([x_cam, y_cam, z_cam], axis=-1)
    points = points.reshape(-1, 3)

    # Remove points with zero depth
    valid_mask = points[:, 2] > 0
    points = points[valid_mask]

    return points

def setup_rerun_viewer():
    """Setup the rerun viewer with a nice layout for ZED visualization."""
    # Initialize rerun with spawn=True to open the viewer
    rr.init("zed_visualization", spawn=True)
    
    # Create a 2x2 grid layout
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # Add a camera view for the RGB image
    rr.log("world/rgb_view", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

    # Add a view for the depth image
    rr.log("world/depth_view", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

    # Add a 3D view for the point cloud
    rr.log("world/point_cloud_view", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

def main():
    parser = argparse.ArgumentParser(description="Visualize ZED camera data using rerun")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the data directory")
    parser.add_argument("--episode", type=str, default="episode_000000", help="Episode to visualize")
    parser.add_argument("--start_frame", type=int, default=0, help="Starting frame number")
    parser.add_argument("--end_frame", type=int, default=558, help="Ending frame number")
    parser.add_argument("--camera", type=str, default="zed_mini", choices=["zed_mini", "custom"],
                       help="Camera preset to use (zed_mini or custom)")
    parser.add_argument("--fx", type=float, default=ZED_MINI_INTRINSICS["fx"], help="Camera focal length x")
    parser.add_argument("--fy", type=float, default=ZED_MINI_INTRINSICS["fy"], help="Camera focal length y")
    parser.add_argument("--cx", type=float, default=ZED_MINI_INTRINSICS["cx"], help="Camera principal point x")
    parser.add_argument("--cy", type=float, default=ZED_MINI_INTRINSICS["cy"], help="Camera principal point y")
    args = parser.parse_args()

    # Setup the viewer layout
    setup_rerun_viewer()

    # Use ZED Mini intrinsics if selected
    if args.camera == "zed_mini":
        fx, fy, cx, cy = ZED_MINI_INTRINSICS["fx"], ZED_MINI_INTRINSICS["fy"], ZED_MINI_INTRINSICS["cx"], ZED_MINI_INTRINSICS["cy"]
    else:
        fx, fy, cx, cy = args.fx, args.fy, args.cx, args.cy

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
        depth = load_depth_map(depth_path)

        # Convert depth to point cloud
        points = depth_to_pointcloud(depth, fx, fy, cx, cy)

        # Get colors for point cloud from RGB image
        height, width = depth.shape
        y, x = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
        colors = rgb[y.ravel(), x.ravel()]
        colors = colors[points[:, 2] > 0]  # Filter colors to match valid points

        # Set time for this frame
        rr.set_time_sequence("frame_index", frame_num)

        # Log RGB image
        rr.log("world/rgb_view/rgb", rr.Image(rgb))

        # Log depth image
        # Normalize depth for visualization with increased contrast
        depth_vis = depth.copy()
        # Only process valid depth values
        valid_mask = depth_vis > 0
        if np.any(valid_mask):
            # Get valid depth values
            valid_depths = depth_vis[valid_mask]
            
            # Use histogram equalization for better contrast
            # First normalize to 0-1
            valid_depths = (valid_depths - valid_depths.min()) / (valid_depths.max() - valid_depths.min())
            # Create histogram
            hist, bins = np.histogram(valid_depths, bins=256)
            # Calculate cumulative distribution
            cdf = hist.cumsum()
            cdf = cdf / cdf[-1]  # Normalize
            # Equalize
            depth_vis[valid_mask] = np.interp(valid_depths, bins[:-1], cdf)
            
            # Apply very aggressive contrast enhancement
            depth_vis[valid_mask] = np.power(depth_vis[valid_mask], 0.2)  # Very low gamma for high contrast
            # Scale to 0-255
            depth_vis[valid_mask] = depth_vis[valid_mask] * 255
            
            # Apply sharpening
            kernel = np.array([[-1,-1,-1],
                             [-1, 9,-1],
                             [-1,-1,-1]])
            depth_vis = cv2.filter2D(depth_vis, -1, kernel)
        
        depth_vis = depth_vis.astype(np.uint8)
        # Convert to grayscale (no colormap)
        depth_vis = np.stack([depth_vis] * 3, axis=-1)  # Convert to RGB by repeating the grayscale channel
        rr.log("world/depth_view/depth", rr.Image(depth_vis))

        # Log point cloud
        rr.log("world/point_cloud_view/point_cloud", rr.Points3D(points, colors=colors))

if __name__ == "__main__":
    main()

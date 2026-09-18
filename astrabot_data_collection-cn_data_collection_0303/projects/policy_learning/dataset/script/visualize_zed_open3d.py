#!/usr/bin/env python3

import os
import numpy as np
import cv2
import open3d as o3d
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

def create_point_cloud(depth, color, intrinsic):
    """Create point cloud from depth and color images."""
    # Create Open3D image objects
    depth_o3d = o3d.geometry.Image(depth.astype(np.float32))
    color_o3d = o3d.geometry.Image(color.astype(np.uint8))

    # Create RGBD image
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d, 
        depth_o3d,
        depth_scale=1.0,  # depth is already in mm
        depth_trunc=3000.0,  # max depth in mm
        convert_rgb_to_intensity=False
    )

    # Create Open3D intrinsic matrix
    intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
        width=depth.shape[1],
        height=depth.shape[0],
        fx=intrinsic[0, 0], 
        fy=intrinsic[1, 1], 
        cx=intrinsic[0, 2], 
        cy=intrinsic[1, 2]
    )

    # Create point cloud
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd, intrinsic_o3d
    )

    return pcd

def main():
    parser = argparse.ArgumentParser(description="Visualize ZED camera data using Open3D")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the data directory")
    parser.add_argument("--episode", type=str, default="episode_000000", help="Episode to visualize")
    parser.add_argument("--frame", type=int, default=0, help="Frame number to visualize")
    parser.add_argument("--camera", type=str, default="zed_mini", choices=["zed_mini", "custom"],
                       help="Camera preset to use (zed_mini or custom)")
    parser.add_argument("--fx", type=float, default=ZED_MINI_INTRINSICS["fx"], help="Camera focal length x")
    parser.add_argument("--fy", type=float, default=ZED_MINI_INTRINSICS["fy"], help="Camera focal length y")
    parser.add_argument("--cx", type=float, default=ZED_MINI_INTRINSICS["cx"], help="Camera principal point x")
    parser.add_argument("--cy", type=float, default=ZED_MINI_INTRINSICS["cy"], help="Camera principal point y")
    args = parser.parse_args()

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

    # Load RGB image
    frame_str = f"frame_{args.frame:06d}"
    rgb_path = rgb_dir / f"{frame_str}.png"
    if not rgb_path.exists():
        print(f"RGB image not found: {rgb_path}")
        return
    rgb = cv2.imread(str(rgb_path))
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    # Load depth map
    depth_path = depth_dir / f"{frame_str}.npz"
    if not depth_path.exists():
        print(f"Depth map not found: {depth_path}")
        return
    depth = load_depth_map(depth_path)

    # Create camera intrinsic matrix
    intrinsic = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])

    # Create point cloud
    print("\nCreating point cloud...")
    pcd = create_point_cloud(depth, rgb, intrinsic)
    
    # Add coordinate frame
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100)  # 100mm size
    
    # Visualize point cloud
    print("Displaying point cloud... Close the window to exit.")
    o3d.visualization.draw_geometries([pcd, coordinate_frame])

    # Print some key parameters for verification
    print("\nKey Camera Parameters:")
    print(f"Camera Focal Length (fx): {fx}")
    print(f"Camera Focal Length (fy): {fy}")
    print(f"Principal Point (cx, cy): ({cx}, {cy})")
    print(f"Depth shape: {depth.shape}")
    print(f"Depth range: {np.min(depth):.2f}mm to {np.max(depth):.2f}mm")

if __name__ == "__main__":
    main() 
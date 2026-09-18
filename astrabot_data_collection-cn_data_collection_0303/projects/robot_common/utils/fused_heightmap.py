"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-08 13:56:18
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-08 14:24:11
FilePath: /code/projects/robot_learning/robot_learning/utils/fused_heightmap.py
Description: Fused heightmap from multiple depth images.
adapted from https://github.com/google-research/ravens.git
"""

import numpy as np
import open3d as o3d
import os
import time


def transform_pointcloud(points, transform):
    """Apply rigid transformation to 3D pointcloud.

    Args:
      points: HxWx3 float array of 3D points in camera coordinates.
      transform: 4x4 float array representing a rigid transformation matrix.

    Returns:
      points: HxWx3 float array of transformed 3D points.
    """
    padding = ((0, 0), (0, 0), (0, 1))
    homogen_points = np.pad(points.copy(), padding, "constant", constant_values=1)
    for i in range(3):
        points[Ellipsis, i] = np.sum(transform[i, :] * homogen_points, axis=-1)
    return points


def get_heightmap(points, colors, bounds, pixel_size):
    """Get top-down (z-axis) orthographic heightmap image from 3D pointcloud.

    Args:
      points: HxWx3 float array of 3D points in world coordinates.
      colors: HxWx3 uint8 array of values in range 0-255 aligned with points.
      bounds: 3x2 float array of values (rows: X,Y,Z; columns: min,max) defining
        region in 3D space to generate heightmap in world coordinates.
      pixel_size: float defining size of each pixel in meters.

    Returns:
      heightmap: HxW float array of height (from lower z-bound) in meters.
      colormap: HxWx3 uint8 array of backprojected color aligned with heightmap.
    """
    width = int(np.round((bounds[0, 1] - bounds[0, 0]) / pixel_size))
    height = int(np.round((bounds[1, 1] - bounds[1, 0]) / pixel_size))
    heightmap = np.zeros((height, width), dtype=np.float32)
    colormap = np.zeros((height, width, colors.shape[-1]), dtype=np.uint8)
    print(f"[FusedHeightmap] points shape: {points.shape}")
    print(f"[FusedHeightmap] colors shape: {colors.shape}")

    # Filter out 3D points that are outside of the predefined bounds.
    ix = (points[Ellipsis, 0] >= bounds[0, 0]) & (points[Ellipsis, 0] < bounds[0, 1])
    iy = (points[Ellipsis, 1] >= bounds[1, 0]) & (points[Ellipsis, 1] < bounds[1, 1])
    iz = (points[Ellipsis, 2] >= bounds[2, 0]) & (points[Ellipsis, 2] < bounds[2, 1])
    valid = ix & iy & iz
    print(f"[FusedHeightmap] len valid: {len(valid)}")
    points = points[valid]
    print(f"[FusedHeightmap] points shape: {points.shape}")
    print(f"[FusedHeightmap] len points: {len(points)}")
    print(f"[FusedHeightmap] min points: {np.min(points[:, 0])}")
    print(f"[FusedHeightmap] max points: {np.max(points[:, 0])}")
    print(f"[FusedHeightmap] min points: {np.min(points[:, 1])}")
    print(f"[FusedHeightmap] max points: {np.max(points[:, 1])}")

    colors = colors[valid]

    # Sort 3D points by z-value, which works with array assignment to simulate
    # z-buffering for rendering the heightmap image.
    iz = np.argsort(points[:, -1])
    points, colors = points[iz], colors[iz]
    px = np.int32(np.floor((points[:, 0] - bounds[0, 0]) / pixel_size))
    py = np.int32(np.floor((points[:, 1] - bounds[1, 0]) / pixel_size))
    px = np.clip(px, 0, width - 1)
    py = np.clip(py, 0, height - 1)
    heightmap[py, px] = points[:, 2] - bounds[2, 0]
    for c in range(colors.shape[-1]):
        colormap[py, px, c] = colors[:, c]
    return heightmap, colormap


def get_pointcloud(depth, intrinsics, distortion_coefficients, crop_w, crop_h):
    """Get 3D pointcloud from perspective depth image.

    Args:
      depth: HxW float array of perspective depth in meters.
      intrinsics: 3x3 float array of camera intrinsics matrix.
      distortion_coefficients: 5-element array [k1, k2, p1, p2, k3] for
        inverse Brown-Conrady model (RealSense format) or None.
      crop_w: int, number of pixels to crop from width.
      crop_h: int, number of pixels to crop from height.

    Returns:
      points: HxWx3 float array of 3D points in camera coordinates.
    """
    height, width = depth.shape
    xlin = np.linspace(0, width - 1, width)
    ylin = np.linspace(0, height - 1, height)
    px, py = np.meshgrid(xlin, ylin)

    # Convert to normalized coordinates first (RealSense approach)
    px = (px - intrinsics[0, 2]) / intrinsics[0, 0]
    py = (py - intrinsics[1, 2]) / intrinsics[1, 1]

    # Apply inverse Brown-Conrady distortion correction in normalized space
    if distortion_coefficients is not None:
        r2 = px * px + py * py
        f = (
            1
            + distortion_coefficients[0] * r2
            + distortion_coefficients[1] * r2 * r2
            + distortion_coefficients[4] * r2 * r2 * r2
        )
        ux = (
            px * f
            + 2 * distortion_coefficients[2] * px * py
            + distortion_coefficients[3] * (r2 + 2 * px * px)
        )
        uy = (
            py * f
            + 2 * distortion_coefficients[3] * px * py
            + distortion_coefficients[2] * (r2 + 2 * py * py)
        )
        px = ux
        py = uy

    # Calculate 3D points
    point_x = depth * px
    point_y = depth * py

    points = np.float32([point_x, point_y, depth]).transpose(1, 2, 0)
    print(f"[FusedHeightmap] Depth min: {np.min(depth)}, max: {np.max(depth)}")
    points = points[0 : height - crop_h, 0 : width - crop_w]
    return points


def visualize_pointcloud(points, colors, title="Point Cloud"):
    """Visualize 3D pointcloud using Open3D with interactive point coordinate display.

    Args:
      points: Nx3 float array of 3D points.
      colors: Nx3 uint8 array of RGB colors.
      title: Title for the visualization window.
    """
    # Create a point cloud object
    pcd = o3d.geometry.PointCloud()

    # Reshape points to Nx3 if needed
    if len(points.shape) == 3:
        pts = points.reshape(-1, 3)
    else:
        pts = points

    # Reshape colors to Nx3 if needed
    if len(colors.shape) == 3:
        clrs = colors.reshape(-1, 3)
    else:
        clrs = colors

    # Set points
    pcd.points = o3d.utility.Vector3dVector(pts)

    # Set colors (normalize to [0, 1] range if needed)
    if clrs.dtype == np.uint8:
        clrs = clrs.astype(np.float32) / 255.0
    pcd.colors = o3d.utility.Vector3dVector(clrs)

    # Save point cloud as PLY file
    timestamp = int(time.time())
    safe_title = title.replace(" ", "_").replace("/", "_")
    ply_filename = f"pointcloud_{safe_title}_{timestamp}.ply"
    ply_path = os.path.join(".", ply_filename)

    success = o3d.io.write_point_cloud(ply_path, pcd)
    if success:
        print(f"[FusedHeightmap] Point cloud saved as: {ply_path}")
    else:
        print(f"[FusedHeightmap] Failed to save point cloud as PLY file")

    # Create coordinate frame
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)

    # Visualize with interactive point picking
    print(f"[FusedHeightmap] Visualizing {title} with {len(pts)} points")
    print(f"[FusedHeightmap] Instructions:")
    print(f"  - Press 'Shift + Left Click' to pick a point and see its coordinates")
    print(f"  - Press 'Q' or close window to continue")

    def pick_points(pcd):
        """Interactive point picking function"""
        vis = o3d.visualization.VisualizerWithEditing()
        vis.create_window(window_name=title)
        vis.add_geometry(pcd)
        vis.add_geometry(coordinate_frame)

        # Set view control for better interaction
        view_control = vis.get_view_control()
        view_control.set_front([0, 0, -1])
        view_control.set_up([0, -1, 0])

        print(
            f"[FusedHeightmap] Click on points to see coordinates, then press 'Q' to finish"
        )
        vis.run()  # This will open the interactive window

        # Get picked points
        picked_points = vis.get_picked_points()
        if picked_points:
            print(f"[FusedHeightmap] Picked {len(picked_points)} points:")
            for i, point_idx in enumerate(picked_points):
                if point_idx < len(pts):
                    coord = pts[point_idx]
                    print(
                        f"  Point {i + 1} (index {point_idx}): xyz = [{coord[0]:.6f}, {coord[1]:.6f}, {coord[2]:.6f}]"
                    )
        else:
            print(f"[FusedHeightmap] No points were picked")

        vis.destroy_window()

    # Run the interactive visualization
    pick_points(pcd)


def filter_pointcloud(
    xyz, colors, voxel_size=0.005, nb_neighbors=20, std_ratio=2.0, depth_scale=1.0
):
    """Filter point cloud to remove noise and outliers.

    Args:
        xyz: Nx3 float array of 3D points.
        colors: Nx3 uint8 array of RGB colors aligned with points.
        voxel_size: float, size of voxel for downsampling.
        nb_neighbors: int, number of neighbors for statistical outlier removal.
        std_ratio: float, standard deviation ratio for statistical outlier removal.
        depth_scale: float, scaling factor for depth values after filtering.

    Returns:
        filtered_xyz: Filtered point cloud.
        filtered_colors: Filtered colors.
    """
    # Convert to Open3D format
    pcd = o3d.geometry.PointCloud()

    # Reshape points to Nx3 if needed
    if len(xyz.shape) == 3:
        pts = xyz.reshape(-1, 3)
    else:
        pts = xyz

    # Reshape colors to Nx3 if needed
    if len(colors.shape) == 3:
        clrs = colors.reshape(-1, 3)
    else:
        clrs = colors

    # Set points
    pcd.points = o3d.utility.Vector3dVector(pts)

    # Set colors (normalize to [0, 1] range if needed)
    if clrs.dtype == np.uint8:
        clrs = clrs.astype(np.float32) / 255.0
    pcd.colors = o3d.utility.Vector3dVector(clrs)

    # 1. Voxel downsampling (optional, helps with performance)
    print(f"[FusedHeightmap] Original point cloud has {len(pts)} points")
    # downsampled_pcd = pcd.voxel_down_sample(voxel_size)
    # print(f"[FusedHeightmap] Downsampled point cloud has {len(downsampled_pcd.points)} points")

    # 2. Statistical outlier removal
    filtered_pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors, std_ratio=std_ratio
    )
    print(
        f"[FusedHeightmap] Filtered point cloud has {len(filtered_pcd.points)} points"
    )

    # Convert back to numpy arrays
    filtered_xyz = np.asarray(filtered_pcd.points)
    filtered_colors = np.asarray(filtered_pcd.colors)

    # Convert colors back to uint8 if needed
    if colors.dtype == np.uint8:
        filtered_colors = (filtered_colors * 255).astype(np.uint8)

    return filtered_xyz, filtered_colors


def reconstruct_heightmaps(color, depth, configs, bounds, pixel_size, crop_w, crop_h):
    """Reconstruct top-down heightmap views from multiple 3D pointclouds."""
    heightmaps, colormaps = [], []
    for i, (color, depth, config) in enumerate(zip(color, depth, configs)):
        intrinsics = np.array(config["intrinsics"]).reshape(3, 3)
        # distortion_coefficients = np.array(config["distortion_coefficients"]).reshape(5)
        distortion_coefficients = None
        xyz = get_pointcloud(depth, intrinsics, distortion_coefficients, crop_w, crop_h)
        print(f"[FusedHeightmap] xyz shape: {xyz.shape}")
        color = color[0 : depth.shape[0] - crop_h, 0 : depth.shape[1] - crop_w]

        # # Convert the color image to the right format if needed
        # if len(color.shape) == 3 and color.shape[2] == 3:
        #     color_rgb = color
        # else:
        #     # If grayscale, convert to RGB
        #     color_rgb = np.stack([color] * 3, axis=2)

        # Apply transformation
        extrinsics = config["extrinsics"]
        xyz = transform_pointcloud(xyz, extrinsics)

        print(
            f"[FusedHeightmap] after transform x min: {np.min(xyz[:, :, 0])}, max: {np.max(xyz[:, :, 0])}"
        )
        print(
            f"[FusedHeightmap] after transform y min: {np.min(xyz[:, :, 1])}, max: {np.max(xyz[:, :, 1])}"
        )
        print(
            f"[FusedHeightmap] filtered z min: {np.min(xyz[:, 2])}, max: {np.max(xyz[:, 2])}"
        )

        # visualize_pointcloud(xyz, color, title=f"Point Cloud {i}")

        # 首先过滤无效点（深度为0的点）
        xyz_flat = xyz.reshape(-1, 3)
        color_flat = color.reshape(-1, 3)
        valid_mask = xyz_flat[:, 2] > 0
        xyz_valid = xyz_flat[valid_mask]
        color_valid = color_flat[valid_mask]

        # Apply point cloud filtering to remove noise and outliers
        print(f"[FusedHeightmap] Filtering point cloud for camera {i + 1}")
        filtered_xyz, filtered_colors = filter_pointcloud(
            xyz_valid,
            color_valid,
            voxel_size=0.005,  # 5mm voxel size
            nb_neighbors=30,  # 减少邻居数，减轻过滤效果
            std_ratio=2.5,  # 增大标准差比例，减少剔除
        )

        # Generate heightmap and colormap from filtered point cloud
        heightmap, colormap = get_heightmap(
            filtered_xyz, filtered_colors, bounds, pixel_size
        )
        print(
            f"[FusedHeightmap] colormap min: {np.min(colormap)}, max: {np.max(colormap)}"
        )
        print(
            f"[FusedHeightmap] heightmap min: {np.min(heightmap)}, max: {np.max(heightmap)}"
        )
        heightmaps.append(heightmap)
        colormaps.append(colormap)
    return heightmaps, colormaps


def get_fused_heightmap(obs, configs, bounds, pix_size, crop_w, crop_h):
    """Reconstruct orthographic heightmaps with segmentation masks."""
    heightmaps, colormaps = reconstruct_heightmaps(
        obs["color"], obs["depth"], configs, bounds, pix_size, crop_w, crop_h
    )

    colormaps = np.float32(colormaps)
    heightmaps = np.float32(heightmaps)

    # Fuse maps from different views.
    valid = np.sum(colormaps, axis=3) > 0
    repeat = np.sum(valid, axis=0)
    # print(f"[FusedHeightmap] repeat {repeat}")
    # print(f"[FusedHeightmap] valid {valid}")
    repeat[repeat == 0] = 1
    cmap = np.sum(colormaps, axis=0) / repeat[Ellipsis, None]
    cmap = np.uint8(np.round(cmap))
    hmap = np.max(heightmaps, axis=0)  # Max to handle occlusions.
    return cmap, hmap

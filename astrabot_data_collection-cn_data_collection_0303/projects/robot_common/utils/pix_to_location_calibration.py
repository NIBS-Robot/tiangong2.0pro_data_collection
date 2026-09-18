'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-02 11:01:19
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-04 19:20:18
FilePath: /code/projects/robot_learning/robot_learning/utils/pix_to_location_calibration.py
Description: Hand-eye calibration and workspace to pixel transformation utilities
'''

import numpy as np
import cv2
from typing import Tuple, Optional

class WorkspaceCalibration:
    """
    Class for workspace calibration with wrist camera.
    Uses hand-eye calibration to convert between pixel and robot coordinates.
    """
    
    def __init__(self, 
                 workspace_size: float = 32.0,    # Size of workspace in cm (32x32)
                 image_size: int = 320,           # Size of cropped image (320x320)
                 camera_to_ee: Optional[np.ndarray] = None,  # Camera to end-effector transformation (4x4)
                 ee_to_base: Optional[np.ndarray] = None):   # End-effector to base transformation (4x4)
        """
        Initialize the workspace calibration with pre-calculated hand-eye calibration parameters.
        
        Args:
            workspace_size: Size of the workspace in cm (default: 32.0)
            image_size: Size of the cropped image in pixels (default: 320)
            camera_to_ee: Camera to end-effector transformation matrix (4x4)
            ee_to_base: End-effector to base transformation matrix (4x4)
        """
        self.workspace_size = workspace_size
        self.image_size = image_size
        
        # Hand-eye calibration transformation matrices
        self.camera_to_ee = camera_to_ee
        self.ee_to_base = ee_to_base
        self.camera_to_base = None
        
        # Initialize transformation matrices for pixel to world conversion
        self.pixel_to_world_matrix = None
        self.world_to_pixel_matrix = None
        
        # Crop parameters (initialized during calibration)
        self.crop_x = 0
        self.crop_y = 0
        self.crop_width = self.image_size
        self.crop_height = self.image_size
        
        # Workspace corners in robot base coordinates
        # These will be set during calibration
        self.workspace_corners_world = None
        
        # Last captured image
        self.last_image = None
        
        # Update camera_to_base if we have both transforms
        self.update_camera_to_base()
    
    def update_camera_to_base(self):
        """Update the camera to base transformation if we have both camera_to_ee and ee_to_base"""
        if self.camera_to_ee is not None and self.ee_to_base is not None:
            self.camera_to_base = np.dot(self.ee_to_base, self.camera_to_ee)
            return True
        return False
    
    def update_ee_to_base(self, ee_to_base: np.ndarray):
        """
        Update the end-effector to base transformation matrix
        
        Args:
            ee_to_base: End-effector to base transformation matrix (4x4)
        
        Returns:
            True if update was successful
        """
        self.ee_to_base = ee_to_base
        return self.update_camera_to_base()
    
    def process_camera_image(self, image_frame, depth_map=None):
        """
        Process camera image from Dora node
        
        Args:
            image_frame: RGB image data from camera node
            depth_map: Optional depth map corresponding to the RGB image
            
        Returns:
            Cropped RGB image as numpy array (320x320x3)
        """
        # Reshape from flattened array
        frame = image_frame

        # Crop the image to the workspace
        if hasattr(self, 'crop_x') and hasattr(self, 'crop_y'):
            # frame_cropped = frame[
            #     self.crop_y:self.crop_y+self.crop_height, 
            #     self.crop_x:self.crop_x+self.crop_width
            # ]
            
            # # Resize to desired size if needed
            # if frame_cropped.shape[0] != self.image_size or frame_cropped.shape[1] != self.image_size:
            #     frame_cropped = cv2.resize(frame_cropped, (self.image_size, self.image_size))
            # self.last_image = frame_cropped.copy()
            u = [160, 426, 460, 200]
            v = [35, 15, 275, 290]

            # 构造源点坐标（四边形）
            src_pts = np.array(list(zip(u, v)), dtype=np.float32)

            # 计算目标尺寸（这里我们用包围矩形的宽和高）
            width = int(max(np.linalg.norm(src_pts[0] - src_pts[1]),
                            np.linalg.norm(src_pts[2] - src_pts[3])))
            height = int(max(np.linalg.norm(src_pts[0] - src_pts[3]),
                            np.linalg.norm(src_pts[1] - src_pts[2])))

            # 目标点是一个矩形视图
            dst_pts = np.array([
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1]
            ], dtype=np.float32)

            # 计算透视变换矩阵并应用
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(frame, M, (width, height))
            frame_cropped = cv2.resize(warped, (self.image_size, self.image_size))
            return frame_cropped
        else:
            # If not calibrated yet, return center crop
            h, w = frame.shape[:2]
            center_x = w // 2
            center_y = h // 2
            half_size = self.image_size // 2
            
            x1 = max(0, center_x - half_size)
            y1 = max(0, center_y - half_size)
            x2 = min(w, center_x + half_size)
            y2 = min(h, center_y + half_size)
            
            # Store crop coordinates for future use
            self.crop_x = x1
            self.crop_y = y1
            self.crop_width = x2 - x1
            self.crop_height = y2 - y1
            
            frame_cropped = frame[y1:y2, x1:x2]
            
            # Resize to make sure it's the right size
            frame_cropped = cv2.resize(frame_cropped, (self.image_size, self.image_size))

            self.last_image = frame_cropped.copy()

            return frame_cropped
    
    def set_crop_region(self, x: int, y: int, width: int, height: int):
        """
        Set the crop region for the workspace
        
        Args:
            x: X coordinate of the top-left corner
            y: Y coordinate of the top-left corner
            width: Width of the crop region
            height: Height of the crop region
        """
        self.crop_x = x
        self.crop_y = y
        self.crop_width = width
        self.crop_height = height
    
    def calibrate_workspace(self, workspace_corners_world, u, v):
        """
        Define the workspace by providing corners in robot base coordinates.
        Sets up the mapping between pixel and world coordinates.
        
        Args:
            workspace_corners_world: Workspace corners in world coordinates
            
        Returns:
            True if calibration was successful
        """
        # Set workspace corners
        self.workspace_corners_world = workspace_corners_world

        # Calculate the transformation matrix between pixel and world coordinates
        # This assumes a simple affine transformation
        # Pixel coordinates of the corners (in the 320x320 image)
        pixel_corners = np.array([
            [0, 0],                           # top-left
            [0, self.image_size-1],            # bottom-left
            [self.image_size-1, 0],           # top-right
            [self.image_size-1, self.image_size-1]  # bottom-right
        ], dtype=np.float32)
        
        # World coordinates of the corners (x, y only)
        world_corners = np.array([
            [self.workspace_corners_world[0][0], self.workspace_corners_world[0][1]],
            [self.workspace_corners_world[1][0], self.workspace_corners_world[1][1]],
            [self.workspace_corners_world[2][0], self.workspace_corners_world[2][1]],
            [self.workspace_corners_world[3][0], self.workspace_corners_world[3][1]]
        ], dtype=np.float32)

        print(f"Pixel corners: {pixel_corners}")
        print(f"World corners: {world_corners}")
        
        # Calculate transformation matrices
        self.pixel_to_world_matrix = cv2.getPerspectiveTransform(pixel_corners, world_corners)
        self.world_to_pixel_matrix = cv2.getPerspectiveTransform(world_corners, pixel_corners)

        print(f"Pixel to world matrix: {self.pixel_to_world_matrix}")
        print(f"World to pixel matrix: {self.world_to_pixel_matrix}")
        
        return True
    
    def to_world_location(self, u: int, v: int) -> Tuple[float, float, float]:
        """
        Convert pixel coordinates to world coordinates
        
        Args:
            u: X pixel coordinate (0-319)
            v: Y pixel coordinate (0-319)
            
        Returns:
            X, Y, Z coordinates in robot base frame (mm)
        """
        if self.pixel_to_world_matrix is None:
            raise RuntimeError("Workspace calibration not performed. Run calibrate_workspace first.")
        
        # Convert pixel coordinates to homogeneous coordinates
        pixel_coords = np.array([[u, v, 1]], dtype=np.float32)
        
        # Apply transformation
        world_coords = np.dot(self.pixel_to_world_matrix, pixel_coords.T).T
        
        # Convert back from homogeneous coordinates
        world_coords = world_coords[0, :2] / world_coords[0, 2] if world_coords[0, 2] != 0 else world_coords[0, :2]
        
        # Calculate appropriate Z height from workspace
        z = self.workspace_corners_world[0][2] + 200.0  # 10mm above the workspace
        
        # Return X, Y, Z coordinates
        return world_coords[0], world_coords[1], z
    
    def to_world_location_with_intrinsics(self, u: int, v: int, depth: float, intrinsic_matrix: np.ndarray) -> Tuple[float, float, float]:
        """
        Convert pixel coordinates to world coordinates using camera intrinsics and depth
        
        Args:
            u: X pixel coordinate in the cropped image (0-319)
            v: Y pixel coordinate in the cropped image (0-319)
            depth: Depth value at pixel (u, v) in mm
            intrinsic_matrix: Camera intrinsic matrix (3x3)
            
        Returns:
            X, Y, Z coordinates in robot base frame (mm)
        """
        # Convert pixel coordinates to original image coordinates
        u_original = u + self.crop_x
        v_original = v + self.crop_y
        
        # Extract camera intrinsic parameters
        fx = intrinsic_matrix[0, 0]
        fy = intrinsic_matrix[1, 1]
        cx = intrinsic_matrix[0, 2]
        cy = intrinsic_matrix[1, 2]
        
        # Convert pixel to 3D point in camera frame
        X_camera = (u_original - cx) * depth / fx
        Y_camera = (v_original - cy) * depth / fy
        Z_camera = depth
        
        # Create 3D point in camera frame
        point_camera = np.array([X_camera, Y_camera, Z_camera, 1.0])
        
        # Transform point from camera frame to base frame
        if self.camera_to_base is None:
            if not self.update_camera_to_base():
                raise RuntimeError("Camera to base transformation not available. Set camera_to_ee and ee_to_base first.")
        
        # Apply transformation
        point_base = np.dot(self.camera_to_base, point_camera)
        
        # Return X, Y, Z coordinates in base frame
        return point_base[0], point_base[1], point_base[2]
    
    def world_to_pixel_with_intrinsics(self, x: float, y: float, z: float, intrinsic_matrix: np.ndarray) -> Tuple[int, int]:
        """
        Convert world coordinates to pixel coordinates using camera intrinsics
        
        Args:
            x, y, z: Coordinates in robot base frame (mm)
            intrinsic_matrix: Camera intrinsic matrix (3x3)
            
        Returns:
            U, V pixel coordinates
        """
        # 创建基座坐标系中的点
        point_base = np.array([x, y, z, 1.0])
        
        # 如果没有相机到基座的变换矩阵，则无法进行转换
        if self.camera_to_base is None:
            if not self.update_camera_to_base():
                raise RuntimeError("Camera to base transformation not available")
        
        # calculate the inverse of camera_to_base(base_to_camera)
        base_to_camera = np.linalg.inv(self.camera_to_base)
        
        # convert the point from base frame to camera frame
        point_camera = np.dot(base_to_camera, point_base)
        
        # extract the 3D coordinates in the camera frame
        X_camera = point_camera[0]
        Y_camera = point_camera[1]
        Z_camera = point_camera[2]
        
        # use the intrinsic matrix to project the 3D point to the image plane
        fx = intrinsic_matrix[0, 0]
        fy = intrinsic_matrix[1, 1]
        cx = intrinsic_matrix[0, 2]
        cy = intrinsic_matrix[1, 2]
        
        # projection formula
        u = int((X_camera * fx / Z_camera) + cx)
        v = int((Y_camera * fy / Z_camera) + cy)
        
        # convert the coordinates from the original image to the cropped image
        u_cropped = u - self.crop_x
        v_cropped = v - self.crop_y
        
        # ensure the coordinates are within the cropped image
        u_cropped = max(0, min(u_cropped, self.crop_width - 1))
        v_cropped = max(0, min(v_cropped, self.crop_height - 1))
        
        return u, v
    
    def to_pixel_location(self, x: float, y: float) -> Tuple[int, int]:
        """
        Convert world coordinates to pixel coordinates
        
        Args:
            x: X coordinate in robot base frame (mm)
            y: Y coordinate in robot base frame (mm)
            
        Returns:
            U, V pixel coordinates
        """
        if self.world_to_pixel_matrix is None:
            raise RuntimeError("Workspace calibration not performed. Run calibrate_workspace first.")
        
        # Convert world coordinates to homogeneous coordinates
        world_coords = np.array([[x, y, 1]], dtype=np.float32)
        
        # Apply transformation
        pixel_coords = np.dot(self.world_to_pixel_matrix, world_coords.T).T
        
        # Convert back from homogeneous coordinates
        pixel_coords = pixel_coords[0, :2] / pixel_coords[0, 2] if pixel_coords[0, 2] != 0 else pixel_coords[0, :2]
        
        # Return integer pixel coordinates
        return int(pixel_coords[0]), int(pixel_coords[1])

    def get_visualization_image(self):
        """
        Get a visualization of the calibration
        
        Returns:
            Visualization image with workspace overlay
        """
        if self.last_image is None:
            return None
        
        # Create a copy of the original image
        vis_image = self.last_image.copy()
        
        # # If calibrated, draw the workspace
        # if self.pixel_to_world_matrix is not None and self.workspace_corners_world is not None:
        #     # Get pixel coordinates of workspace corners in the original image
        #     corners = []
        #     for corner in self.workspace_corners_world:
        #         u, v = self.to_pixel_location(corner[0], corner[1])
        #         # Convert from cropped coordinates to original image coordinates
        #         u_original = u + self.crop_x
        #         v_original = v + self.crop_y
        #         corners.append((u_original, v_original))
            
        #     # Draw workspace boundaries
        #     for i in range(4):
        #         cv2.line(vis_image, corners[i], corners[(i + 1) % 4], (0, 255, 0), 2)
            
        #     # Draw a grid
        #     grid_size = 4  # 4x4 grid
        #     for i in range(1, grid_size):
        #         # Calculate points along each dimension
        #         ratio = i / grid_size
                
        #         # Horizontal line points in original image coordinates
        #         h_start = self.to_pixel_location(
        #             self.workspace_corners_world[0][0] * (1-ratio) + self.workspace_corners_world[3][0] * ratio,
        #             self.workspace_corners_world[0][1] * (1-ratio) + self.workspace_corners_world[3][1] * ratio
        #         )
        #         h_end = self.to_pixel_location(
        #             self.workspace_corners_world[1][0] * (1-ratio) + self.workspace_corners_world[2][0] * ratio,
        #             self.workspace_corners_world[1][1] * (1-ratio) + self.workspace_corners_world[2][1] * ratio
        #         )
        #         h_start = (h_start[0] + self.crop_x, h_start[1] + self.crop_y)
        #         h_end = (h_end[0] + self.crop_x, h_end[1] + self.crop_y)
                
        #         # Vertical line points in original image coordinates
        #         v_start = self.to_pixel_location(
        #             self.workspace_corners_world[0][0] * (1-ratio) + self.workspace_corners_world[1][0] * ratio,
        #             self.workspace_corners_world[0][1] * (1-ratio) + self.workspace_corners_world[1][1] * ratio
        #         )
        #         v_end = self.to_pixel_location(
        #             self.workspace_corners_world[3][0] * (1-ratio) + self.workspace_corners_world[2][0] * ratio,
        #             self.workspace_corners_world[3][1] * (1-ratio) + self.workspace_corners_world[2][1] * ratio
        #         )
        #         v_start = (v_start[0] + self.crop_x, v_start[1] + self.crop_y)
        #         v_end = (v_end[0] + self.crop_x, v_end[1] + self.crop_y)
                
        #         # Draw the grid lines
        #         cv2.line(vis_image, h_start, h_end, (0, 0, 255), 1)
        #         cv2.line(vis_image, v_start, v_end, (0, 0, 255), 1)
        
        return vis_image
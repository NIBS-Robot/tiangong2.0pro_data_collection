'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-04-18 15:44:01
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-04-20 12:06:37
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/sam_depth_example.py
Description: 
'''
import os
import cv2
import numpy as np
import torch
import logging
from dora import Node
import yaml
from PIL import Image
from core.model_factory import ModelFactory
import json
import open3d as o3d
import time
import traceback
# Set up visualization if enabled via the VISUALIZE environment variable.
VISUALIZE = int(os.getenv("VISUALIZE", "0"))
if VISUALIZE:
    cv2.namedWindow("Segmentation", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)

class SegmentationProcessor:
    def __init__(self):
        # Load the YAML config file
        yaml_file = "../../../../robot_vision/config/samurai.yaml"
        with open(yaml_file, 'r') as f:
            config = yaml.safe_load(f)

        self.config = config
        prompt_config = config.get('prompt', {})
        self.prompt_type = prompt_config.get('type', 'point')  # Default to point
        self.point = prompt_config.get('point')
        print(f"Initialized SegmentationProcessor with point: {self.point}")
        
        # Create the SAM segmenter using the ModelFactory.
        self.segmenter = ModelFactory.create("samurai", config)
        self.logger = logging.getLogger(__name__)
        
        # Create a persistent Open3D visualizer if visualization is enabled
        self.VISUALIZE_pcd = int(os.getenv("VISUALIZE_pcd", "0"))
        if self.VISUALIZE_pcd:
            self.vis = o3d.visualization.Visualizer()
            self.vis.create_window()
            
            # Set rendering options
            opt = self.vis.get_render_option()
            opt.background_color = np.array([0.1, 0.1, 0.1])
            opt.point_size = 5.0  # Larger points for better visibility
            
            # We need to create a PERSISTENT point cloud object to update
            self.pcd_for_vis = o3d.geometry.PointCloud()
            self.vis.add_geometry(self.pcd_for_vis)
            
            # Add a coordinate frame for reference 
            coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
            self.vis.add_geometry(coord_frame)
            
            # Set this flag to true since we've already added the point cloud
            self.pcd_added = True
    
    def update_point_cloud(self, pcd):
        """Update the point cloud visualization non-blockingly"""
        if not self.VISUALIZE_pcd or pcd is None:
            return
        
        try:
            # 1. Copy points from the input point cloud to our persistent one
            points = np.asarray(pcd.points)
            if len(points) == 0:
                print("Warning: Empty point cloud, nothing to update")
                return
            
            # 2. Update the points in our persistent point cloud
            self.pcd_for_vis.points = o3d.utility.Vector3dVector(points)
            
            # 3. Update the colors too
            if hasattr(pcd, 'colors') and len(pcd.colors) > 0:
                self.pcd_for_vis.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors))
            else:
                # If no colors in source point cloud, create some
                colors = np.ones((len(points), 3)) * np.array([1.0, 0.5, 0.0])  # Bright orange
                self.pcd_for_vis.colors = o3d.utility.Vector3dVector(colors)
            
            # 4. Update the visualizer with the modified point cloud
            print("Updating point cloud")
            self.vis.update_geometry(self.pcd_for_vis)
            
            # 5. Reset view occasionally to see everything
            view_control = self.vis.get_view_control()
            view_control.set_zoom(0.8)
            
            # 6. Update the rendering
            self.vis.poll_events()
            self.vis.update_renderer()
            
            print(f"Updated point cloud with {len(points)} points")
        
        except Exception as e:
            print(f"Error updating point cloud: {str(e)}")

    def process_frame(self, color_image, depth=None, intrinsics=None, point=None):
        try:
            # Assume the incoming color_image is in BGR format (as is common with OpenCV),
            # so we convert it to RGB.
            color_image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            self.logger.error("Error converting image: " + str(e))
            return None, None

        print("Starting segmentation...")
        # Convert the NumPy array image into a PIL Image.
        image = Image.fromarray(color_image_rgb).convert("RGB")
        
        # Perform segmentation.
        result = self.segmenter.segment(image=image, depth=depth, intrinsics=intrinsics, point=point)
        print("Segmentation completed")
        
        # Check if depth and intrinsics are provided to determine expected return values
        if depth is not None and intrinsics is not None:
            # With depth and intrinsics - expect 4 return values
            try:
                mask, score, visualization, pcd = result
                
                # Always save the point cloud to a file as a backup
                if pcd is not None:
                    timestamp = int(time.time())
                    output_path = f"/tmp/pointcloud_{timestamp}.ply"
                    o3d.io.write_point_cloud(output_path, pcd)
                    print(f"Saved point cloud to {output_path}")
                
                # Try visualization
                if pcd is not None and self.VISUALIZE_pcd:
                    self.update_point_cloud(pcd)
            except Exception as e:
                print(f"Error: {e}")
                traceback.print_exc()
                # Fall back to just getting the first three return values
                mask, score, visualization = result[:3]
        else:
            # Without depth - expect 3 return values
            mask, score, visualization = result
            print("Got mask, score, and visualization (no depth)")
        
        print("Processing visualization")
        # Convert the visualization (or original image) to BGR format for OpenCV
        if visualization is not None:
            # If visualization is already a NumPy array
            annotated_image = cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
        else:
            # If no visualization is provided, use the original image
            annotated_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        return annotated_image, mask

def main():
    segmentation_processor = SegmentationProcessor()
    torch.cuda.empty_cache()

    node = Node()
    K = None  # Initialize intrinsics variable
    frame_count = 0
    depth = None
    for event in node:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if event["type"] == "INPUT":
                if event["id"] == "reset":
                    frame_count = 0
                    segmentation_processor.logger.info("Resetting segmentation processor state.")
                
                elif event["id"] == "intrinsics":
                    # Convert PyArrow to string first
                    intrinsics_str = event["value"][0].as_py()
                    # Parse the string as JSON
                    intrinsics = json.loads(intrinsics_str)
                    # Now we know intrinsics exists
                    fx = float(intrinsics["fx"])
                    fy = float(intrinsics["fy"])
                    ppx = float(intrinsics["ppx"])
                    ppy = float(intrinsics["ppy"])

                    K = np.array([[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]])
                
                elif event["id"] == "depth":
                    shape = event["metadata"]["shape"]
                    depth = event["value"].to_numpy()
                    depth = depth.reshape(shape)
                
                elif event["id"] == "image":
                    frame_count += 1
                    try:
                        # Retrieve the shape from metadata and reconstruct the NumPy image.
                        shape = event["metadata"]["shape"]
                        color_array = event["value"].to_numpy()
                        color_image = color_array.reshape(shape)
                    except Exception as e:
                        segmentation_processor.logger.error(f"Error processing image event: {str(e)}")
                        torch.cuda.empty_cache()
                        continue

                    # Process the current frame to obtain segmentation results.
                    if depth is not None and K is not None:
                        print("Processing frame with depth and intrinsics")
                        annotated_image, mask = segmentation_processor.process_frame(color_image, depth=depth, intrinsics=K, point=segmentation_processor.point)
                    else:
                        annotated_image, mask = segmentation_processor.process_frame(color_image, point=segmentation_processor.point)

                    # If visualization is enabled, display the annotated image and mask.
                    if VISUALIZE:
                        cv2.imshow("Segmentation", annotated_image)
                        if mask is not None:
                            # Ensure the mask is in uint8 format for display.
                            if mask.dtype != np.uint8:
                                mask_disp = (mask * 255).astype(np.uint8) if mask.max() <= 1.0 else mask.astype(np.uint8)
                            else:
                                mask_disp = mask
                            cv2.imshow("Mask", mask_disp)
                        cv2.waitKey(1)

                elif event["id"] == "test":
                    print("Test event received")

if __name__ == "__main__":
    main()

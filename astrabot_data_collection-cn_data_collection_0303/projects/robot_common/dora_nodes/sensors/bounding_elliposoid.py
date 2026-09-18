'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-04-10 18:59:51
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-15 22:31:37
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/bounding_elliposoid.py
Description: 
'''

import os
import cv2
# Create and show window
# Now import SAM2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from gui.interactive_utils import image_to_torch, index_numpy_to_one_hot_torch
from cutie.inference.inference_core import InferenceCore
from cutie.utils.get_default_model import get_default_model
import numpy as np
import torch
import argparse
import logging
from dora import Node
import pyarrow as pa
import json
from google import genai
from google.genai import types
from PIL import Image
import io
import importlib.resources
# Add these imports for ellipsoid calculation
from scipy.linalg import eigh
import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D

VISUALIZE = int(os.getenv("VISUALIZE", "0"))
if VISUALIZE:
    cv2.namedWindow("Test Window", cv2.WINDOW_NORMAL)


class SegmentationProcessor:
    def __init__(self, model_path):
        self.device = "cuda"
        self.HEIGHT = 480
        self.WIDTH = 640
        self.CHANNELS = 3
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        # Initialize models
        self.sam2_predictor = self._initialize_sam2(model_path)
        self.processor = self._initialize_cutie()

        # Initialize Gemini client
        self.client = genai.Client(api_key="AIzaSyAR5Q21VowIywopVtFOgEYbvkWWKLfYuvE")
        self.model_name = "gemini-2.0-flash"
        self.bounding_box_system_instructions = """
            Return bounding boxes as a JSON array with labels. Never return masks or code fencing. Limit to 5 objects.
            If an object is present multiple times, name them according to their unique characteristic (colors, size, position, unique characteristics, etc..).
            """

        # Add parameters for ellipsoid calculation
        self.confidence_interval = 0.95  # 95% confidence interval for ellipsoid
        self.min_points = 10  # Minimum number of points needed for ellipsoid calculation

    def _initialize_cutie(self):
        model = get_default_model()
        inference_core = InferenceCore(model, cfg=model.cfg)
        return inference_core

    def _initialize_sam2(self, model_path):
        model_cfg = self._determine_model_cfg(model_path)
        model = build_sam2(model_cfg, model_path)
        return SAM2ImagePredictor(model)

    def _determine_model_cfg(self, model_path):
        sam2_root = ""
        if "large" in model_path:
            return os.path.join(sam2_root, "configs/samurai/sam2.1_hiera_l.yaml")
        elif "base_plus" in model_path:
            return os.path.join(sam2_root, "configs/samurai/sam2.1_hiera_b+.yaml")
        elif "small" in model_path:
            return os.path.join(sam2_root, "configs/samurai/sam2.1_hiera_s.yaml")
        elif "tiny" in model_path:
            return os.path.join(sam2_root, "configs/samurai/sam2.1_hiera_t.yaml")
        else:
            raise ValueError("Unknown model size in path!")

    def _parse_json(self, json_output):
        lines = json_output.splitlines()
        for i, line in enumerate(lines):
            if line == "```json":
                json_output = "\n".join(lines[i + 1:])
                json_output = json_output.split("```")[0]
                break
        return json_output

    def get_bounding_boxes(self, prompt, pil_image):
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[prompt, pil_image],
            config=types.GenerateContentConfig(
                system_instruction=self.bounding_box_system_instructions,
                temperature=0.5,
            ),
        )
        self.logger.info("Generated bounding boxes from prompt")
        print(f"Generated bounding boxes from prompt: {response.text}")

        bounding_boxes = self._parse_json(response.text)
        bounding_boxes = json.loads(bounding_boxes)
        print(f"Bounding boxes: {bounding_boxes}")
        print(f"Bounding boxes type: {type(bounding_boxes)}")
        print(f"Bounding boxes shape: {len(bounding_boxes)}")

        if isinstance(bounding_boxes, list) and len(bounding_boxes) > 1:
            print("Multiple objects detected. Please provide a more specific prompt.")
            return None

        bounding_box = bounding_boxes[0]
        # Convert normalized coordinates to absolute coordinates
        abs_y1 = int(bounding_box["box_2d"][0] / 1000 * self.HEIGHT)
        abs_x1 = int(bounding_box["box_2d"][1] / 1000 * self.WIDTH)
        abs_y2 = int(bounding_box["box_2d"][2] / 1000 * self.HEIGHT)
        abs_x2 = int(bounding_box["box_2d"][3] / 1000 * self.WIDTH)

        # Calculate center point
        center_x = int((abs_x1 + abs_x2) / 2)
        center_y = int((abs_y1 + abs_y2) / 2)

        print(f"Center point: {center_x}, {center_y}")
        return [center_x, center_y]

    def calculate_bounding_ellipsoid(self, points_3d, mask):
        """
        Calculate a bounding ellipsoid for the 3D points within the mask.
        Z-axis will always point up (0,0,1), and X-axis will always be shorter than Y-axis.
        
        Args:
            points_3d: Point cloud data (N, 3)
            mask: Binary mask indicating which pixels belong to the object
            
        Returns:
            center: Center of the ellipsoid
            radii: Radii of the ellipsoid along its principal axes
            rotation: Rotation matrix for the ellipsoid
        """
        if points_3d is None or mask is None:
            self.logger.warning("No points or mask provided for ellipsoid calculation")
            return None, None, None
            
        # Reshape mask to match image dimensions
        h, w = self.HEIGHT, self.WIDTH
        mask_2d = mask.reshape(h, w)
        
        # Get indices of masked pixels
        y_indices, x_indices = np.where(mask_2d > 0)
        
        if len(y_indices) == 0:
            self.logger.warning("No points in mask for ellipsoid calculation")
            return None, None, None
            
        # Extract 3D points corresponding to masked pixels
        points = []
        for y, x in zip(y_indices, x_indices):
            # Get the corresponding 3D point from the point cloud
            point = points_3d[y, x]
            # Check if the point is valid (not NaN or infinite)
            if np.all(np.isfinite(point)) and not np.all(point == 0):
                points.append(point)
                
        points = np.array(points)
        
        if len(points) < self.min_points:
            self.logger.warning(f"Not enough valid points ({len(points)}) for ellipsoid calculation")
            return None, None, None
            
        # Calculate mean and covariance
        center = np.mean(points, axis=0)
        cov = np.cov(points, rowvar=False)  # noqa: F841
        
        # Define our coordinate system with fixed axes
        # Z-axis is always up (0,0,1)
        z_axis = np.array([0, 0, 1])
        
        # Find the principal components in the XY plane
        # Project the data onto the XY plane
        points_xy = points.copy()
        points_xy[:, 2] = 0  # Zero out Z component
        
        # Calculate covariance in XY plane
        cov_xy = np.cov(points_xy, rowvar=False)[:2, :2]
        eigenvalues_xy, eigenvectors_xy = eigh(cov_xy)
        
        # Sort eigenvalues and eigenvectors in ascending order
        idx = eigenvalues_xy.argsort()
        eigenvalues_xy = eigenvalues_xy[idx]
        eigenvectors_xy = eigenvectors_xy[:, idx]
        
        # Create 3D axes from the 2D eigenvectors
        # X-axis is the shorter axis in the XY plane
        x_axis = np.zeros(3)
        x_axis[:2] = eigenvectors_xy[:, 0]  # Shortest axis in XY plane
        
        # Y-axis is the longer axis in the XY plane
        y_axis = np.zeros(3)
        y_axis[:2] = eigenvectors_xy[:, 1]  # Longest axis in XY plane
        
        # Ensure orthogonality
        y_axis = y_axis - np.dot(y_axis, x_axis) * x_axis
        y_axis = y_axis / np.linalg.norm(y_axis)
        
        # Ensure x_axis is orthogonal to both y_axis and z_axis
        x_axis = np.cross(y_axis, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)
        
        # Double-check y_axis is orthogonal to both x_axis and z_axis
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)
        
        # Create the rotation matrix with our fixed axes
        rotation = np.column_stack((x_axis, y_axis, z_axis))
        
        # Calculate radii of the ellipsoid
        # Using chi-square distribution for confidence interval
        chi2_val = 7.815  # Chi-square value for 3 DOF and 95% confidence
        
        # Calculate the extent of points along each of our new axes
        projected_points = np.dot(points - center, rotation)
        variances = np.var(projected_points, axis=0)
        
        # Calculate radii based on variances along our fixed axes
        radii = np.sqrt(variances * chi2_val)
        
        # Ensure x-axis radius is smaller than y-axis radius
        if radii[0] > radii[1]:
            # Swap x and y axes
            rotation[:, [0, 1]] = rotation[:, [1, 0]]
            radii[0], radii[1] = radii[1], radii[0]
        
        return center, radii, rotation


def main(args):
    segmentation_processor = SegmentationProcessor(args.model_path)
    torch.cuda.empty_cache()

    node = Node()
    num_points = 1
    all_points = []
    frame_count = 0
    im = None
    voice_input = False
    prompt = None

    for event in node:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if event["type"] == "INPUT":
                if event["id"] == "reset":
                    num_points = 1
                    all_points = []
                    im = None
                    prompt = None

                if event["id"] == "voice_input_trigger":
                    voice_input = not voice_input

                # TODO: use prompt to get the object to segment
                # choose one between prompt (text input or voice input) and uv_data (click on the object)
                if event["id"] == "text_input":
                    # Extract string from PyArrow array and ensure it's a string
                    prompt = str(event["value"][0].as_py())
                    print(f"Received prompt: {prompt}")
                    segmentation_processor.logger.info(f"Received prompt: {prompt}")
                    print("Waiting for next image frame...")

                if event["id"] == "voice_input":
                    # Only process voice input when enabled
                    if not voice_input:
                        print("Voice input is disabled")
                        continue
                    if prompt is not None:
                        print("Prompt is not None, skip voice input")
                        continue
                    try:
                        # Extract string from PyArrow array and ensure it's a string
                        prompt_str = event["value"][0].as_py()
                        print(f"Received voice input: {prompt_str}")
                        segmentation_processor.logger.info(
                            f"Received voice input: {prompt_str}"
                        )

                        # Parse JSON string and extract text
                        prompt_dict = json.loads(prompt_str)
                        prompt = prompt_dict.get("text", "")
                        print(f"Received voice input: {prompt}")

                        # Skip empty or nospeech text
                        if not prompt or prompt_dict.get("language") == "nospeech":
                            segmentation_processor.logger.info(
                                "Skipping empty or nospeech input"
                            )
                            prompt = None

                    except KeyError as e:
                        segmentation_processor.logger.error(
                            f"Missing key in voice input: {e}"
                        )
                        continue

                if event["id"] == "uv_data":
                    if event["value"]:
                        segmentation_processor.logger.info(
                            f"Received UV data: {event['value']}"
                        )
                        # Get UV data string
                        uv_data_str = event["value"][0].as_py()
                        segmentation_processor.logger.info(
                            f"UV data string: {uv_data_str}"
                        )

                        # Parse JSON and get coordinates
                        uv_data = json.loads(uv_data_str)
                        segmentation_processor.logger.info(f"Parsed UV data: {uv_data}")

                        # Convert normalized coordinates (0-1) to image coordinates
                        x = int(
                            uv_data["intersectionPoint"]["x"] * segmentation_processor.WIDTH
                        )
                        y = int(
                            uv_data["intersectionPoint"]["y"] * segmentation_processor.HEIGHT
                        )
                        point = [x, y]
                        # Only append if point is not already in the list
                        if point not in all_points:
                            all_points.append(point)

                if event["id"] == "pcd":
                    pcd_array = event["value"].to_numpy()
                    pcd = pcd_array.reshape(event["metadata"]["shape"])
                    print(f"PCD shape: {pcd.shape}")
                    
                    # Store the point cloud for later use
                    current_pcd = pcd

                if event["id"] == "image":
                    # Increment frame counter for all image events
                    frame_count += 1
                    try:
                        # Correctly access metadata from the event, not the array
                        shape = event["metadata"]["shape"]
                        color_array = event["value"].to_numpy()
                        color_image = color_array.reshape(shape)
                        # Store image if we have a prompt but no image
                        if prompt is not None and im is None:
                            print(f"Storing image for prompt: {prompt}")
                            # Convert NumPy array to PIL Image
                            im = Image.fromarray(color_image)
                            # Convert PIL Image to bytes for Gemini API
                            with io.BytesIO() as bio:
                                im.save(bio, format="PNG")
                                im = bio.getvalue()
                            print(f"Image stored successfully, type: {type(im)}")

                            # Process prompt and image immediately
                            try:
                                print(f"Processing - Prompt: {prompt}")
                                # Convert bytes back to PIL Image
                                image_stream = io.BytesIO(im)
                                pil_image = Image.open(image_stream)
                                print(f"Converted image type: {type(pil_image)}")

                                point = segmentation_processor.get_bounding_boxes(
                                    prompt, pil_image
                                )
                                if point is not None and point not in all_points:
                                    all_points.append(point)
                                    segmentation_processor.logger.info(
                                        f"Added point at {point}"
                                    )
                                # Reset prompt and image after each processing
                                im = None
                                prompt = None
                            except Exception as e:
                                segmentation_processor.logger.error(
                                    f"Error processing prompt and image: {str(e)}"
                                )
                                # Reset state on error
                                im = None
                                prompt = None

                        if not all_points:
                            # Fast path when no points - just forward the image
                            node.send_output(
                                "image_display", 
                                pa.array(color_image.ravel()),
                                metadata={"shape": shape}
                            )  # Reuse input array with metadata
                            node.send_output(
                                "image_mask",
                                pa.array(
                                    np.zeros(
                                        segmentation_processor.HEIGHT * segmentation_processor.WIDTH * segmentation_processor.CHANNELS,
                                        dtype=np.uint8,
                                    )
                                ),
                            )
                            if VISUALIZE:
                                color_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
                                cv2.imshow("Test Window", color_image)
                                if cv2.waitKey(1) & 0xFF == ord("q"):
                                    break
                            continue

                        # Process frame
                        with torch.inference_mode():
                            # use for web camera
                            # color_image = np.array(color_image, copy=True)
                            frame_torch = image_to_torch(
                                color_image, device=segmentation_processor.device
                            )

                            if len(all_points) == num_points:
                                # Only predict mask for new points
                                segmentation_processor.processor = (
                                    segmentation_processor._initialize_cutie()
                                )
                                segmentation_processor.sam2_predictor.set_image(
                                    color_image
                                )
                                input_point = np.array(
                                    [all_points[-1]], dtype=np.float32
                                )
                                input_label = np.array([1], dtype=np.int32)

                                masks, scores, _ = (
                                    segmentation_processor.sam2_predictor.predict(
                                        point_coords=input_point,
                                        point_labels=input_label,
                                        multimask_output=True,
                                    )
                                )

                                mask_array = np.array(masks[np.argmax(scores)])
                                mask_torch = index_numpy_to_one_hot_torch(
                                    mask_array, 2
                                ).to(segmentation_processor.device)
                                prediction = segmentation_processor.processor.step(
                                    frame_torch, mask_torch[1:], idx_mask=False
                                )
                                num_points += 1
                                node.send_output("update", pa.array([True]))
                            else:
                                # Just update tracking
                                prediction = segmentation_processor.processor.step(
                                    frame_torch
                                )

                            # Create mask output
                            mask = segmentation_processor.processor.output_prob_to_mask(
                                prediction
                            )
                            mask_np = mask.cpu().numpy().astype(np.uint8)
                            
                            torch.cuda.empty_cache()

                            # Create visualization
                            color = np.array([30, 144, 255])
                            h, w = mask.shape[-2:]
                            mask_image_display = mask_np.reshape(
                                h, w, 1
                            ) * color.reshape(1, 1, 3)
                            mask_image_display = mask_image_display.astype(np.uint8)

                            contours, _ = cv2.findContours(
                                mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                            )
                            contours = [
                                cv2.approxPolyDP(contour, epsilon=0.01, closed=True)
                                for contour in contours
                            ]
                            cv2.drawContours(
                                mask_image_display,
                                contours,
                                -1,
                                (255, 255, 255),
                                thickness=1,
                            )

                            # Create and send mask output
                            color_white = np.array([255, 255, 255])
                            mask_image = mask_np.reshape(h, w, 1) * color_white.reshape(
                                1, 1, 3
                            )
                            mask_image_output = mask_image.astype(np.uint8)
                            node.send_output(
                                "image_mask", pa.array(mask_image_output.ravel())
                            )

                            overlay = color_image.copy()
                            overlay = cv2.addWeighted(
                                overlay, 0.4, mask_image_display, 0.6, 0
                            )
                            overlay = overlay.astype(np.uint8)

                            # Send display output and wait a bit
                            node.send_output("image_display", pa.array(overlay.ravel()), metadata={"shape": overlay.shape})
                            if VISUALIZE:
                                overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                                cv2.imshow("Test Window", overlay)
                                if cv2.waitKey(1) & 0xFF == ord("q"):
                                    break

                            # After creating the mask, calculate the bounding ellipsoid if we have point cloud data
                            if 'current_pcd' in locals() and current_pcd is not None:
                                center, radii, rotation = segmentation_processor.calculate_bounding_ellipsoid(
                                    current_pcd, mask_np
                                )
                                
                                if center is not None:
                                    # Send ellipsoid parameters as output
                                    ellipsoid_data = {
                                        "center": center.tolist(),
                                        "radii": radii.tolist(),
                                        "rotation": rotation.tolist()
                                    }
                                    node.send_output("ellipsoid", pa.array([json.dumps(ellipsoid_data)]))
                                    
                                    # Visualize the ellipsoid (if VISUALIZE is enabled)
                                    if VISUALIZE:
                                        # Create a new figure for 3D visualization
                                        fig = plt.figure(figsize=(10, 8))
                                        ax = fig.add_subplot(111, projection='3d')
                                        
                                        # Plot the center of the ellipsoid
                                        ax.scatter(center[0], center[1], center[2], color='red', s=100)
                                        
                                        # Generate points on the ellipsoid surface
                                        u = np.linspace(0, 2 * np.pi, 20)
                                        v = np.linspace(0, np.pi, 20)
                                        x = radii[0] * np.outer(np.cos(u), np.sin(v))
                                        y = radii[1] * np.outer(np.sin(u), np.sin(v))
                                        z = radii[2] * np.outer(np.ones_like(u), np.cos(v))
                                        
                                        # Apply rotation
                                        for i in range(len(x)):
                                            for j in range(len(x[i])):
                                                point = np.array([x[i, j], y[i, j], z[i, j]])
                                                rotated_point = rotation @ point
                                                x[i, j], y[i, j], z[i, j] = rotated_point
                                        
                                        # Add center offset
                                        x += center[0]
                                        y += center[1]
                                        z += center[2]
                                        
                                        # Plot the ellipsoid
                                        ax.plot_surface(x, y, z, color='b', alpha=0.3)
                                        
                                        # Set labels and title
                                        ax.set_xlabel('X')
                                        ax.set_ylabel('Y')
                                        ax.set_zlabel('Z')
                                        ax.set_title('Bounding Ellipsoid')
                                        
                                        # Show the plot
                                        plt.draw()
                                        plt.pause(0.001)  # Small pause to update the plot
                                    
                                    # Log the ellipsoid parameters
                                    segmentation_processor.logger.info(
                                        f"Ellipsoid: center={center}, radii={radii}"
                                    )
                                else:
                                    segmentation_processor.logger.warning("Could not calculate ellipsoid")
                    except Exception as e:
                        segmentation_processor.logger.error(
                            f"Error in processing: {str(e)}"
                        )
                        torch.cuda.empty_cache()
                        continue
                
                if event["id"] == "test":
                    print("Test event received")

if __name__ == "__main__":
    # Get the sam2 package location
    sam2_path = importlib.resources.files('sam2')
    # Go up one directory to reach the project root
    project_root = os.path.dirname(str(sam2_path))
    
    checkpoint = os.path.join(project_root, 'checkpoints/sam2.1_hiera_large.pt')
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        default=checkpoint,
        help="Path to the model checkpoint (relative to project root or absolute)",
    )
    parser.add_argument(
        "--save_video",
        default=False,
        action="store_true",
        help="Save the output as a video",
    )
    parser.add_argument(
        "--video_output_path",
        type=str,
        default=None,
        help="Path to save the output video (default: output.mp4)",
    )
    args = parser.parse_args()
    main(args)

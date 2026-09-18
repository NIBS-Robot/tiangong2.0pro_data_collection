"""
Author: Jihai Zhao jihai518@gmail.com
Date: 2025-02-10 12:09:51
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-03-12 16:17:54
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/seg_tracking_node.py
Description:
1. Dora node for segmenting object and tracking it.
2. It is also able to visualize the segmentation result.
"""

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from gui.interactive_utils import image_to_torch, index_numpy_to_one_hot_torch
from cutie.inference.inference_core import InferenceCore
from cutie.utils.get_default_model import get_default_model
import cv2
import importlib.resources
import pyrealsense2 as rs
import numpy as np
import torch
import os
import argparse
import logging
from dora import Node
import pyarrow as pa
import json

# Now import SAM2
import matplotlib.pyplot as plt


class DisplayManager:
    def __init__(self):
        self.running = True
        self.video_writer = None
        self.new_points = []  # Store clicked points

        # Setup matplotlib figure
        plt.ion()
        self.fig, self.ax = plt.subplots()
        self.ax.set_title("Tracking")
        self.img_plot = None

        # Connect mouse click event
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _on_click(self, event):
        if event.inaxes == self.ax:
            x, y = int(event.xdata), int(event.ydata)
            self.new_points.append((x, y))
            print(f"Point added: ({x}, {y})")

    def get_points(self):
        points = self.new_points.copy()
        self.new_points.clear()
        return points

    def start(self):
        pass

    def initialize_video_writer(self, filename, frame_size, fps=30):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video_writer = cv2.VideoWriter(filename, fourcc, fps, frame_size)

    def put_frame(self, frame):
        try:
            # Update matplotlib display
            if self.img_plot is None:
                self.img_plot = self.ax.imshow(frame)
            else:
                self.img_plot.set_data(frame)

            # Refresh the plot
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            plt.pause(0.001)  # Small pause to update display

            # Save frame if video writer is initialized
            if self.video_writer is not None:
                self.video_writer.write(frame)

            # Check if window was closed
            if not plt.get_fignums():
                self.running = False

        except Exception as e:
            print(f"Display error: {e}")

    def stop(self):
        self.running = False
        if self.video_writer is not None:
            self.video_writer.release()
        plt.close("all")


def mouse_callback(new_points, event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:  # Check for left mouse button click
        new_points.append((x, y))  # Add the clicked point to the list
        print(f"Point added: ({x}, {y})")  # Print the point for debugging


def initialize_camera():
    # Create a pipeline
    pipeline = rs.pipeline()
    config = rs.config()

    # Get device product line for setting a supporting resolution
    pipeline_wrapper = rs.pipeline_wrapper(pipeline)
    pipeline_profile = config.resolve(pipeline_wrapper)
    device = pipeline_profile.get_device()
    device_product_line = str(device.get_info(rs.camera_info.product_line))

    print("================================================")
    print("RealSense Device:", device_product_line)

    # Configure streams
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    # Start streaming
    profile = pipeline.start(config)

    # Get depth scale
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    print(f"Depth Scale is: {depth_scale}")

    return pipeline, depth_scale


def initialize_cutie():
    # Simple initialization like in try_video.py
    model = get_default_model()
    inference_core = InferenceCore(model, cfg=model.cfg)
    return inference_core


def initialize_sam2(model_path):
    model_cfg = determine_model_cfg(model_path)
    model = build_sam2(model_cfg, model_path)
    return SAM2ImagePredictor(model)


def determine_model_cfg(model_path):
    """Determine model config path"""
    # sam2_root = "/home/qtus/samurai/sam2/"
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

def main(args):
    device = "cuda"
    torch.cuda.empty_cache()
    # Initialize SAM2 predictor
    sam2_predictor = initialize_sam2(args.model_path)
    # Initialize CUTIE processor
    processor = initialize_cutie()
    # Initialize camera
    pipeline, depth_scale = initialize_camera()

    # Get camera resolution first
    profile = pipeline.get_active_profile()
    color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
    color_intrinsics = color_profile.get_intrinsics()

    # Create intrinsics dictionary
    intrinsics_dict = {
        "fx": float(color_intrinsics.fx),
        "fy": float(color_intrinsics.fy),
        "ppx": float(color_intrinsics.ppx),
        "ppy": float(color_intrinsics.ppy),
        "width": int(color_intrinsics.width),
        "height": int(color_intrinsics.height),
        "coeffs": [float(c) for c in color_intrinsics.coeffs],
    }
    current_frame_index = 0

    # Initialize display manager
    display_mgr = DisplayManager()
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    node = Node()
    num_points = 1
    all_points = []
    for event in node:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame or not depth_frame:
                logger.warning("Can't receive frames. Exiting ...")
                break

            # Convert frames to numpy arrays
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = (
                np.asanyarray(depth_frame.get_data()) * depth_scale
            )  # Convert to meters
            frame_torch = image_to_torch(color_image, device=device)

            # Always send depth and intrinsics data
            node.send_output("depth", pa.array(depth_image.ravel()))
            node.send_output("intrinsics", pa.array([json.dumps(intrinsics_dict)]))

            if event["id"] == "uv_data":
                if event["value"]:
                    logger.info(f"Received UV data: {event['value']}")
                    # Get UV data string
                    uv_data_str = event["value"][0].as_py()
                    logger.info(f"UV data string: {uv_data_str}")

                    # Parse JSON and get coordinates
                    uv_data = json.loads(uv_data_str)
                    logger.info(f"Parsed UV data: {uv_data}")

                    # Convert normalized coordinates (0-1) to image coordinates
                    x = int(uv_data["intersectionPoint"]["x"] * color_intrinsics.width)
                    y = int(uv_data["intersectionPoint"]["y"] * color_intrinsics.height)
                    point = [x, y]
                    # Only append if point is not already in the list
                    if point not in all_points:
                        all_points.append(point)
                    logger.info(f"Image coordinates: {all_points}")

            if all_points:
                new_point = all_points[-1]
                if new_point and len(all_points) == num_points:
                    # Set current image and predict mask
                    processor = initialize_cutie()
                    display_mgr.put_frame(color_image)
                    sam2_predictor.set_image(color_image)
                    input_point = np.array([point], dtype=np.float32)
                    input_label = np.array(
                        [1], dtype=np.int32
                    )  # Changed to 1 for foreground

                    masks, scores, logits = sam2_predictor.predict(
                        point_coords=input_point,
                        point_labels=input_label,
                        multimask_output=True,
                    )

                    # Print mask information
                    logger.info(f"Total number of masks: {len(masks)}")
                    logger.info(f"Scores for all masks: {scores}")

                    # Select best mask by score
                    best_mask_idx = np.argmax(scores)
                    mask_array = np.array(masks[best_mask_idx])
                    logger.info(
                        f"Selected mask {best_mask_idx} with score {scores[best_mask_idx]}"
                    )

                    # Process mask
                    mask_torch = index_numpy_to_one_hot_torch(mask_array, 2).to(device)
                    prediction = processor.step(
                        frame_torch, mask_torch[1:], idx_mask=False
                    )
                    num_points += 1
            else:
                display_mgr.put_frame(color_image)
                node.send_output("image_display", pa.array(color_image.ravel()))
                node.send_output("image", pa.array(color_image.ravel()))
                node.send_output(
                    "image_mask", pa.array(np.zeros_like(color_image).ravel())
                )
                continue

            prediction = processor.step(frame_torch)

            # Create visualization
            mask = processor.output_prob_to_mask(prediction)
            mask_np = mask.cpu().numpy().astype(np.uint8)

            # Create RGB mask image
            color = np.array([30, 144, 255])  # Dodger blue
            h, w = mask.shape[-2:]
            mask_image_display = mask_np.reshape(h, w, 1) * color.reshape(1, 1, 3)
            mask_image_display = mask_image_display.astype(np.uint8)

            # Draw contours
            contours, _ = cv2.findContours(
                mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            contours = [
                cv2.approxPolyDP(contour, epsilon=0.01, closed=True)
                for contour in contours
            ]
            cv2.drawContours(
                mask_image_display, contours, -1, (255, 255, 255), thickness=1
            )

            # Create final overlay
            overlay = color_image.copy()
            overlay = cv2.addWeighted(overlay, 0.4, mask_image_display, 0.6, 0)
            overlay = overlay.astype(np.uint8)

            # Create RGB mask image
            color_white = np.array([255, 255, 255])  # White
            h, w = mask.shape[-2:]
            mask_image = mask_np.reshape(h, w, 1) * color_white.reshape(1, 1, 3)
            mask_image = mask_image.astype(np.uint8)

            # Send output
            node.send_output("image", pa.array(overlay.ravel()))
            display_mgr.put_frame(overlay)
            current_frame_index += 1

    display_mgr.stop()
    pipeline.stop()
    # print("Camera stopped successfully")


if __name__ == "__main__":
    # Get the sam2 package location
    sam2_path = importlib.resources.files('sam2')
    # Go up one directory to reach the project root
    project_root = os.path.dirname(str(sam2_path))
    
    checkpoint = os.path.join(project_root, 'checkpoints/sam2.1_hiera_large.pt')
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        default="/home/qtus/samurai/sam2/checkpoints/sam2.1_hiera_large.pt",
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

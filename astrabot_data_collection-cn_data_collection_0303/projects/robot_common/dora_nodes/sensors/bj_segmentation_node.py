"""
Author: Byhang yinxing.bao@quantgroup.com
Date: 2025-05-12 16:14:14
LastEditors: Byhang yinxing.bao@quantgroup.com
LastEditTime: 2025-05-12 16:14:14
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/bj_segmentation_node.py
Description:
1. Dora node for segmenting object and tracking it.
2. It is also able to visualize the segmentation result.
"""

import os
import cv2
# Create and show window
# Now import SAM2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import sys
sys.path.append("/home/nvidia/Cutie")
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
from PIL import Image as PILImage
import io
import rclpy
from rclpy.node import Node as ROSNode
from sensor_msgs.msg import Image as ROSImage
from cv_bridge import CvBridge
import threading
from message_filters import ApproximateTimeSynchronizer, Subscriber

import importlib.resources

VISUALIZE = int(os.getenv("VISUALIZE", "0"))
if VISUALIZE:
    cv2.namedWindow("Test Window", cv2.WINDOW_NORMAL)

SUBSCRIBER_RS_COLOR = os.getenv("SUBSCRIBER_RS_COLOR", "/head_camera/color/image_raw")
SUBSCRIBER_RS_DEPTH = os.getenv("SUBSCRIBER_RS_DEPTH", "/head_camera/aligned_depth_to_color/image_raw")

# Add synchronization parameters
SYNC_QUEUE_SIZE = int(os.getenv("SYNC_QUEUE_SIZE", "3"))
SYNC_SLOP = float(os.getenv("SYNC_SLOP", "0.017"))  # seconds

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

class ImageSubscriber(ROSNode):
    def __init__(self):
        super().__init__('image_subscriber')
        self.bridge = CvBridge()
        self.color_image = None
        self.depth_image = None
        self._lock = threading.Lock()  # Keep lock for thread safety
        # Create subscribers with message_filters for color and depth
        self.color_sub = Subscriber(self, ROSImage, SUBSCRIBER_RS_COLOR)
        self.depth_sub = Subscriber(self, ROSImage, SUBSCRIBER_RS_DEPTH)
        # Create time synchronizer for color and depth
        self.ts = ApproximateTimeSynchronizer(
            [self.color_sub, self.depth_sub],
            queue_size=SYNC_QUEUE_SIZE,
            slop=SYNC_SLOP
        )
        self.ts.registerCallback(self.sync_callback)

    def sync_callback(self, color_msg, depth_msg):
        try:
            # Convert color image
            color_img = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding='bgr8')
            # Convert depth image to numpy array and scale to meters
            depth_img = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough') / 1000.0
            with self._lock:
                self.color_image = color_img
                self.depth_image = depth_img.copy()  # Create a writable copy
        except Exception as e:
            self.get_logger().error(f'Failed to process synchronized messages: {e}')

    def get_synchronized_data(self):
        """Get synchronized color and depth images.
        Returns:
            tuple: (color_image, depth_image) or (None, None) if any data is missing
        """
        with self._lock:
            if self.color_image is not None and self.depth_image is not None:
                return (self.color_image, self.depth_image)
            return (None, None)

def main(args):
    segmentation_processor = SegmentationProcessor(args.model_path)
    torch.cuda.empty_cache()

    # Initialize ROS2
    rclpy.init()
    ros_node = ImageSubscriber()
    node = Node()
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(ros_node)
    executor_thread = threading.Thread(target=executor.spin, daemon=True)
    executor_thread.start()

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

            # Get synchronized color and depth images
            color_image, depth = ros_node.get_synchronized_data()
            
            if color_image is None:
                continue
            # Increment frame counter
            frame_count += 1
            
            try:
                # Store image if we have a prompt but no image
                if prompt is not None and im is None:
                    print(f"Storing image for prompt: {prompt}")
                    # Convert NumPy array to PIL Image
                    im = PILImage.fromarray(color_image)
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
                        pil_image = PILImage.open(image_stream)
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
                        metadata={"shape": color_image.shape}
                    )
                    node.send_output(
                        "image_mask",
                        pa.array(
                            np.zeros(
                                segmentation_processor.HEIGHT * segmentation_processor.WIDTH * segmentation_processor.CHANNELS,
                                dtype=np.uint8,
                            )
                        ),
                    )
                    if depth is not None:
                        node.send_output("depth", pa.array(depth.ravel()))
                    if VISUALIZE:
                        color_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
                        cv2.imshow("Test Window", color_image)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    continue

                # Process frame
                with torch.inference_mode():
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
                    if depth is not None:
                        node.send_output("depth", pa.array(depth.ravel()))
                    if VISUALIZE:
                        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                        cv2.imshow("Test Window", overlay)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
            except Exception as e:
                segmentation_processor.logger.error(
                    f"Error in processing: {str(e)}"
                )
                torch.cuda.empty_cache()
                continue

    # Cleanup
    if VISUALIZE:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        
    executor.remove_node(ros_node)
    ros_node.destroy_node()
    rclpy.shutdown()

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

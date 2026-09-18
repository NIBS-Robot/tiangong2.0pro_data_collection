"""
Author: Jihai Zhao jihai518@gmail.com
Date: 2025-02-10 12:09:51
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-10 15:59:14
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/segmentation_node.py
Description:
1. Dora node for segmenting object and tracking it.
2. It is also able to visualize the segmentation result.
"""

# Create and show window
# Now import SAM2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import torch.nn.functional as F

# from cutie.gui.interactive_utils import image_to_torch, index_numpy_to_one_hot_torch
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
import os
import cv2

VISUALIZE = int(os.getenv("VISUALIZE", "0"))
if VISUALIZE:
    cv2.namedWindow("Test Window", cv2.WINDOW_NORMAL)


def image_to_torch(frame: np.ndarray, device: str = "cuda"):
    # frame: H*W*3 numpy array
    frame = frame.transpose(2, 0, 1)
    frame = torch.from_numpy(frame).float().to(device, non_blocking=True) / 255
    return frame


def index_numpy_to_one_hot_torch(mask: np.ndarray, num_classes: int):
    mask = torch.from_numpy(mask).long()
    return F.one_hot(mask, num_classes=num_classes).permute(2, 0, 1).float()


class SegmentationProcessor:
    def __init__(self):
        self.device = "cuda"
        self.HEIGHT = 480
        self.WIDTH = 640
        self.CHANNELS = 3
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        print(f"Segmentation processor initialized")

        # Initialize models
        # self.sam2_predictor = self._initialize_sam2(model_path)
        self.sam2_predictor = SAM2ImagePredictor.from_pretrained(
            "facebook/sam2.1-hiera-large"
        )
        print(f"SAM2 predictor initialized")
        self.processor = self._initialize_cutie()
        print(f"Cutie processor initialized")

        # Initialize Gemini client
        self.client = genai.Client(api_key="AIzaSyAR5Q21VowIywopVtFOgEYbvkWWKLfYuvE")
        self.model_name = "gemini-2.0-flash"
        self.bounding_box_system_instructions = """
            Return a single bounding box as a JSON array with exactly one object - the one specifically mentioned in the prompt.
            Focus ONLY on the object described in the prompt, ignore all other objects in the scene.
            The prompt will describe what object to find (e.g. "pick up the cup with handle" means find the cup with handle).
            Return the bounding box in this format:
            [{"box_2d": [y1, x1, y2, x2], "label": "exact object from prompt"}]
            
            Rules:
            1. Return EXACTLY ONE object that matches the prompt description
            2. Ignore any objects not specifically mentioned in the prompt
            3. Use the exact wording from the prompt for the label
            4. If multiple instances of the target object exist, choose the most prominent one
            """

    def _initialize_cutie(self):
        from hydra.core.global_hydra import GlobalHydra

        GlobalHydra.instance().clear()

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
                json_output = "\n".join(lines[i + 1 :])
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
        self.logger.info(f"Generated bounding boxes from prompt: {response.text}")

        bounding_boxes = self._parse_json(response.text)
        bounding_boxes = json.loads(bounding_boxes)
        self.logger.info(f"Bounding boxes: {bounding_boxes}")
        self.logger.info(f"Bounding boxes type: {type(bounding_boxes)}")
        self.logger.info(f"Bounding boxes shape: {len(bounding_boxes)}")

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

        self.logger.info(f"Center point: {center_x}, {center_y}")
        return [center_x, center_y]


def main(args):
    segmentation_processor = SegmentationProcessor()
    print(f"Segmentation processor initialized")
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
                    segmentation_processor.logger.info(f"Received prompt: {prompt}")
                    segmentation_processor.logger.info(f"Received prompt: {prompt}")
                    segmentation_processor.logger.info(
                        "Waiting for next image frame..."
                    )

                if event["id"] == "voice_input":
                    # Only process voice input when enabled
                    if not voice_input:
                        segmentation_processor.logger.info("Voice input is disabled")
                        continue
                    if prompt is not None:
                        segmentation_processor.logger.info(
                            "Prompt is not None, skip voice input"
                        )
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
                            uv_data["intersectionPoint"]["x"]
                            * segmentation_processor.WIDTH
                        )
                        y = int(
                            uv_data["intersectionPoint"]["y"]
                            * segmentation_processor.HEIGHT
                        )
                        point = [x, y]
                        # Only append if point is not already in the list
                        if point not in all_points:
                            all_points.append(point)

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
                            segmentation_processor.logger.info(
                                f"Storing image for prompt: {prompt}"
                            )
                            # Convert NumPy array to PIL Image
                            im = Image.fromarray(color_image)
                            # Convert PIL Image to bytes for Gemini API
                            with io.BytesIO() as bio:
                                im.save(bio, format="PNG")
                                im = bio.getvalue()
                            segmentation_processor.logger.info(
                                f"Image stored successfully, type: {type(im)}"
                            )

                            # Process prompt and image immediately
                            try:
                                segmentation_processor.logger.info(
                                    f"Processing - Prompt: {prompt}"
                                )
                                # Convert bytes back to PIL Image
                                image_stream = io.BytesIO(im)
                                pil_image = Image.open(image_stream)
                                segmentation_processor.logger.info(
                                    f"Converted image type: {type(pil_image)}"
                                )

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
                                metadata={"shape": shape},
                            )  # Reuse input array with metadata
                            node.send_output(
                                "image_mask",
                                pa.array(
                                    np.zeros(
                                        segmentation_processor.HEIGHT
                                        * segmentation_processor.WIDTH
                                        * segmentation_processor.CHANNELS,
                                        dtype=np.uint8,
                                    )
                                ),
                            )
                            if VISUALIZE:
                                color_image = cv2.cvtColor(
                                    color_image, cv2.COLOR_BGR2RGB
                                )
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
                                print(f"Input point: {input_point}")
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
                            node.send_output(
                                "image_display",
                                pa.array(overlay.ravel()),
                                metadata={"shape": overlay.shape},
                            )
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

                if event["id"] == "test":
                    print("Test event received")


if __name__ == "__main__":
    # Get the sam2 package location
    sam2_path = importlib.resources.files("sam2")
    # Go up one directory to reach the project root
    project_root = os.path.dirname(str(sam2_path))

    checkpoint = os.path.join(project_root, "checkpoints/sam2.1_hiera_large.pt")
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

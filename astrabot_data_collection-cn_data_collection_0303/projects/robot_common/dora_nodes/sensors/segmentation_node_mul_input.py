import os
import cv2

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
import io  # noqa: F401

import importlib.resources
# Create and show window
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

        # Store masks and points for each stage
        self.stage_masks = {}  # Store masks for each stage
        self.stage_points = {}  # Store points for each stage
        self.current_stage = 0  # Track current stage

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

    def process_all_prompts(self, prompts, image):
        """Process all prompts at once and store their masks."""
        self.logger.info("Processing all prompts...")
        pil_image = Image.fromarray(image)
        
        for stage, prompt in enumerate(prompts):
            self.logger.info(f"Processing stage {stage}: {prompt}")
            point = self.get_bounding_boxes(prompt, pil_image)
            
            if point is not None:
                self.stage_points[stage] = point
                # Initialize tracking for this point
                self.sam2_predictor.set_image(image)
                input_point = np.array([point], dtype=np.float32)
                input_label = np.array([1], dtype=np.int32)
                
                masks, scores, _ = self.sam2_predictor.predict(
                    point_coords=input_point,
                    point_labels=input_label,
                    multimask_output=True,
                )
                
                mask_array = np.array(masks[np.argmax(scores)])
                self.stage_masks[stage] = mask_array
                
        self.logger.info(f"Processed {len(prompts)} prompts successfully")
        return True

    def get_current_mask(self, frame):
        """Get the mask for the current stage and update tracking."""
        if self.current_stage not in self.stage_masks:
            return None
            
        frame_torch = image_to_torch(frame, device=self.device)
        
        # Initialize tracking if needed
        if self.processor is None:
            self.processor = self._initialize_cutie()
            mask_torch = index_numpy_to_one_hot_torch(
                self.stage_masks[self.current_stage], 2
            ).to(self.device)
            prediction = self.processor.step(
                frame_torch, mask_torch[1:], idx_mask=False
            )
        else:
            # Update tracking
            prediction = self.processor.step(frame_torch)

        # Create mask output
        mask = self.processor.output_prob_to_mask(prediction)
        return mask.cpu().numpy().astype(np.uint8)

    def set_stage(self, stage):
        """Set the current stage and reset tracking if needed."""
        if stage != self.current_stage:
            self.current_stage = stage
            self.processor = None  # Reset tracking for new stage


def main(args):
    segmentation_processor = SegmentationProcessor(args.model_path)
    torch.cuda.empty_cache()

    node = Node()
    frame_count = 0
    prompts_received = False
    all_prompts = None
    first_image_processed = False

    for event in node:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if event["type"] == "INPUT":
                if event["id"] == "reset":
                    segmentation_processor.stage_masks.clear()
                    segmentation_processor.stage_points.clear()
                    segmentation_processor.current_stage = 0
                    prompts_received = False
                    first_image_processed = False
                    all_prompts = None

                if event["id"] == "all_prompts":
                    # Receive all prompts at once
                    prompts_json = event["value"][0].as_py()
                    all_prompts = json.loads(prompts_json)
                    segmentation_processor.logger.info(f"Received all prompts: {all_prompts}")
                    prompts_received = True

                if event["id"] == "current_stage":
                    # Update current stage
                    new_stage = int(event["value"][0].as_py())
                    segmentation_processor.set_stage(new_stage)
                    segmentation_processor.logger.info(f"Switched to stage {new_stage}")

                if event["id"] == "image":
                    frame_count += 1
                    try:
                        shape = event["metadata"]["shape"]
                        color_array = event["value"].to_numpy()
                        color_image = color_array.reshape(shape)

                        # Process all prompts on first image if not done yet
                        if prompts_received and not first_image_processed and all_prompts:
                            success = segmentation_processor.process_all_prompts(all_prompts, color_image)
                            first_image_processed = success
                            continue

                        # Get mask for current stage
                        mask_np = segmentation_processor.get_current_mask(color_image)
                        
                        if mask_np is None:
                            # No mask for current stage, just forward the image
                            node.send_output(
                                "image_display", 
                                pa.array(color_image.ravel()),
                                metadata={"shape": shape}
                            )
                            continue

                        # Create visualization
                        color = np.array([30, 144, 255])
                        h, w = mask_np.shape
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
                            mask_image_display,
                            contours,
                            -1,
                            (255, 255, 255),
                            thickness=1,
                        )

                        # Create and send mask output
                        color_white = np.array([255, 255, 255])
                        mask_image = mask_np.reshape(h, w, 1) * color_white.reshape(1, 1, 3)
                        mask_image_output = mask_image.astype(np.uint8)
                        node.send_output("image_mask", pa.array(mask_image_output.ravel()))

                        # Create overlay
                        overlay = color_image.copy()
                        overlay = cv2.addWeighted(overlay, 0.4, mask_image_display, 0.6, 0)
                        overlay = overlay.astype(np.uint8)

                        # Send display output
                        node.send_output(
                            "image_display", 
                            pa.array(overlay.ravel()),
                            metadata={"shape": overlay.shape}
                        )

                        if VISUALIZE:
                            cv2.imshow("Test Window", overlay)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                break

                    except Exception as e:
                        segmentation_processor.logger.error(f"Error in processing: {str(e)}")
                        torch.cuda.empty_cache()
                        continue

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

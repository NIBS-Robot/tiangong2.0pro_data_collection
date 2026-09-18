'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-04-21 10:16:14
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-04-21 12:21:58
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/SAM_Cutie_example.py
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
# Set up visualization if enabled via the VISUALIZE environment variable.
VISUALIZE = int(os.getenv("VISUALIZE", "0"))
if VISUALIZE:
    cv2.namedWindow("Segmentation", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)

class SegmentTrackingProcessor:
    def __init__(self):
        # Load the YAML config file
        samurai_yaml_file = "../../../../robot_vision/config/samurai.yaml"
        cutie_yaml_file = "../../../../robot_vision/config/cutie.yaml"
        with open(samurai_yaml_file, 'r') as f:
            samurai_config = yaml.safe_load(f)
        with open(cutie_yaml_file, 'r') as f:
            cutie_config = yaml.safe_load(f)

        self.samurai_config = samurai_config
        self.cutie_config = cutie_config
        prompt_config = samurai_config.get('prompt', {})
        self.prompt_type = prompt_config.get('type', 'point')  # Default to point
        self.point = prompt_config.get('point')
        # If point is a list of points, ensure it's formatted correctly
        if self.point and isinstance(self.point, list):
            if isinstance(self.point[0], list):
                # Multiple points: [[x1, y1], [x2, y2], ...]
                # Use the provided labels or generate sequential labels (1, 2, 3, ...)
                self.point_labels = prompt_config.get('labels')
                if not self.point_labels:
                    # If no labels are provided, use sequential labels starting from 1
                    self.point_labels = list(range(1, len(self.point) + 1))
                print(f"Initialized with multiple points: {self.point} and labels: {self.point_labels}")
            else:
                # Single point: [x, y]
                self.point_labels = prompt_config.get('labels', 1)
                print(f"Initialized with single point: {self.point} and label: {self.point_labels}")
        else:
            self.point_labels = 1  # Default label for foreground
            print(f"Initialized SegmentationProcessor with point: {self.point}")
        
        # Create the SAM segmenter using the ModelFactory.
        self.samurai_segmenter = ModelFactory.create("samurai", samurai_config)
        self.cutie_segmenter = ModelFactory.create("cutie", cutie_config)
        self.logger = logging.getLogger(__name__)

        # Initialize mask
        self.init_mask = False
        self.num_objects = 0
        self.mask = None
        
    def process_frame(self, color_image, point=None, point_labels=None):
        try:
            # Assume the incoming color_image is in BGR format (as is common with OpenCV),
            # so we convert it to RGB.
            color_image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            self.logger.error("Error converting image: " + str(e))
            return None, None

        # Convert the NumPy array image into a PIL Image.
        image = Image.fromarray(color_image_rgb).convert("RGB")
        
        # If the mask is not initialized, perform segmentation first
        if not self.init_mask:
            # Use provided point or the configured point
            segment_point = point if point is not None else self.point
            segment_labels = point_labels if point_labels is not None else self.point_labels
            print(f"Segmenting with point: {segment_point} and labels: {segment_labels}")
            print(f"points length: {len(segment_point)}, labels length: {len(segment_labels)}")
            
            # Perform segmentation
            self.mask, score, visualization = self.samurai_segmenter.segment(
                image=image, 
                point=segment_point,
                label=segment_labels
            )
            self.num_objects = len(segment_point)
            print(f"Initialized mask with {self.num_objects} objects")
            self.init_mask = True
        else:
            # Perform tracking if mask is initialized
            self.mask, visualization = self.cutie_segmenter.tracking(color_image, self.mask, self.num_objects)
        
        annotated_image = cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
        
        return annotated_image, self.mask

def main():
    segmentation_processor = SegmentTrackingProcessor()
    torch.cuda.empty_cache()

    node = Node()
    for event in node:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if event["type"] == "INPUT":
                if event["id"] == "reset":
                    segmentation_processor.init_mask = False
                    segmentation_processor.mask = None
                    segmentation_processor.logger.info("Resetting segmentation processor state.")

                elif event["id"] == "image":
                    try:
                        # Retrieve the shape from metadata and reconstruct the NumPy image.
                        shape = event["metadata"]["shape"]
                        color_array = event["value"].to_numpy()
                        color_image = color_array.reshape(shape)
                    except Exception as e:
                        segmentation_processor.logger.error(f"Error processing image event: {str(e)}")
                        torch.cuda.empty_cache()
                        continue

                    annotated_image, mask = segmentation_processor.process_frame(
                        color_image,
                        point=segmentation_processor.point,
                        point_labels=segmentation_processor.point_labels
                    )

                    # If visualization is enabled, display the annotated image and mask.
                    if VISUALIZE:
                        cv2.imshow("Segmentation", annotated_image)
                        if mask is not None:
                            # Check if the mask is a PyTorch tensor and convert it to NumPy if needed
                            if isinstance(mask, torch.Tensor):
                                mask = mask.cpu().numpy()
                            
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

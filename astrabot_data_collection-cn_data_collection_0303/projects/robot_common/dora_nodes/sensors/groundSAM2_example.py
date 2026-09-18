'''
Author: Xiangyu Han xiangyu.han@quantgroup.com
Date: 2025-04-01 13:05:00
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-04-16 16:45:19
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/groundSAM2_example.py
Description: Dora node for realsense camera segmentation using GroundedSAM2.
'''

import os
import cv2
import numpy as np
import torch
import logging
from dora import Node
import yaml
from PIL import Image
from robot_vision.core.model_factory import ModelFactory

# Set up visualization if enabled via the VISUALIZE environment variable.
VISUALIZE = int(os.getenv("VISUALIZE", "0"))
if VISUALIZE:
    cv2.namedWindow("Segmentation", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)

class SegmentationProcessor:
    def __init__(self):
        # Load the YAML config file
        yaml_file = "src/robot_vision/config/groundedSAM.yaml"
        with open(yaml_file, 'r') as f:
            config = yaml.safe_load(f)

        self.config = config
        
        # Create the SAM segmenter using the ModelFactory.
        self.segmenter = ModelFactory.create("sam", config)
        self.logger = logging.getLogger(__name__)
    
    def process_frame(self, color_image):
        try:
            # Assume the incoming color_image is in BGR format (as is common with OpenCV),
            # so we convert it to RGB.
            color_image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            self.logger.error("Error converting image: " + str(e))
            return None, None

        # Convert the NumPy array image into a PIL Image.
        image = Image.fromarray(color_image_rgb).convert("RGB")
        
        # Perform segmentation.
        mask, input_boxes, class_names = self.segmenter.segment(image)
        
        # Create a copy for annotation and convert it to BGR for OpenCV display.
        annotated_image = np.array(image.copy())
        annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
        
        # Draw bounding boxes and class labels on the image.
        for i, box in enumerate(input_boxes):
            x1, y1, x2, y2 = map(int, box)
            # Random color for each bounding box.
            color = np.random.randint(0, 255, size=3).tolist()
            # Draw a rectangle with a thickness of 6 pixels.
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, thickness=6)
            # Retrieve the class name (or a default if not provided).
            class_name = class_names[i] if i < len(class_names) else f"Object {i+1}"
            # Draw the class name text above the bounding box.
            cv2.putText(annotated_image, class_name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return annotated_image, mask

def main():
    segmentation_processor = SegmentationProcessor()
    torch.cuda.empty_cache()

    node = Node()
    frame_count = 0

    for event in node:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if event["type"] == "INPUT":
                if event["id"] == "reset":
                    frame_count = 0
                    segmentation_processor.logger.info("Resetting segmentation processor state.")
                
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
                    annotated_image, mask = segmentation_processor.process_frame(color_image)
                    if annotated_image is None:
                        continue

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

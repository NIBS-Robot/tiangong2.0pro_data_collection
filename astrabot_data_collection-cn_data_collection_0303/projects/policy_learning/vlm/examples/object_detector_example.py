"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-30 17:54:15
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-02 13:50:44
FilePath: /code_cc/projects/robot_learning/robot_learning/dora_node/vlm/examples/object_detector_example.py
Description:
Example usage of the ObjectDetector class.
"""

import os
import argparse
from PIL import Image, ImageDraw
from robot_learning.vlm.vlm_apps import (
    create_object_detector,
    DetectionResponse,
)
from robot_learning.vlm.interface import QwenInterface, GeminiInterface
from dotenv import load_dotenv

load_dotenv()


def draw_bboxes(image: Image.Image, detected_objects: list) -> Image.Image:
    """Draw bounding boxes on the image.

    Args:
        image: PIL Image to draw on
        detected_objects: List of DetectedObject instances

    Returns:
        PIL Image with bounding boxes drawn
    """
    # Create a copy of the image to draw on
    draw_image = image.copy()
    draw = ImageDraw.Draw(draw_image)

    # Get image dimensions
    width, height = image.size

    # Draw each bounding box
    for obj in detected_objects:
        # Convert normalized coordinates to pixel coordinates
        x1 = int(obj.bbox[0] * width)
        y1 = int(obj.bbox[1] * height)
        x2 = int(obj.bbox[2] * width)
        y2 = int(obj.bbox[3] * height)

        # Draw rectangle
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)

        # Draw label
        draw.text((x1, y1 - 10), obj.type, fill="red")

    return draw_image


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Detect objects in an image using VLM")
    parser.add_argument("image_path", help="Path to the image file to analyze")
    parser.add_argument(
        "--objects",
        "-o",
        nargs="+",
        default=["cup", "book", "phone", "laptop"],
        help="List of objects to detect (space-separated)",
    )
    parser.add_argument(
        "--output", "-out", help="Path to save annotated image (optional)"
    )
    args = parser.parse_args()

    # Initialize VLM interface (replace with your preferred VLM)
    # Choose VLM interface based on environment variable or default to Qwen
    vlm_type = os.getenv("MODEL_FAMILY", "gemini").lower()
    if vlm_type == "qwen":
        vlm = QwenInterface()  # Make sure to configure API keys etc.
    elif vlm_type == "gemini":
        vlm = GeminiInterface(
            api_key=os.getenv("GEMINI_API_KEY"),
            model_name=os.getenv("GEMINI_MODEL_NAME"),
        )
    else:
        raise ValueError(f"Unsupported VLM interface: {vlm_type}")

    try:
        # Load an image to analyze
        if not os.path.exists(args.image_path):
            print(f"Image not found: {args.image_path}")
            return

        image = Image.open(args.image_path)

        # Create object detector functor and apply it to the VLM
        result: DetectionResponse = vlm.apply(
            create_object_detector(image=image, objects_to_detect=args.objects)
        )

        # Process results
        if result.success:
            print(
                f"Detection successful! Found {len(result.detected_objects)} objects:"
            )
            for obj in result.detected_objects:
                x1, y1, x2, y2 = obj.bbox
                print(
                    f"  - {obj.type} at bbox ({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})"
                )

            # Draw bounding boxes if output path is specified
            if args.output:
                annotated_image = draw_bboxes(image, result.detected_objects)
                annotated_image.save(args.output)
                print(f"\nSaved annotated image to: {args.output}")
        else:
            print(f"Detection failed: {result.error_message}")
            print(f"Raw response: {result.raw_response}")

    finally:
        # Clean up the VLM session
        vlm.reset_chat_session()


if __name__ == "__main__":
    main()

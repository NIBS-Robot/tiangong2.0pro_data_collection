"""
Author: C.C che.chen@quantgroup.com
Date: 2025-01-03 15:30:00
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-04 14:30:35
FilePath: /code_cc/projects/robot_learning/robot_learning/vlm/vlm_apps/object_detector.py
Description:
Object detector using a VLMBase compliant model.
"""

import json
from typing import Optional, List, Callable
from dataclasses import dataclass
from PIL import Image
import numpy as np

from robot_learning.vlm.interface.vlm_base import VLMBase
from robot_learning.vlm.utils import clean_json_response


@dataclass
class DetectedObject:
    """Represents a detected object with its type and bounding box."""

    type: str  # The type/class of the detected object
    bbox: List[
        float
    ]  # [x1, y1, x2, y2] coordinates of the bounding box corners (normalized)


@dataclass
class DetectionResponse:
    """Represents the response from a VLM model for object detection."""

    detected_objects: List[DetectedObject]  # List of detected objects
    raw_response: str  # Original response string from the VLM
    success: bool  # Whether the detection was successful
    error_message: Optional[str] = None  # Error message if detection failed


def create_object_detector(
    image: Image.Image,
    objects_to_detect: List[str],
) -> Callable[[VLMBase], DetectionResponse]:
    """Creates a functor for object detection that can be used with VLMBase.apply().

    Args:
        objects_to_detect: List of object types to detect

    Returns:
        A callable that takes a VLMBase instance and returns a DetectionResponse
    """

    def format_detection_prompt() -> str:
        """Formats the prompt for object detection."""
        system_message = (
            "You will be provided with one or more images of the same scene from different viewpoints. "
            "Additionally, a list of object types to detect will be given. "
        )

        system_message += (
            " Please analyze all images together to get a complete understanding of the scene. "
            "For each object type in the list, detect all instances in the images and provide their bounding boxes. "
            "Bounding boxes should be normalized coordinates where (0,0) is top-left and (1,1) is bottom-right. "
            "Provide your answer in JSON format as an array of objects, where each object has: "
            '1. "type": the object type as specified in the input list. '
            '2. "bbox": an array [x1, y1, x2, y2] with normalized coordinates of the bounding box corners, '
            "   where (x1,y1) is the top-left corner and (x2,y2) is the bottom-right corner. "
            "   All coordinates should be normalized between 0 and 1, where (0,0) is top-left and (1,1) is bottom-right. "
            'Example JSON: [{"type": "cup", "bbox": [0.2, 0.4, 0.4, 0.6]}, {"type": "book", "bbox": [0.6, 0.1, 0.8, 0.3]}]. '
            "If an object type is not found in any image, do not include it in the response. "
            "Only return the JSON array."
        )

        # Add the main query
        objects_str = ",".join(objects_to_detect)
        full_prompt = (
            system_message
            + f"\n\nObject types to detect: {objects_str}\n"
            + "Analyze the provided image(s) and respond with JSON array of detected objects."
        )
        return full_prompt

    def detect_objects(vlm: VLMBase) -> DetectionResponse:
        """Detects objects in images using the VLM.

        Args:
            vlm: VLMBase instance to use for detection
            image: Image to analyze

        Returns:
            DetectionResponse containing detected objects and metadata
        """
        # Format the prompt for the VLM
        prompt_str = format_detection_prompt()

        # Use the VLM instance to generate a response
        try:
            raw_response_text = vlm.send_message(images=[image], prompt=prompt_str)
        except Exception as e:
            return DetectionResponse(
                detected_objects=[],
                raw_response="",
                success=False,
                error_message=f"VLM request failed: {str(e)}",
            )

        # Clean and parse the VLM's raw response
        cleaned_text = clean_json_response(raw_response_text)

        try:
            response_json = json.loads(cleaned_text)
        except json.JSONDecodeError as e:
            return DetectionResponse(
                detected_objects=[],
                raw_response=raw_response_text,
                success=False,
                error_message=f"Failed to parse JSON response: {str(e)}",
            )

        # Parse detected objects
        detected_objects = []
        try:
            if isinstance(response_json, list):
                for obj_data in response_json:
                    if (
                        isinstance(obj_data, dict)
                        and "type" in obj_data
                        and "bbox" in obj_data
                    ):
                        obj_type = str(obj_data["type"])
                        bbox = obj_data["bbox"]

                        # Validate bbox format
                        if isinstance(bbox, list) and len(bbox) == 4:
                            try:
                                bbox = np.array(bbox, dtype=np.float32)
                                # Check if coordinates are normalized (between 0 and 1)
                                if np.any(bbox < 0) or np.any(bbox > 1):
                                    bbox[0] = float(bbox[0] / image.width)
                                    bbox[1] = float(bbox[1] / image.height)
                                    bbox[2] = float(bbox[2] / image.width)
                                    bbox[3] = float(bbox[3] / image.height)

                                # Convert to float and validate normalized coordinates
                                x1, y1, x2, y2 = [float(coord) for coord in bbox]

                                # Validate coordinate order
                                if x1 <= x2 and y1 <= y2:
                                    detected_objects.append(
                                        DetectedObject(
                                            type=obj_type, bbox=[x1, y1, x2, y2]
                                        )
                                    )
                                else:
                                    print(
                                        f"Invalid bbox coordinate order for object {obj_type}: {bbox}"
                                    )
                            except (ValueError, TypeError):
                                print(
                                    f"Invalid bbox format for object {obj_type}: {bbox}"
                                )
                        else:
                            print(f"Invalid bbox format for object {obj_type}: {bbox}")
                    else:
                        print(f"Invalid object format: {obj_data}")
            else:
                return DetectionResponse(
                    detected_objects=[],
                    raw_response=raw_response_text,
                    success=False,
                    error_message="Response is not a JSON array",
                )
        except Exception as e:
            return DetectionResponse(
                detected_objects=[],
                raw_response=raw_response_text,
                success=False,
                error_message=f"Error parsing detected objects: {str(e)}",
            )

        return DetectionResponse(
            detected_objects=detected_objects,
            raw_response=raw_response_text,
            success=True,
        )

    def object_detector_functor(vlm: VLMBase) -> DetectionResponse:
        """Creates a functor that can be used with VLMBase.apply().

        Args:
            vlm: VLMBase instance to use for detection

        Returns:
            A callable that takes an image and returns a DetectionResponse
        """

        # Return a function that takes an image and returns detection results
        return detect_objects(vlm)

    return object_detector_functor

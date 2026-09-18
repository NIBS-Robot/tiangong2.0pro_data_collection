"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-29 14:06:17
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-04 14:49:41
FilePath: /code_cc/projects/robot_learning/robot_learning/vlm/vlm_apps/condition_checker.py
Description:
Condition checker using a VLMBase compliant model.
"""

import json  # For parsing the VLMResponse from the VLM
from typing import Optional, Callable
from dataclasses import dataclass
from PIL import Image

from policy_learning.vlm.interface.vlm_base import VLMBase
from policy_learning.vlm.utils import clean_json_response
from typing import Any


@dataclass
class VLMResponse:
    """Represents the response from a VLM model, specifically for condition checking."""

    condition: Optional[bool]  # True/False/None (None indicates failure)
    reason: str  # Explanation of the condition or error message
    raw_response: str  # Original response string from the VLM


@dataclass
class Example:
    """Represents a few-shot example with image and condition"""

    image: Image.Image
    condition: str


def create_condition_checker(
    images: list[Image.Image],
    condition: str,
    ground_truth_labels: Optional[list[list[dict[str, Any]]]] = None,
) -> Callable[[VLMBase], VLMResponse]:
    """Creates a functor for condition checking that can be used with VLMBase.apply().

    Args:
        images: Images to analyze
        condition: Text description of the condition to check
        ground_truth_labels: Optional list of ground truth labels for each image. Each inner list contains
                           dictionaries with 'label' and 'bbox' keys for each object in the image.

    Returns:
        A callable that takes a VLMBase instance and returns a VLMResponse
    """

    def format_condition_prompt() -> str:
        """Formats the prompt for condition checking."""
        system_message = (
            "You will be provided with one or more images taken at the same time but from different viewpoints. "
            "Additionally, a text description of an expected state (condition) will be given."
        )

        if ground_truth_labels:
            system_message += (
                "\nYou will also be provided with ground truth labels for objects in each image, "
                "including their type and bounding box coordinates. Use this information to help "
                "verify the condition more accurately."
            )

        system_message += (
            " Please analyze all images together to get a complete understanding of the scene. "
            "Determine if the scene matches the described condition. "
            "Provide your answer in JSON format with two fields: "
            '1. "condition": true/false indicating if the condition is satisfied. '
            '2. "reason": a string explaining why the condition is or is not satisfied, considering all viewpoints. '
            'Example JSON: {"condition": true, "reason": "The door is open as expected."}. '
            "Only return the JSON string."
        )

        # Add the main query
        full_prompt = (
            system_message
            + f"\n\nCondition to check: {condition}\nAnalyze the provided image(s) and respond with JSON."
        )

        # Add ground truth labels if provided
        if ground_truth_labels:
            full_prompt += "\n\nGround truth labels for each image:\n"
            for i, image_labels in enumerate(ground_truth_labels):
                full_prompt += f"\nImage {i + 1}:\n"
                for label in image_labels:
                    full_prompt += f"- {label['label']} at bbox {label['bbox']}\n"

        return full_prompt

    def check_condition(vlm: VLMBase) -> VLMResponse:
        """Checks the condition using the VLM.

        Args:
            vlm: VLMBase instance to use for checking

        Returns:
            VLMResponse containing the condition check result and metadata
        """
        # Format the prompt for the VLM
        prompt_str = format_condition_prompt()

        # Use the VLM instance to generate a response
        try:
            raw_response_text = vlm.send_message(images=images, prompt=prompt_str)
        except Exception as e:
            return VLMResponse(
                condition=None,
                reason=f"VLM request failed: {str(e)}",
                raw_response="",
            )

        # Clean and parse the VLM's raw response
        cleaned_text = clean_json_response(raw_response_text)

        try:
            response_json = json.loads(cleaned_text)
        except json.JSONDecodeError as e:
            return VLMResponse(
                condition=None,
                reason=f"Failed to parse JSON response: {str(e)}",
                raw_response=raw_response_text,
            )

        condition_met = response_json.get("condition")
        reason_text = response_json.get("reason", "No reason provided.")

        if not isinstance(condition_met, bool):
            # Try to infer boolean if it's a string like "true" or "false"
            if isinstance(condition_met, str):
                if condition_met.lower() == "true":
                    condition_met = True
                elif condition_met.lower() == "false":
                    condition_met = False
                else:
                    condition_met = None  # Cannot determine
            else:
                condition_met = None  # Not a boolean or recognized string

        return VLMResponse(
            condition=condition_met,
            reason=str(reason_text),
            raw_response=raw_response_text,
        )

    return check_condition

"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-29 14:06:17
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-05 16:50:48
FilePath: /code_cc/projects/robot_learning/robot_learning/vlm/vlm_apps/condition_analyzer.py
Description:
Condition analyzer using a VLMBase compliant model.
TODO: unit test
"""

import json  # For parsing the VLMResponse from the VLM
from typing import Optional, Callable
from dataclasses import dataclass
from PIL import Image

from robot_learning.vlm.interface.vlm_base import VLMBase
from robot_learning.vlm.utils import clean_json_response


@dataclass
class VLMAnalysisResponse:
    """Represents the response from a VLM model for condition analysis."""

    condition: Optional[
        str
    ]  # Description of the current condition/state (None indicates failure)
    confidence: Optional[float]  # Confidence score 0-1 for the analysis
    raw_response: str  # Original response string from the VLM


def create_condition_analyzer(
    images: list[Image.Image],
) -> Callable[[VLMBase], VLMAnalysisResponse]:
    """Creates a functor for condition analysis that can be used with VLMBase.apply().

    Args:
        images: Images to analyze

    Returns:
        A callable that takes a VLMBase instance and returns a VLMAnalysisResponse
    """

    def format_analysis_prompt() -> str:
        """Formats the prompt for condition analysis."""
        system_message = (
            "You will be provided with one or more images taken at the same time but from different viewpoints. "
            "Please analyze all images together to get a complete understanding of the scene and describe "
            "the current condition or state of the environment."
            "\nProvide your analysis in JSON format with two fields: "
            '1. "condition": a clear, concise description of the current state/condition observed in the scene. '
            '2. "confidence": a number between 0.0 and 1.0 indicating your confidence in this analysis. '
            'Example JSON: {"condition": "The door is partially open with a chair blocking the entrance", "confidence": 0.85}. '
            "Focus on describing what you observe rather than making judgments about whether it's good or bad. "
            "Only return the JSON string."
        )

        system_message += """
        Objects to be analyzed: ['red bowl', 'green bowl', 'red plate', 'green plate'].
        You need to analyze whether the objects are stacked on each other or not.
        If bowl contains pasta, state that it contains pasta.
        connect your analysis with AND.
        example:
        (The red bowl is on the green plate) AND (The green bowl is on the red plate) AND (The red bowl contains pasta)
        """

        # Add the main query
        full_prompt = (
            system_message
            + "\n\nAnalyze the provided image(s) and describe the current condition/state."
        )

        return full_prompt

    def analyze_condition(vlm: VLMBase) -> VLMAnalysisResponse:
        """Analyzes the condition using the VLM.

        Args:
            vlm: VLMBase instance to use for analysis

        Returns:
            VLMAnalysisResponse containing the condition description and metadata
        """
        # Format the prompt for the VLM
        prompt_str = format_analysis_prompt()

        # Use the VLM instance to generate a response
        try:
            raw_response_text = vlm.send_message(images=images, prompt=prompt_str)
        except Exception as e:
            print(f"Error during analysis: {str(e)}")
            return VLMAnalysisResponse(
                condition=None,
                confidence=None,
                raw_response="",
            )

        # Clean and parse the VLM's raw response
        cleaned_text = clean_json_response(raw_response_text)

        try:
            response_json = json.loads(cleaned_text)
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON: {str(e)}")
            return VLMAnalysisResponse(
                condition=None,
                confidence=None,
                raw_response=raw_response_text,
            )

        condition_description = response_json.get("condition")
        confidence_score = response_json.get("confidence")

        # Validate condition description
        if not isinstance(condition_description, str):
            condition_description = None

        # Validate confidence score
        if isinstance(confidence_score, (int, float)):
            confidence_score = float(confidence_score)
            # Clamp confidence to [0, 1] range
            confidence_score = max(0.0, min(1.0, confidence_score))
        else:
            confidence_score = None

        return VLMAnalysisResponse(
            condition=condition_description,
            confidence=confidence_score,
            raw_response=raw_response_text,
        )

    return analyze_condition

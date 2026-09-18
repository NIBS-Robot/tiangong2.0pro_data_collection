"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-30 17:54:08
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-02 13:50:53
FilePath: /code_cc/projects/robot_learning/robot_learning/dora_node/vlm/examples/condition_checker_example.py
Description: Example usage of the condition checker.
"""

import os
import argparse
from PIL import Image
from robot_learning.vlm.vlm_apps import create_condition_checker, VLMResponse
from robot_learning.vlm.interface.gemini import GeminiInterface


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Check conditions in an image using VLM"
    )
    parser.add_argument("image_path", help="Path to the image file to analyze")
    parser.add_argument(
        "--condition",
        "-c",
        default="The door is open and there is a red cup on the table",
        help="Condition to check in the image",
    )
    args = parser.parse_args()

    # Initialize VLM interface
    vlm = GeminiInterface()  # Make sure to configure API keys etc.

    try:
        # Load an image to analyze
        if not os.path.exists(args.image_path):
            print(f"Image not found: {args.image_path}")
            return

        image = Image.open(args.image_path)

        # Create condition checker functor and apply it to the VLM
        result: VLMResponse = vlm.apply(
            create_condition_checker(
                image=image,
                condition=args.condition,
            )
        )

        # Process results
        if result.condition is not None:
            print(
                f"Condition check result: {'Satisfied' if result.condition else 'Not satisfied'}"
            )
            print(f"Reason: {result.reason}")
        else:
            print(f"Condition check failed: {result.reason}")
            print(f"Raw response: {result.raw_response}")

    finally:
        # Clean up the VLM session
        vlm.reset_chat_session()


if __name__ == "__main__":
    main()

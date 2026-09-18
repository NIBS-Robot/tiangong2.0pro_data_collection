"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-30 17:54:08
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-05 16:51:37
FilePath: /code_cc/projects/robot_learning/robot_learning/vlm/examples/condition_analyzer_example.py
Description: Example usage of the condition analyzer.
"""

import os
import argparse
from PIL import Image
from robot_learning.vlm.vlm_apps.condition_analyzer import (
    create_condition_analyzer,
    VLMAnalysisResponse,
)
from robot_learning.vlm.interface.gemini import GeminiInterface
from dotenv import load_dotenv

load_dotenv()


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Analyze conditions in image(s) using VLM"
    )
    parser.add_argument(
        "image_paths", nargs="+", help="Path(s) to the image file(s) to analyze"
    )
    args = parser.parse_args()

    # Initialize VLM interface
    vlm = GeminiInterface(
        api_key=os.getenv("GEMINI_API_KEY"), model_name=os.getenv("GEMINI_MODEL_NAME")
    )  # Make sure to configure API keys etc.
    vlm.start_chat_session()

    try:
        # Load images to analyze
        images = []
        for image_path in args.image_paths:
            if not os.path.exists(image_path):
                print(f"Image not found: {image_path}")
                return
            images.append(Image.open(image_path))

        print(f"Analyzing {len(images)} image(s)...")

        # Create condition analyzer functor and apply it to the VLM
        result: VLMAnalysisResponse = vlm.apply(
            create_condition_analyzer(
                images=images,
            )
        )

        # Process results
        print("\n" + "=" * 50)
        print("CONDITION ANALYSIS RESULTS")
        print("=" * 50)

        if result.condition is not None:
            print(f"Current Condition: {result.condition}")
            if result.confidence is not None:
                print(f"Confidence Score: {result.confidence:.2f}")
            else:
                print("Confidence Score: Not available")
        else:
            print("Analysis failed - no condition description available")
            if result.raw_response:
                print(f"Raw response: {result.raw_response}")

        print("=" * 50)

    except Exception as e:
        print(f"Error during analysis: {str(e)}")

    finally:
        # Clean up the VLM session
        vlm.reset_chat_session()


if __name__ == "__main__":
    main()

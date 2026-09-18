"""
Usage doc: https://xf4owgfh43k.sg.larksuite.com/wiki/PYEVwaisGizQ1OkhU1JlZYNsgIc
"""

import os
import argparse
import json
from PIL import Image
from robot_learning.vlm.vlm_apps import create_object_grounder, create_condition_checker
from robot_learning.vlm.interface import GeminiInterface
from dotenv import load_dotenv


def main():
    # Load .env from the current working directory
    load_dotenv(dotenv_path=os.path.join(os.getcwd(), ".env"))

    parser = argparse.ArgumentParser(
        description="Object grounding + condition checking pipeline"
    )
    parser.add_argument(
        "--input_json",
        "-j",
        required=True,
        help="Path to a JSON file containing image_path and annotations.",
    )
    parser.add_argument(
        "--condition", "-c", required=True, help="Condition to check in the image"
    )
    args = parser.parse_args()

    # Load input JSON
    if not os.path.exists(args.input_json):
        print(f"Input JSON file not found: {args.input_json}")
        return
    try:
        with open(args.input_json, "r") as f:
            input_data = json.load(f)
    except Exception as e:
        print(f"Failed to load input JSON: {e}")
        return

    image_path = input_data.get("image_path")
    if not os.path.exists(image_path):
        image_path = os.path.join(os.path.dirname(args.input_json), image_path)
    annotations = input_data.get("annotations", [])
    if not image_path or not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    if not annotations:
        print("No annotations found in input JSON.")
        return
    image = Image.open(image_path)

    # Build bounding_boxes dict for object grounder
    bounding_boxes = {ann["label"]: ann["bbox"] for ann in annotations}

    # Initialize VLM interface
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key is None:
        print("GEMINI_API_KEY environment variable not set.")
        return
    vlm = GeminiInterface(
        api_key=api_key,
        model_name=os.getenv("GEMINI_MODEL_NAME", "gemini-2.0-flash-exp"),
    )
    vlm.start_chat_session()

    try:
        # 1. Ground objects
        print("\n--- Object Grounding ---")
        grounder_result = vlm.apply(
            create_object_grounder(image=image, bounding_boxes=bounding_boxes)
        )
        if hasattr(grounder_result, "object_groundings"):
            print("Object groundings:")
            for obj, desc in grounder_result.object_groundings.items():
                print(f"  {obj}: {desc}")
        else:
            print("Object grounding failed or returned raw text:")
            print(grounder_result)
            return

        # 2. Condition checking
        print("\n--- Condition Checking ---")
        cond_result = vlm.apply(
            create_condition_checker(
                images=[image],
                condition=args.condition,
            )
        )
        if hasattr(cond_result, "condition"):
            print(
                f"Condition check result: {'Satisfied' if cond_result.condition else 'Not satisfied'}"
            )
            print(f"Reason: {cond_result.reason}")
        else:
            print("Condition checking failed or returned raw text:")
            print(cond_result)
    finally:
        vlm.reset_chat_session()


if __name__ == "__main__":
    main()

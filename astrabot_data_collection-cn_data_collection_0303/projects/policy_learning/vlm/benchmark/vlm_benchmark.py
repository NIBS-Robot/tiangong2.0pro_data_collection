"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-29 14:06:17
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-04 15:18:38
FilePath: /code_cc/projects/robot_learning/robot_learning/vlm/benchmark/vlm_benchmark.py
Description:
VLM Benchmark Tool

This module implements a benchmarking tool for Vision Language Models (VLM) that:
- Loads test cases from a config file
- Processes images directly
- Uses VLM interface to generate responses
- Tracks timing and accuracy
- Logs results to CSV files
"""

import os
import time
import json
import csv
from datetime import datetime
from pathlib import Path
from typing import Final, List, Dict, Any
from dataclasses import dataclass
from dotenv import load_dotenv

import cv2
from PIL import Image

from robot_learning.vlm.interface import (
    GeminiInterface,
    QwenInterface,
    VLMBase,
)
from robot_learning.vlm.vlm_apps import (
    create_condition_checker,
    create_object_detector,
    VLMResponse,
    DetectionResponse,
)

# Load environment variables from .env file
load_dotenv()


# Environment variables with type hints
CONFIG_FILE: Final[str] = os.getenv("CONFIG_FILE", "config.json")
GOOGLE_API_KEY: Final[str] = os.getenv("GOOGLE_API_KEY", "")
MODEL_FAMILY: Final[str] = os.getenv("MODEL_FAMILY", "gemini")
GEMINI_MODEL_NAME: Final[str] = os.getenv("GEMINI_MODEL_NAME", "gemini-2.0-flash-exp")
MOLMO_MODEL_NAME: Final[str] = os.getenv("MOLMO_MODEL_NAME", "allenai/Molmo-7B-D-0924")
QWEN_MODEL_PATH: Final[str] = os.getenv(
    "QWEN_MODEL_PATH", "Qwen/Qwen2.5-VL-3B-Instruct"
)
LOGS_DIR: Final[str] = os.getenv("LOGS_DIR", "logs")
DATASET_DIR: Final[str] = os.getenv("DATASET_DIR", "")
USE_ANNOTATED_IMAGES: Final[bool] = (
    os.getenv("USE_ANNOTATED_IMAGES", "false").lower() == "true"
)
USE_EXAMPLES: Final[bool] = os.getenv("USE_EXAMPLES", "true").lower() == "true"
USE_OBJECT_DETECTION: Final[bool] = (
    os.getenv("USE_OBJECT_DETECTION", "false").lower() == "true"
)
USE_GROUND_TRUTH_LABELS: Final[bool] = (
    os.getenv("USE_GROUND_TRUTH_LABELS", "false").lower() == "true"
)
OBJECTS_TO_DETECT: Final[List[str]] = os.getenv(
    "OBJECTS_TO_DETECT",
    "red plate,green plate,red bowl,green bowl,large bowl with pasta,pasta",
).split(",")


@dataclass
class BenchmarkResult:
    """Represents the result of a single benchmark test case"""

    test_id: str
    question: str
    ground_truth: bool
    prediction: bool
    reason: str
    timing_ms: float
    correct: bool
    answer: bool
    using_annotations: bool
    using_object_detection: bool
    using_ground_truth_labels: bool
    detected_objects_count: int

    def to_dict(self) -> dict:
        """Convert the result to a dictionary for CSV writing"""
        return {
            "test_id": self.test_id,
            "question": self.question,
            "ground_truth": self.ground_truth,
            "prediction": self.prediction,
            "reason": self.reason,
            "timing_ms": self.timing_ms,
            "correct": self.correct,
            "answer": self.answer,
            "using_annotations": self.using_annotations,
            "using_object_detection": self.using_object_detection,
            "using_ground_truth_labels": self.using_ground_truth_labels,
            "detected_objects_count": self.detected_objects_count,
        }


def ensure_logs_dir() -> Path:
    """Ensure the logs directory exists and return its path."""
    logs_path = Path(LOGS_DIR)
    logs_path.mkdir(parents=True, exist_ok=True)
    return logs_path


def get_log_filename(
    model_name: str,
    using_annotations: bool,
    load_examples: bool,
    use_object_detection: bool,
) -> str:
    """Generate a log filename based on model name and current timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    annotation_suffix = "_annotated" if using_annotations else ""
    examples_suffix = "_examples" if load_examples else ""
    object_detection_suffix = "_object_detection" if use_object_detection else ""
    return f"vlm_benchmark_{model_name}{annotation_suffix}{examples_suffix}{object_detection_suffix}_{timestamp}.csv"


def load_config(dataset_dir: str, config_file: str) -> Dict[str, Any]:
    """Load configuration from JSON file.

    Args:
        dataset_dir: Path to the dataset directory
        config_file: Name of the config file

    Returns:
        Dictionary containing the configuration

    Raises:
        ValueError: If config file is invalid or missing
    """
    if not dataset_dir:
        raise ValueError("DATASET_DIR environment variable is not set")

    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise ValueError(f"Dataset directory {dataset_dir} does not exist")

    config_path = dataset_path / config_file
    if not config_path.exists():
        raise ValueError(f"Config file {config_file} not found in {dataset_dir}")

    try:
        with open(config_path, "r") as f:
            config = json.load(f)
        return config
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in config file: {str(e)}")


def read_image(image_path: Path) -> Image.Image:
    """Read an image file into a PIL Image.

    Args:
        image_path: Path to the image file

    Returns:
        PIL Image object

    Raises:
        RuntimeError: If image cannot be read
    """
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Failed to read image {image_path}")
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(image)
    except Exception as e:
        raise RuntimeError(f"Error reading image {image_path}: {str(e)}")


class VLMBenchmark:
    """Benchmark tool for VLM models"""

    def __init__(
        self,
        vlm_type: str = "gemini",
        load_examples: bool = None,
        use_object_detection: bool = None,
        use_ground_truth_labels: bool = None,
    ):
        """Initialize the benchmark tool.

        Args:
            vlm_type: Type of VLM to use ("gemini", "molmo", or "qwen")
            load_examples: Whether to load few-shot examples. If None, uses USE_EXAMPLES env var.
            use_object_detection: Whether to perform object detection before condition checking. If None, uses USE_OBJECT_DETECTION env var.
            use_ground_truth_labels: Whether to provide ground truth labels to the VLM. If None, uses USE_GROUND_TRUTH_LABELS env var.
        """
        # Use provided parameter or fall back to environment variable
        if load_examples is None:
            load_examples = USE_EXAMPLES
        if use_object_detection is None:
            use_object_detection = USE_OBJECT_DETECTION
        if use_ground_truth_labels is None:
            use_ground_truth_labels = USE_GROUND_TRUTH_LABELS

        self.vlm_instance = self._create_vlm(vlm_type)
        self.vlm_instance.start_chat_session()
        self.vlm_type = vlm_type
        self.load_examples = load_examples
        self.use_object_detection = use_object_detection
        self.use_ground_truth_labels = use_ground_truth_labels
        self.results: List[BenchmarkResult] = []
        self.logs_dir = ensure_logs_dir()
        self.use_annotations = USE_ANNOTATED_IMAGES

        if vlm_type == "gemini":
            model_name_for_log = GEMINI_MODEL_NAME
        elif vlm_type == "molmo":
            model_name_for_log = MOLMO_MODEL_NAME.split("/")[-1]
        elif vlm_type == "qwen":
            model_name_for_log = QWEN_MODEL_PATH.split("/")[-1]
        else:
            raise NotImplementedError(f"Unsupported VLM type: {vlm_type}")

        # Include object detection and ground truth labels in log filename
        self.log_file = self.logs_dir / get_log_filename(
            model_name_for_log,
            self.use_annotations,
            self.load_examples,
            self.use_object_detection,
        )

    def _create_vlm(self, vlm_type: str) -> VLMBase:
        """Create a VLM instance.

        Args:
            vlm_type: Type of VLM to create

        Returns:
            VLMBase instance

        Raises:
            ValueError: If vlm_type is not supported
        """
        if vlm_type.lower() == "gemini":
            if not GOOGLE_API_KEY:
                raise ValueError("GOOGLE_API_KEY environment variable is not set")
            return GeminiInterface(api_key=GOOGLE_API_KEY, model_name=GEMINI_MODEL_NAME)
        elif vlm_type.lower() == "molmo":
            raise NotImplementedError("MolmoVLM interface is not yet implemented")
        elif vlm_type.lower() == "qwen":
            return QwenInterface(model_path=QWEN_MODEL_PATH)
        else:
            raise ValueError(f"Unsupported VLM type: {vlm_type}")

    def save_results_to_csv(self) -> None:
        """Save benchmark results to a CSV file."""
        if not self.results:
            print("No results to save")
            return

        # Get field names from the first result
        fieldnames = list(self.results[0].to_dict().keys())

        try:
            with open(self.log_file, "w", newline="") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for result in self.results:
                    writer.writerow(result.to_dict())
            print(f"\nResults saved to: {self.log_file}")
        except Exception as e:
            print(f"Error saving results to CSV: {str(e)}")

    def run_benchmark(self) -> None:
        """Run the benchmark on all test cases."""
        # Load configuration
        try:
            config = load_config(DATASET_DIR, CONFIG_FILE)
            print(f"Loaded configuration from {CONFIG_FILE}")
        except ValueError as e:
            print(f"Error loading configuration: {str(e)}")
            return

        if self.load_examples:
            example_dir = Path(DATASET_DIR) / "examples"
            prompts = (example_dir / "prompts.txt").read_text().splitlines()
            images = [example_dir / f"{i}.png" for i in range(len(prompts))]
            self.vlm_instance.add_to_context(
                user_message="""
                In the following examples, you'll be given an image-text pairs with the text describing the condition in the scene.
                """
            )
            for i, prompt in enumerate(prompts):
                img = read_image(images[i])
                self.vlm_instance.add_to_context([img], prompt)

        # Process each test case
        for test_id, test_case in config.items():
            try:
                # Get image paths and question
                image_paths = test_case["images"]
                question = test_case["question"]
                ground_truth = test_case["ground_truth"]
                answer = test_case["answer"]
                labels = (
                    test_case.get("labels", [])
                    if self.use_ground_truth_labels
                    else None
                )

                print(f"\nProcessing test case {test_id}")
                print(f"Question: {question}")
                print(f"Ground truth: {ground_truth}")
                print(f"Answer: {answer}")
                if self.use_ground_truth_labels:
                    print("Using ground truth labels")

                # Read all images for this test case
                images = []
                for img_path in image_paths:
                    full_path = Path(DATASET_DIR) / img_path.lstrip("./")
                    image = read_image(full_path)
                    images.append(image)
                    print(f"Loaded image: {img_path}")

                # Optionally perform object detection first
                detected_objects_count = 0
                if self.use_object_detection:
                    print("Performing object detection first...")
                    for i, image in enumerate(images):
                        detection_result: DetectionResponse = self.vlm_instance.apply(
                            create_object_detector(
                                image=image, objects_to_detect=OBJECTS_TO_DETECT
                            )
                        )
                        if detection_result.success:
                            detected_objects_count += len(
                                detection_result.detected_objects
                            )
                            print(
                                f"Image {i + 1}: Detected {len(detection_result.detected_objects)} objects"
                            )
                            for obj in detection_result.detected_objects:
                                print(f"  - {obj.type} at {obj.bbox}")
                        else:
                            print(
                                f"Image {i + 1}: Object detection failed: {detection_result.error_message}"
                            )

                # Generate response using new functor-style API
                start = time.time()
                response: VLMResponse = self.vlm_instance.apply(
                    create_condition_checker(
                        images=images,
                        condition=question,
                        ground_truth_labels=labels
                        if self.use_ground_truth_labels
                        else None,
                    )
                )
                end = time.time()
                timing = 1000 * (end - start)  # Convert to milliseconds

                # reset vlm chat history
                self.vlm_instance.reset_chat_session()

                # Create benchmark result
                result = BenchmarkResult(
                    test_id=test_id,
                    question=question,
                    ground_truth=ground_truth,
                    prediction=(
                        response.condition if response.condition is not None else False
                    ),
                    reason=response.reason,
                    timing_ms=timing,
                    answer=answer,
                    correct=(
                        response.condition == answer
                        if response.condition is not None
                        else False
                    ),
                    using_annotations=self.use_annotations,
                    using_object_detection=self.use_object_detection,
                    using_ground_truth_labels=self.use_ground_truth_labels,
                    detected_objects_count=detected_objects_count,
                )
                self.results.append(result)

                # Print results
                print(f"Response: {response.raw_response}")
                print(f"Condition: {response.condition}")
                print(f"Reason: {response.reason}")
                print(f"Timing: {timing:.2f} ms")
                print(f"Correct: {result.correct}")

            except Exception as e:
                print(f"Error processing test case {test_id}: {str(e)}")
                continue

        # Print summary and save results
        self.print_summary()
        self.save_results_to_csv()

    def print_summary(self) -> None:
        """Print a summary of the benchmark results."""
        if not self.results:
            print("\nNo results to summarize")
            return

        total = len(self.results)
        correct = sum(1 for r in self.results if r.correct)
        accuracy = (correct / total) * 100 if total > 0 else 0
        avg_timing = sum(r.timing_ms for r in self.results) / total if total > 0 else 0

        print("\nBenchmark Summary:")
        print(f"Model: {self.vlm_type}")
        print(f"Using Annotated Images: {self.use_annotations}")
        print(f"Using Examples: {self.load_examples}")
        print(f"Using Object Detection: {self.use_object_detection}")
        print(f"Using Ground Truth Labels: {self.use_ground_truth_labels}")
        print(f"Total test cases: {total}")
        print(f"Correct predictions: {correct}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Average timing: {avg_timing:.2f} ms")


def main():
    """Main function to run the benchmark."""
    # Initialize benchmark tool
    benchmark = VLMBenchmark(
        vlm_type=MODEL_FAMILY,
        load_examples=USE_EXAMPLES,
        use_object_detection=USE_OBJECT_DETECTION,
        use_ground_truth_labels=USE_GROUND_TRUTH_LABELS,
    )

    # Run benchmark
    benchmark.run_benchmark()


if __name__ == "__main__":
    main()

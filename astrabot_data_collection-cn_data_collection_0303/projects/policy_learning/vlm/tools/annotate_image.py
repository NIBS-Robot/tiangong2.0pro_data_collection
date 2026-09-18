"""
Author: C.C che.chen@quantgroup.com
Date: 2025-06-04 12:09:55
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-04 12:49:44
FilePath: /code_cc/projects/robot_learning/robot_learning/vlm/tools/annotate_image.py
Description: A tool to annotate images with bounding boxes and labels and save the annotations to a JSON file.
"""

import cv2
import json
import os
from typing import List, Dict, Tuple


class ImageAnnotator:
    def __init__(self, image_path: str):
        self.image_path = image_path
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image from {image_path}")

        self.annotations: List[Dict] = []
        self.current_box: List[Tuple[int, int]] = []
        self.drawing = False
        self.current_label = ""

        # Create window and set mouse callback
        cv2.namedWindow("Image Annotator")
        cv2.setMouseCallback("Image Annotator", self._mouse_callback)

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.current_box = [(x, y)]

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                img_copy = self.image.copy()
                cv2.rectangle(img_copy, self.current_box[0], (x, y), (0, 255, 0), 2)
                cv2.imshow("Image Annotator", img_copy)

        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.current_box.append((x, y))

            # Get label from user
            self.current_label = input("Enter label for this bounding box: ")

            # Add annotation
            x1, y1 = self.current_box[0]
            x2, y2 = self.current_box[1]
            self.annotations.append(
                {
                    "label": self.current_label,
                    "bbox": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)],
                }
            )

            # Draw final box with label
            cv2.rectangle(
                self.image, self.current_box[0], self.current_box[1], (0, 255, 0), 2
            )
            cv2.putText(
                self.image,
                self.current_label,
                (min(x1, x2), min(y1, y2) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Image Annotator", self.image)

    def annotate(self):
        """Start the annotation process"""
        cv2.imshow("Image Annotator", self.image)

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):  # Press 'q' to quit
                break
            elif key == ord("s"):  # Press 's' to save
                self.save_annotations()
                break

        cv2.destroyAllWindows()

    def save_annotations(self):
        """Save annotations to a JSON file"""
        output_path = os.path.splitext(self.image_path)[0] + "_annotations.json"
        with open(output_path, "w") as f:
            json.dump(
                {"image_path": self.image_path, "annotations": self.annotations},
                f,
                indent=2,
            )
        print(f"Annotations saved to {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Image Annotation Tool")
    parser.add_argument("image_path", help="Path to the image file")
    args = parser.parse_args()

    annotator = ImageAnnotator(args.image_path)
    print("Instructions:")
    print("- Click and drag to draw a bounding box")
    print("- Enter a label when prompted")
    print("- Press 's' to save annotations and quit")
    print("- Press 'q' to quit without saving")
    annotator.annotate()


if __name__ == "__main__":
    main()

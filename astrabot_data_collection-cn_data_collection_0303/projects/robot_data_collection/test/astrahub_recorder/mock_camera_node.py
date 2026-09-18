"""
Mock camera node for testing - generates synthetic image data.

Author: Auto-generated
Date: 2025-01-XX
Description: Generates mock camera images for testing the AstraHub recorder.
"""

import os
import dora
import numpy as np
import pyarrow as pa
import time
from robot_common.utils.dora import DoraImageCodec, RGB8


def main():
    """Main entry point for mock camera node."""
    node = dora.Node()
    print("[mock_camera] Mock camera node started")

    # Get configuration from environment
    image_width = int(os.getenv("IMAGE_WIDTH", 640))
    image_height = int(os.getenv("IMAGE_HEIGHT", 480))
    fps = int(os.getenv("FPS", 30))
    camera_id = os.getenv("CAMERA_ID", "0")
    output_name = os.getenv("OUTPUT_NAME", "image")  # left_image, right_image, or image
    is_stereo = bool(int(os.getenv("IS_STEREO", "0")))  # If true, output both left and right

    frame_count = 0
    start_time = time.time()

    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]

            if dora_id == "tick":
                # Generate mock image with animated pattern
                frame_count += 1
                t = (time.time() - start_time) % 4  # 4 second cycle

                # Create animated gradient pattern
                x = np.linspace(0, 2 * np.pi, image_width)
                y = np.linspace(0, 2 * np.pi, image_height)
                X, Y = np.meshgrid(x, y)

                # Animated pattern using sine waves
                phase = t * 0.5
                R = (np.sin(X + phase) + 1) * 127.5
                G = (np.sin(Y + phase) + 1) * 127.5
                B = (np.sin(X + Y + phase) + 1) * 127.5

                # Combine channels and convert to uint8
                rgb_image = np.stack([R, G, B], axis=-1).astype(np.uint8)

                # Encode image using DoraImageCodec
                encoded_data, metadata = DoraImageCodec.encode_array(
                    rgb_image, RGB8(), src_color_format="rgb"
                )

                if is_stereo:
                    # For stereo cameras, output both left and right (slightly different patterns)
                    # Left image
                    node.send_output("left_image", pa.array(encoded_data), metadata=metadata)
                    
                    # Right image (slightly shifted phase for stereo effect)
                    phase_right = t * 0.5 + 0.1
                    R_right = (np.sin(X + phase_right) + 1) * 127.5
                    G_right = (np.sin(Y + phase_right) + 1) * 127.5
                    B_right = (np.sin(X + Y + phase_right) + 1) * 127.5
                    rgb_image_right = np.stack([R_right, G_right, B_right], axis=-1).astype(np.uint8)
                    encoded_data_right, metadata_right = DoraImageCodec.encode_array(
                        rgb_image_right, RGB8(), src_color_format="rgb"
                    )
                    node.send_output("right_image", pa.array(encoded_data_right), metadata=metadata_right)
                else:
                    # Single output
                    node.send_output(output_name, pa.array(encoded_data), metadata=metadata)

                if frame_count % 30 == 0:
                    print(f"[mock_camera] Published {frame_count} frames")

            elif dora_id == "stop":
                print("[mock_camera] Stopping...")
                break

            elif dora_id == "episode_status":
                # Just pass through episode status (for head camera)
                status = event["value"][0].as_py()
                # Could use this to change image pattern, but not necessary for testing
                pass


if __name__ == "__main__":
    main()


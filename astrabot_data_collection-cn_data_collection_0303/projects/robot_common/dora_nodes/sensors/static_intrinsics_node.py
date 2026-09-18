"""
Author: Camera Calibration Helper
Date: 2025-12-01
Description: Node that provides static camera intrinsics for webcams during calibration.
             This is needed because webcam_node doesn't provide intrinsics output.
"""

from dora import Node
import numpy as np
import json
import os
import pyarrow as pa


def create_intrinsics_json(fx, fy, ppx, ppy, dist_coeffs):
    """Create intrinsics JSON string"""
    intrinsics = {
        "fx": fx,
        "fy": fy,
        "ppx": ppx,
        "ppy": ppy,
        "coeffs": dist_coeffs.tolist(),
    }
    return json.dumps(intrinsics)


def main():
    node = Node()

    # Load top camera intrinsics from environment
    top_fx = float(os.getenv("TOP_FX", "600.0"))
    top_fy = float(os.getenv("TOP_FY", "600.0"))
    top_cx = float(os.getenv("TOP_CX", "320.0"))
    top_cy = float(os.getenv("TOP_CY", "240.0"))
    top_dist_str = os.getenv("TOP_DIST_COEFFS", "0.0,0.0,0.0,0.0,0.0")
    top_dist_coeffs = np.array(
        [float(x.strip()) for x in top_dist_str.split(",")], dtype=np.float32
    )

    # Load bottom camera intrinsics from environment
    bot_fx = float(os.getenv("BOT_FX", "600.0"))
    bot_fy = float(os.getenv("BOT_FY", "600.0"))
    bot_cx = float(os.getenv("BOT_CX", "320.0"))
    bot_cy = float(os.getenv("BOT_CY", "240.0"))
    bot_dist_str = os.getenv("BOT_DIST_COEFFS", "0.0,0.0,0.0,0.0,0.0")
    bot_dist_coeffs = np.array(
        [float(x.strip()) for x in bot_dist_str.split(",")], dtype=np.float32
    )

    # Create JSON strings
    top_intrinsics_json = create_intrinsics_json(
        top_fx, top_fy, top_cx, top_cy, top_dist_coeffs
    )
    bot_intrinsics_json = create_intrinsics_json(
        bot_fx, bot_fy, bot_cx, bot_cy, bot_dist_coeffs
    )

    print("Top camera intrinsics:")
    print(f"  fx={top_fx}, fy={top_fy}, cx={top_cx}, cy={top_cy}")
    print(f"  distortion: {top_dist_coeffs}")
    print("\nBottom camera intrinsics:")
    print(f"  fx={bot_fx}, fy={bot_fy}, cx={bot_cx}, cy={bot_cy}")
    print(f"  distortion: {bot_dist_coeffs}")

    # Main loop - publish intrinsics periodically
    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "tick":
                # Send intrinsics for both cameras
                node.send_output(
                    "top_intrinsics",
                    pa.array([top_intrinsics_json]),
                )
                node.send_output(
                    "bot_intrinsics",
                    pa.array([bot_intrinsics_json]),
                )
            elif event["id"] == "stop":
                break


if __name__ == "__main__":
    main()

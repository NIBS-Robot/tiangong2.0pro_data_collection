import cv2
from gui.interactive_utils import image_to_torch, index_numpy_to_one_hot_torch
# from cutie.model.cutie import CUTIE
from cutie.inference.inference_core import InferenceCore
from cutie.utils.get_default_model import get_default_model
import pyrealsense2 as rs
import numpy as np
import torch
import os
import argparse
from flask import Flask, jsonify
import sys

# Now import SAM2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import threading
# import time
# import multiprocessing as mp
# from multiprocessing import Process, Queue
import matplotlib.pyplot as plt
import base64
# import io
from werkzeug.serving import make_server


sys.path.append("/home/qtus/samurai/sam2")


# Add global variables for sharing data between threads
class SharedState:
    def __init__(self):
        self.current_mask = None
        self.current_image = None
        self.current_depth = None
        self.depth_intrinsics = None
        self.lock = threading.Lock()


shared_state = SharedState()

# Create Flask app
app = Flask(__name__)


@app.route("/data", methods=["GET"])
def get_data():
    with shared_state.lock:
        if shared_state.current_mask is None:
            return jsonify({"error": "No data available"}), 404

        # Convert color image to base64
        _, img_encoded = cv2.imencode(".png", shared_state.current_image)
        img_b64 = base64.b64encode(img_encoded).decode("utf-8")

        # Convert depth image to base64
        # Make sure depth is in uint16 format for efficient transfer
        depth_data = shared_state.current_depth.astype(
            np.uint16
        )  # RealSense depth is in uint16
        depth_bytes = depth_data.tobytes()
        depth_b64 = base64.b64encode(depth_bytes).decode("utf-8")

        # Convert mask to base64
        mask_bytes = shared_state.current_mask.tobytes()
        mask_b64 = base64.b64encode(mask_bytes).decode("utf-8")

        # Get depth intrinsics
        intrinsics = shared_state.depth_intrinsics
        intrinsics_dict = {
            "fx": intrinsics.fx,
            "fy": intrinsics.fy,
            "ppx": intrinsics.ppx,
            "ppy": intrinsics.ppy,
            "width": intrinsics.width,
            "height": intrinsics.height,
            "model": str(intrinsics.model),
            "coeffs": (
                intrinsics.coeffs
                if isinstance(intrinsics.coeffs, list)
                else intrinsics.coeffs.tolist()
            ),
        }

        return jsonify(
            {
                "image": {
                    "data": img_b64,
                    "shape": shared_state.current_image.shape,
                    "dtype": str(shared_state.current_image.dtype),
                },
                "depth": {
                    "data": depth_b64,
                    "shape": shared_state.current_depth.shape,
                    "dtype": str(shared_state.current_depth.dtype),
                },
                "mask": {
                    "data": mask_b64,
                    "shape": shared_state.current_mask.shape,
                    "dtype": str(shared_state.current_mask.dtype),
                },
                "depth_intrinsics": intrinsics_dict,
            }
        )


class FlaskServer(threading.Thread):
    def __init__(self, app, host="0.0.0.0", port=5000):
        threading.Thread.__init__(self)
        self.srv = make_server(host, port, app)
        self.ctx = app.app_context()
        self.ctx.push()

    def run(self):
        print("Starting Flask server on 0.0.0.0:5000...")
        self.srv.serve_forever()

    def shutdown(self):
        self.srv.shutdown()


def run_flask():
    server = FlaskServer(app)
    server.daemon = (
        True  # This ensures the thread will be stopped when the main program exits
    )
    server.start()
    return server


# Add a test endpoint
@app.route("/test", methods=["GET"])
def test():
    return jsonify({"status": "ok"})


class DisplayManager:
    def __init__(self):
        self.running = True
        self.video_writer = None
        self.new_points = []  # Store clicked points
        self.reset_tracking = False
        # Setup matplotlib figure
        plt.ion()
        self.fig, self.ax = plt.subplots()
        self.ax.set_title("Tracking")
        self.img_plot = None

        # Connect mouse click event
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _on_click(self, event):
        if event.inaxes == self.ax:
            x, y = int(event.xdata), int(event.ydata)
            self.new_points.append((x, y))
            print(f"Point added: ({x}, {y})")

    def get_points(self):
        points = self.new_points.copy()
        return points

    def should_reset_tracking(self):
        if self.reset_tracking:
            self.reset_tracking = False
            return True
        return False

    def start(self):
        pass

    def initialize_video_writer(self, filename, frame_size, fps=30):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video_writer = cv2.VideoWriter(filename, fourcc, fps, frame_size)

    def put_frame(self, frame):
        try:
            # Update matplotlib display
            if self.img_plot is None:
                self.img_plot = self.ax.imshow(frame)
            else:
                self.img_plot.set_data(frame)

            # Refresh the plot
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            plt.pause(0.001)  # Small pause to update display

            # Save frame if video writer is initialized
            if self.video_writer is not None:
                self.video_writer.write(frame)

            # Check if window was closed
            if not plt.get_fignums():
                self.running = False

        except Exception as e:
            print(f"Display error: {e}")

    def stop(self):
        self.running = False
        if self.video_writer is not None:
            self.video_writer.release()
        plt.close("all")


def mouse_callback(new_points, event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:  # Check for left mouse button click
        new_points.append((x, y))  # Add the clicked point to the list
        print(f"Point added: ({x}, {y})")  # Print the point for debugging


def initialize_camera():
    # Create a pipeline
    pipeline = rs.pipeline()
    config = rs.config()

    # Get device product line for setting a supporting resolution
    pipeline_wrapper = rs.pipeline_wrapper(pipeline)
    pipeline_profile = config.resolve(pipeline_wrapper)
    device = pipeline_profile.get_device()
    device_product_line = str(device.get_info(rs.camera_info.product_line))

    print("================================================")
    print("RealSense Device:", device_product_line)

    # Configure streams
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 5)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 5)

    # Start streaming
    pipeline.start(config)

    return pipeline


def initialize_cutie():
    # Simple initialization like in try_video.py
    model = get_default_model()
    inference_core = InferenceCore(model, cfg=model.cfg)
    return inference_core


def initialize_sam2(model_path):
    model_cfg = determine_model_cfg(model_path)
    model = build_sam2(model_cfg, model_path)
    return SAM2ImagePredictor(model)


def determine_model_cfg(model_path):
    """Determine model config path"""
    # sam2_root = "/home/qtus/samurai/sam2/"
    sam2_root = ""

    if "large" in model_path:
        return os.path.join(sam2_root, "configs/samurai/sam2.1_hiera_l.yaml")
    elif "base_plus" in model_path:
        return os.path.join(sam2_root, "configs/samurai/sam2.1_hiera_b+.yaml")
    elif "small" in model_path:
        return os.path.join(sam2_root, "configs/samurai/sam2.1_hiera_s.yaml")
    elif "tiny" in model_path:
        return os.path.join(sam2_root, "configs/samurai/sam2.1_hiera_t.yaml")
    else:
        raise ValueError("Unknown model size in path!")


def check_environment():
    print(f"Python path: {sys.executable}")
    print(f"NumPy version: {np.__version__}")
    print(f"NumPy path: {np.__file__}")


def main(args):
    # Start Flask server
    flask_server = run_flask()

    model_cfg = determine_model_cfg(args.model_path)
    sam2_predictor = SAM2ImagePredictor(build_sam2(model_cfg, args.model_path))

    device = "cuda"
    torch.cuda.empty_cache()
    cutie = get_default_model()
    processor = InferenceCore(cutie, cfg=cutie.cfg)
    pipeline = initialize_camera()

    # Get camera profiles and intrinsics
    profile = pipeline.get_active_profile()
    color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
    depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
    color_intrinsics = color_profile.get_intrinsics()
    depth_intrinsics = depth_profile.get_intrinsics()

    # Store depth intrinsics in shared state
    shared_state.depth_intrinsics = depth_intrinsics

    # current_frame_index = 0

    # Initialize display manager
    display_mgr = DisplayManager()

    # Initialize video writer if save_video is True
    if args.save_video:
        output_path = args.video_output_path or "output.mp4"
        frame_size = (color_intrinsics.width, color_intrinsics.height)
        display_mgr.initialize_video_writer(output_path, frame_size)
        print(f"Saving video to: {output_path}")

    num_points = 1
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            while display_mgr.running:
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()

                if not color_frame or not depth_frame:
                    print("\nCan't receive frames. Exiting ...")
                    break

                # Convert frames to numpy arrays
                color_image = np.asanyarray(color_frame.get_data())
                depth_image = np.asanyarray(depth_frame.get_data())

                frame_torch = image_to_torch(color_image, device=device)

                points = display_mgr.get_points()
                if points:
                    new_points = points[-1]
                    if new_points and len(points) == num_points:
                        processor = InferenceCore(cutie, cfg=cutie.cfg)
                        display_mgr.put_frame(color_image)
                        # Set image for each new point
                        sam2_predictor.set_image(color_image)

                        input_point = np.array([new_points], dtype=np.float32)
                        input_label = np.array([1], dtype=np.int32)

                        masks, scores, logits = sam2_predictor.predict(
                            point_coords=input_point,
                            point_labels=input_label,
                            multimask_output=True,
                        )
                        # Print total number of masks and their scores
                        print(f"Total number of masks: {len(masks)}")
                        print(f"Scores for all masks: {scores}")

                        # Find the mask with largest area
                        best_mask_idx = np.argmax(scores)  # Get index of largest mask

                        mask_array = np.array(masks[best_mask_idx])

                        print(
                            f"Selected mask {best_mask_idx} with score {scores[best_mask_idx]}"
                        )

                        mask_torch = index_numpy_to_one_hot_torch(mask_array, 2).to(
                            device
                        )
                        prediction = processor.step(
                            frame_torch, mask_torch[1:], idx_mask=False
                        )
                        num_points += 1

                        # After creating the mask, update all shared state
                else:
                    display_mgr.put_frame(color_image)
                    continue

                prediction = processor.step(frame_torch)

                # Process mask and create overlay
                mask = processor.output_prob_to_mask(prediction)
                mask_np = mask.cpu().numpy().astype(np.uint8)

                # Create RGB mask image (without alpha channel)
                color = np.array([30, 144, 255])  # Use RGB values directly
                h, w = mask.shape[-2:]
                mask_image_display = mask_np.reshape(h, w, 1) * color.reshape(1, 1, 3)
                mask_image_display = mask_image_display.astype(np.uint8)

                # Find and draw contours
                contours, _ = cv2.findContours(
                    mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                )
                # Smooth contours
                contours = [
                    cv2.approxPolyDP(contour, epsilon=0.01, closed=True)
                    for contour in contours
                ]
                cv2.drawContours(
                    mask_image_display, contours, -1, (255, 255, 255), thickness=1
                )

                # Create overlay
                overlay = color_image.copy()
                overlay = cv2.addWeighted(overlay, 0.4, mask_image_display, 0.6, 0)
                overlay = overlay.astype(np.uint8)
                # Display and save frame
                # Create RGB mask image (without alpha channel)
                color_white = np.array([255, 255, 255])  # Use RGB values directly
                h, w = mask.shape[-2:]
                mask_image = mask_np.reshape(h, w, 1) * color_white.reshape(1, 1, 3)
                mask_image = mask_image.astype(np.uint8)

                # display_mgr.put_frame(mask_image)
                # display_mgr.put_frame(mask_image_display)
                # display_mgr.put_frame(overlay)

                with shared_state.lock:
                    shared_state.current_mask = mask_np
                    shared_state.current_image = color_image
                    # Make sure depth is in the original uint16 format
                    shared_state.current_depth = depth_image
                    shared_state.depth_intrinsics = depth_intrinsics

    except Exception as e:
        print(f"Error: {e}")
        raise

    finally:
        # Cleanup
        flask_server.shutdown()
        display_mgr.stop()
        pipeline.stop()
        print("Camera stopped successfully")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        default="/home/qtus/samurai/sam2/checkpoints/sam2.1_hiera_large.pt",
        help="Path to the model checkpoint (relative to project root or absolute)",
    )
    parser.add_argument(
        "--save_video",
        default=False,
        action="store_true",
        help="Save the output as a video",
    )
    parser.add_argument(
        "--video_output_path",
        type=str,
        default=None,
        help="Path to save the output video (default: output.mp4)",
    )
    args = parser.parse_args()
    main(args)

import cv2
from gui.interactive_utils import image_to_torch, index_numpy_to_one_hot_torch
# from cutie.model.cutie import CUTIE
from cutie.inference.inference_core import InferenceCore
from cutie.utils.get_default_model import get_default_model
import os
import torch
# from torchvision.transforms.functional import to_tensor
# from PIL import Image
import numpy as np
import argparse
import sys
import time
from robot_common.dataset.dataset_utils.video_utils import decode_all_video_frames_torchvision
# Now import SAM2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import matplotlib.pyplot as plt

import warnings
import logging
import subprocess

# At the start of your script
sys.path.append("/home/qtus/samurai/sam2")
warnings.filterwarnings('ignore', category=UserWarning)
logging.getLogger('libav').setLevel(logging.ERROR)

class DisplayManager:
    def __init__(self):
        self.running = True
        self.new_points = []
        
        # Setup matplotlib figure
        plt.ion()
        self.fig, self.ax = plt.subplots()
        self.ax.set_title('Select point on first frame')
        self.img_plot = None
        
        # Connect mouse click event
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)

    def _on_click(self, event):
        if event.inaxes == self.ax:
            x, y = int(event.xdata), int(event.ydata)
            self.new_points.append((x, y))
            print(f"Point added: ({x}, {y})")

    def get_points(self):
        points = self.new_points.copy()
        return points

    def put_frame(self, frame):
        try:
            if self.img_plot is None:
                self.img_plot = self.ax.imshow(frame)
            else:
                self.img_plot.set_data(frame)
            
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            plt.pause(0.001)

        except Exception as e:
            print(f"Display error: {e}")

    def stop(self):
        self.running = False
        plt.close('all')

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
    
def convert_video(input_path, output_path):
    """Convert video to H.264 format"""
    command = [
        'ffmpeg', '-i', input_path,
        '-c:v', 'libx264',
        '-y',  # Overwrite output file if it exists
        output_path
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error converting video: {e.stderr.decode()}")
        return False

def torch_to_numpy_frame(frame_torch):
    """Convert torch tensor frame to numpy array for OpenCV"""
    # Move to CPU and convert to numpy
    frame_np = frame_torch.cpu().numpy()
    
    # Check if frame is already in HWC format (from VideoReader)
    if frame_np.shape[-1] == 3:  # If last dimension is channels
        frame_np = frame_np  # Already in correct format
    else:  # If in CHW format
        frame_np = frame_np.transpose(1, 2, 0)
    
    # Convert from float [0,1] to uint8 [0,255] if needed
    if frame_np.dtype == np.float32:
        frame_np = (frame_np * 255).astype(np.uint8)
    
    # Convert from RGB to BGR for OpenCV
    frame_np = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
    
    return frame_np

def process_video(video_path, output_video_dir, output_image_dir, sam2_predictor, processor, device, start_frame=0):
    """Process a single video file starting from specified frame"""
    # Get episode number from filename
    episode_num = os.path.splitext(os.path.basename(video_path))[0].split('_')[1]
    print(f"\nProcessing episode {episode_num}")
    
    # Create output directories
    os.makedirs(os.path.join(output_image_dir, f'episode_{episode_num}'), exist_ok=True)
    
    # Read video frames
    frames = decode_all_video_frames_torchvision(video_path)
    total_frames = len(frames)
    
    # Setup video writer
    video_path = os.path.join(output_video_dir, f'episode_{episode_num}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, 30, 
                         (frames[0].shape[2], frames[0].shape[1]), 
                         isColor=False)
    
    # Initialize display manager
    display_mgr = DisplayManager()
    mask_initialized = False

    try:
        with torch.inference_mode(), torch.cuda.amp.autocast(enabled=True):
            frame_idx = start_frame  # Start from specified frame
            while frame_idx < total_frames:
                frame = frames[frame_idx]
                print(f'\rProcessing frame {frame_idx}/{total_frames-1}', end='')
                frame_torch = frame.to(device)
                display_frame = torch_to_numpy_frame(frame)
                frame_torch = image_to_torch(display_frame, device=device)

                if not mask_initialized:
                    display_mgr.put_frame(display_frame)
                    points = display_mgr.get_points()
                    
                    if points:
                        point = points[-1]
                        sam2_predictor.set_image(display_frame)
                        input_point = np.array([point], dtype=np.float32)
                        input_label = np.array([1], dtype=np.int32)
                        
                        masks, scores, logits = sam2_predictor.predict(
                            point_coords=input_point,
                            point_labels=input_label,
                            multimask_output=True,
                        )
                        
                        # Calculate areas for each mask
                        # areas = [np.sum(mask) for mask in masks]

                        # Select mask with smallest area
                        # best_mask_idx = np.argmin(areas)
                        best_mask_idx = np.argmax(scores)

                        mask_array = masks[best_mask_idx]
                        
                        mask_torch = index_numpy_to_one_hot_torch(mask_array, 2).to(device)
                        prediction = processor.step(frame_torch, mask_torch[1:], idx_mask=False)
                        
                        mask = processor.output_prob_to_mask(prediction)
                        mask_np = mask.cpu().numpy().astype(np.uint8)
                        mask_np = np.where(mask_np > 0, 255, 0).astype(np.uint8)

                        # Save first frame mask
                        mask_path = os.path.join(output_image_dir, f'episode_{episode_num}', 
                                               f'frame_{frame_idx:06d}.png')
                        cv2.imwrite(mask_path, mask_np)
                        out.write(mask_np)
                        
                        mask_initialized = True
                        display_mgr.stop()
                        frame_idx += 1  # Increment only after saving
                    else:
                        time.sleep(3)
                        continue
                else:
                    prediction = processor.step(frame_torch)
                    mask = processor.output_prob_to_mask(prediction)
                    mask_np = mask.cpu().numpy().astype(np.uint8)
                    mask_np = np.where(mask_np > 0, 255, 0).astype(np.uint8)

                    mask_path = os.path.join(output_image_dir, f'episode_{episode_num}', 
                                           f'frame_{frame_idx:06d}.png')
                    cv2.imwrite(mask_path, mask_np)
                    out.write(mask_np)
                    frame_idx += 1  # Increment after saving

    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return False
    finally:
        out.release()
        cv2.destroyAllWindows()
        print(f"\nCompleted episode {episode_num}")
    return True

def main(args):
    device = 'cuda'
    torch.cuda.empty_cache()

    # Initialize models
    model_cfg = determine_model_cfg(args.model_path)
    sam2_predictor = SAM2ImagePredictor(build_sam2(model_cfg, args.model_path))
    cutie = get_default_model()
    processor = InferenceCore(cutie, cfg=cutie.cfg)

    # Setup directories
    output_video_dir = '/home/qtus/videos/observation_images_d455_mask'
    output_image_dir = '/home/qtus/images/observation_images_d455_mask'
    
    os.makedirs(output_video_dir, exist_ok=True)
    os.makedirs(output_image_dir, exist_ok=True)

    if args.video_file:
        # Process single specified video
        video_path = os.path.join('/home/qtus/observation_images_d455', args.video_file)
        if not os.path.exists(video_path):
            raise ValueError(f"Video file not found: {video_path}")
        
        print(f"\nProcessing single video: {args.video_file}")
        process_video(
            video_path=video_path,
            output_video_dir=output_video_dir,
            output_image_dir=output_image_dir,
            sam2_predictor=sam2_predictor,
            processor=processor,
            device=device
        )
    else:
        # Process all videos in directory
        input_dir = '/home/qtus/observation_images_d455'
        video_files = sorted([f for f in os.listdir(input_dir) 
                            if f.startswith('episode_') and f.endswith('.mp4')])
        
        # Filter videos to start from specified episode
        if args.start_episode > 0:
            video_files = [f for f in video_files 
                          if int(f.split('_')[1].split('.')[0]) >= args.start_episode]
        
        print(f"Found {len(video_files)} videos to process, starting from episode {args.start_episode}")
        
        # Process each video
        for video_file in video_files:
            video_path = os.path.join(input_dir, video_file)
            episode_num = int(video_file.split('_')[1].split('.')[0])
            print(f"\nProcessing episode {episode_num}")
            
            success = process_video(
                video_path=video_path,
                output_video_dir=output_video_dir,
                output_image_dir=output_image_dir,
                sam2_predictor=sam2_predictor,
                processor=processor,
                device=device
            )
            
            if not success:
                print("Processing interrupted by user")
                break

    print("\nAll processing complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", 
                       default="/home/qtus/samurai/sam2/checkpoints/sam2.1_hiera_large.pt",
                       help="Path to SAM2 model checkpoint")
    parser.add_argument("--video_file", type=str,
                       help="Specific video file to process (e.g., 'episode_000000.mp4')")
    parser.add_argument("--start_episode", type=int, default=0,
                       help="Episode number to start processing from")
    args = parser.parse_args()
    main(args)
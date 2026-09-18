'''
Author: Assistant
Date: 2025-10-16
Description: Frame recorder node to save observations for debugging and analysis.
'''

import os
import json
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Any
from datetime import datetime
from robot_common.dora_nodes.base_node import DoraNode, register_callback


class FrameRecorderNode(DoraNode):
    def __init__(self) -> None:
        super().__init__(name="FrameRecorderNode")
        
        # Configuration
        self.max_frames = self.get_env("MAX_FRAMES", cast=int, default=10)
        self.record_dir = self.get_env("RECORD_DIR", cast=str, default="./recorded_frames")
        
        # Create output directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_dir = Path(self.record_dir) / f"recording_{timestamp}"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Data storage
        self.frame_count = 0
        self.images = []
        self.states = []
        self.grippers = []
        self.image_paths = []
        
        # Latest data for pass-through
        self.latest_image = None
        self.latest_state = None
        self.latest_gripper = None
        
        # Recording state
        self.is_recording = False
        
        print(f"[FrameRecorder] Initialized. Will record up to {self.max_frames} frames")
        print(f"[FrameRecorder] Saving to: {self.save_dir}")
        print(f"[FrameRecorder] Press SPACE to start recording")
        
    @register_callback("record_image")
    def on_image(self, event: Dict[str, Any]) -> None:
        """Receive and store image data"""
        image_data = event["value"].to_numpy()
        
        # Handle different image formats/shapes
        # If flattened, reshape to (H, W, C)
        if len(image_data.shape) == 1:
            # Assume 640x480x3 based on common config
            image_data = image_data.reshape(480, 640, 3)
        elif len(image_data.shape) == 2:
            # Grayscale or needs channel dimension
            if image_data.shape[1] == 3:
                # Already (H*W, 3), reshape to (H, W, 3)
                image_data = image_data.reshape(480, 640, 3)
            else:
                # Grayscale (H, W)
                pass
        
        self.latest_image = image_data
        
        # Pass through
        if self.latest_image is not None:
            self.send_output("recorded_image", event["value"], metadata=event.get("metadata"))
        
    @register_callback("record_state")
    def on_state(self, event: Dict[str, Any]) -> None:
        """Receive and store state data"""
        self.latest_state = event["value"].to_numpy()
        
        # Pass through
        if self.latest_state is not None:
            self.send_output("recorded_state", event["value"], metadata=event.get("metadata"))
    
    @register_callback("record_gripper")
    def on_gripper(self, event: Dict[str, Any]) -> None:
        """Receive and store gripper data"""
        self.latest_gripper = event["value"].to_numpy()
        
        # Pass through
        if self.latest_gripper is not None:
            self.send_output("recorded_gripper", event["value"], metadata=event.get("metadata"))
    
    @register_callback("start")
    def on_start(self, event: Dict[str, Any]) -> None:
        """Start recording when space is pressed"""
        if not self.is_recording and self.frame_count < self.max_frames:
            self.is_recording = True
            print(f"[FrameRecorder] ✓ Recording STARTED! Will record {self.max_frames} frames")
    
    @register_callback("tick")
    def on_tick(self, event: Dict[str, Any]) -> None:
        """Save current frame on tick"""
        if not self.is_recording:
            return
            
        if self.frame_count >= self.max_frames:
            return
            
        # Only save if we have all data
        if self.latest_image is None or self.latest_state is None or self.latest_gripper is None:
            print(f"[FrameRecorder] Waiting for all data... (image: {self.latest_image is not None}, state: {self.latest_state is not None}, gripper: {self.latest_gripper is not None})")
            return
        
        # Save image
        image_filename = f"frame_{self.frame_count:04d}.png"
        image_path = self.save_dir / image_filename
        
        # Ensure correct shape and convert RGB to BGR for OpenCV
        image = self.latest_image
        if len(image.shape) == 3 and image.shape[2] == 3:
            # RGB image, convert to BGR
            image_bgr = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR)
        else:
            # Grayscale or other format
            image_bgr = image.astype(np.uint8)
        
        cv2.imwrite(str(image_path), image_bgr)
        
        # Store data
        self.images.append(self.latest_image.shape)  # Just store shape to save memory
        self.states.append(self.latest_state.tolist())
        self.grippers.append(self.latest_gripper.tolist())
        self.image_paths.append(image_filename)
        
        self.frame_count += 1
        
        print(f"[FrameRecorder] Recorded frame {self.frame_count}/{self.max_frames}")
        print(f"  Image: {self.latest_image.shape}")
        print(f"  State: {self.latest_state}")
        print(f"  Gripper: {self.latest_gripper}")
        
        # Save and stop when reaching max frames
        if self.frame_count >= self.max_frames:
            self.is_recording = False
            self._save_metadata()
            print(f"[FrameRecorder] ✓ Recording COMPLETED! Recorded {self.max_frames} frames")
            print(f"[FrameRecorder] Data saved to: {self.save_dir}")
    
    def _save_metadata(self):
        """Save metadata and numpy arrays"""
        # Save states and grippers as numpy arrays
        if self.states:
            states_array = np.array(self.states)
            np.save(self.save_dir / "states.npy", states_array)
        
        if self.grippers:
            grippers_array = np.array(self.grippers)
            np.save(self.save_dir / "grippers.npy", grippers_array)
        
        # Save metadata JSON
        metadata = {
            "num_frames": self.frame_count,
            "image_files": self.image_paths,
            "image_shapes": self.images,
            "states": self.states,
            "grippers": self.grippers,
            "timestamp": datetime.now().isoformat(),
        }
        
        with open(self.save_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"[FrameRecorder] Saved:")
        print(f"  - {len(self.image_paths)} images (PNG)")
        print(f"  - states.npy: shape {np.array(self.states).shape}")
        print(f"  - grippers.npy: shape {np.array(self.grippers).shape}")
        print(f"  - metadata.json")


def main() -> None:
    node = FrameRecorderNode()
    node.run()


if __name__ == "__main__":
    main()


# import argparse
import asyncio
# import json
# import logging
import os
# import platform
# import ssl
import time
# import numpy as np
# from aiohttp import web
# from aiortc import RTCPeerConnection, RTCSessionDescription
# from aiortc.contrib.media import MediaPlayer, MediaRelay
# from aiortc.rtcrtpsender import RTCRtpSender
import faulthandler
faulthandler.enable()


# Global variables
relay = None
webcam = None
numpy_source = None
frame_producer_task = None
ROOT = os.path.dirname(__file__)

class NumpyIOSource:
    """
    Custom I/O source for streaming NumPy RGB images to PyAV.
    """
    def __init__(self, width=640, height=480, fps=30):
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_duration = 1 / fps
        self.pos = 0
        self.size = 2**63  # Virtually infinite stream
        self.closed = False
        self.name = "numpy_stream"
        self._queue = asyncio.Queue(maxsize=5)  # Limit queue size to avoid memory issues
        self._last_frame_time = None
        self.stop_event = None
        
    def read(self, size):
        """Read bytes from the stream."""
        print(f"reading frame from queue: {self._queue.qsize()}")
        if self.closed:
            return b""
            
        try:
            # Get the next numpy array from the queue
            frame = self._queue.get_nowait()
            
            # Throttle based on fps
            current_time = time.time()
            if self._last_frame_time is not None:
                elapsed = current_time - self._last_frame_time
                if elapsed < self.frame_duration:
                    time.sleep(self.frame_duration - elapsed)
            
            self._last_frame_time = time.time()
            
            # Convert numpy array to bytes
            if frame.ndim == 3 and frame.shape[2] == 3:  # RGB format
                # Create a simple header with frame dimensions and format
                header = f"FRAME {self.width} {self.height} RGB\n".encode()
                frame_bytes = frame.tobytes()
                data = header + frame_bytes
                
                # Update position
                self.pos += len(data)
                return data
            else:
                return b""
                
        except asyncio.QueueEmpty:
            # No frame available, return empty data
            time.sleep(0.01)  # Avoid busy waiting
            return b""
    
    def seek(self, offset, whence):
        """Seek in the stream."""
        if whence == 0:  # SEEK_SET
            self.pos = offset
        elif whence == 1:  # SEEK_CUR
            self.pos += offset
        elif whence == 2:  # SEEK_END
            self.pos = self.size + offset
        return self.pos
    
    def tell(self):
        """Return the current position."""
        return self.pos
        
    def close(self):
        """Close the stream."""
        self.closed = True
    
    async def update_frame(self, numpy_array):
        """Add a numpy RGB frame to the queue."""
        # print(f"Adding frame to queue: frame: {numpy_array.shape}")
        try:
            # Use put_nowait with a timeout to avoid blocking indefinitely
            await asyncio.wait_for(self._queue.put(numpy_array.copy()), timeout=0.1)
            # print(f"frame added to queue: {numpy_array.shape}")
        except asyncio.TimeoutError:
            # Queue is full, discard frame
            # print("Queue is full, discarding frame")
            pass

# # Function to generate or get frames from your source
# async def produce_frames(source, stop_event):
#     """
#     Continuously produce frames and add them to the numpy source.
#     Replace the frame generation with your actual NPY RGB image source.
#     """
#     while not stop_event.is_set():
#         try:
#             # Example: Generate a random frame
#             # Replace this with your actual frame source
#             frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
#             # Draw a moving rectangle to show animation
#             t = time.time()
#             x = int((1 + np.sin(t)) * 240)
#             y = int((1 + np.cos(t)) * 160)
#             frame[y:y+100, x:x+100] = [255, 0, 0]  # Red rectangle
            
#             # Add frame to the source
#             await source.add_frame(frame)
            
#             # Control frame rate
#             await asyncio.sleep(0.033)  # ~30fps
            
#         except Exception as e:
#             print(f"Error producing frames: {e}")
#             await asyncio.sleep(0.1)

# async def get_video_frames(source, stop_event):
#     """
#     Continuously produce frames and add them to the numpy source.
#     Replace the frame generation with your actual NPY RGB image source.
#     """
#     while not stop_event.is_set():
#         try:
#             if self.shared["frame"] and not self.shared["frame"].empty():
#                 frame = self.shared["frame"].get_nowait()
#                 if frame is not None:
#                     for pc_id, tracks in list(self._active_tracks.items()): 
#                         if pc_id in self.pcs and self.pcs[pc_id].connectionState == "connected":
#                             tracks["video"].update_frame(frame)
            
#             # Add frame to the source
#             await source.add_frame(frame)
            
#             # Control frame rate
#             await asyncio.sleep(0.033)  # ~30fps
            
#         except Exception as e:
#             print(f"Error producing frames: {e}")
#             await asyncio.sleep(0.1)

# def create_local_tracks(play_from, decode, use_numpy_source=False):
#     global relay, webcam, numpy_source, frame_producer_task
    
#     if play_from:
#         player = MediaPlayer(play_from, decode=decode)
#         return player.audio, player.video
#     elif use_numpy_source:
#         # Create numpy source if it doesn't exist
#         if numpy_source is None:
#             numpy_source = NumpyIOSource(width=640, height=480, fps=30)
            
#             # Start frame producer task
#             stop_event = asyncio.Event()
#             frame_producer_task = asyncio.create_task(get_frames(numpy_source, stop_event))
            
#             # Store stop_event for cleanup
#             numpy_source.stop_event = stop_event
            
#         # Create MediaPlayer with numpy source
#         player = MediaPlayer(
#             numpy_source,
#             format='rawvideo',
#             options={
#                 'pixel_format': 'rgb24',
#                 'video_size': '640x480',
#                 'framerate': '30'
#             }
#         )
        
#         if relay is None:
#             relay = MediaRelay()
            
#         return None, relay.subscribe(player.video)
#     else:
#         options = {"framerate": "30", "video_size": "640x480"}
#         if relay is None:
#             if platform.system() == "Darwin":
#                 webcam = MediaPlayer(
#                     "default:none", format="avfoundation", options=options
#                 )
#             elif platform.system() == "Windows":
#                 webcam = MediaPlayer(
#                     "video=Integrated Camera", format="dshow", options=options
#                 )
#             else:
#                 webcam = MediaPlayer("/dev/video0", format="v4l2", options=options)
#             relay = MediaRelay()
#         return None, relay.subscribe(webcam.video)

# def force_codec(pc, sender, forced_codec):
#     kind = forced_codec.split("/")[0]
#     codecs = RTCRtpSender.getCapabilities(kind).codecs
#     transceiver = next(t for t in pc.getTransceivers() if t.sender == sender)
#     transceiver.setCodecPreferences(
#         [codec for codec in codecs if codec.mimeType == forced_codec]
#     )
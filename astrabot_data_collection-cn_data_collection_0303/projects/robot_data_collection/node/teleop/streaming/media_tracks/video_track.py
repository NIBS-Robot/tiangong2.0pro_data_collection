'''
Author: jinhong.yu yjh849625800@gmail.com
Date: 2025-03-11 19:21:57
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-09 05:21:29
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/teleop/streaming/media_tracks/video_track.py
Description: 

'''
import asyncio
import numpy as np
from aiortc import VideoStreamTrack
from av import VideoFrame


class DoraVideoStreamTrack(VideoStreamTrack):
    
    def __init__(self):
        super().__init__()
        # self._label = "video_track"
        self._frame_buffer = None
        self._new_frame = asyncio.Event()
        self._initialized = False
        self._default_shape = (480, 640, 3)  # 保留默认尺寸作为后备
    
    # @property
    # def label(self):
    #     return self._label
    
    def update_frame(self, frame):
        if frame is not None and isinstance(frame, np.ndarray):
            frame = frame.astype(np.uint8).copy()
            # 第一次收到帧时初始化
            if not self._initialized:
                self._default_shape = frame.shape
                self._initialized = True
            self._frame_buffer = frame
            self._new_frame.set()
    
    async def recv(self):
        pts, time_base = await self.next_timestamp()
        
        try:
            await asyncio.wait_for(self._new_frame.wait(), timeout=0.1)
        except asyncio.TimeoutError:
            pass
        finally:
            self._new_frame.clear()
        
        # 使用当前形状或默认形状生成随机帧
        if self._frame_buffer is None:
            shape = self._default_shape
            self._frame_buffer = np.random.randint(0, 255, shape, dtype=np.uint8)

        # 处理单通道图像
        if len(self._frame_buffer.shape) == 2 or self._frame_buffer.shape[2] == 1:
            self._frame_buffer = np.repeat(self._frame_buffer[..., np.newaxis] if len(self._frame_buffer.shape) == 2 else self._frame_buffer, 3, axis=2)

        frame = VideoFrame.from_ndarray(self._frame_buffer, format='rgb24')
        frame.pts = pts
        frame.time_base = time_base
        return frame
    
# class DoraSingleChannelVideoStreamTrack(VideoStreamTrack):
#     def __init__(self):
#         # self.id = f"{msgtype}_track"
#         super().__init__()
#         self._frame_buffer = None
#         self._new_frame = asyncio.Event()
#         self._frame_buffer = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
#         # self._rgb_frame_buffer = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
#     def update_frame(self, frame):  # Make this synchronous
#         """Update the frame buffer with a new frame."""
#         if frame is not None and isinstance(frame, np.ndarray):
#             frame = frame.astype(np.uint8)
#             self._frame_buffer = frame
#             self._new_frame.set()
    
#     async def recv(self):
#         pts, time_base = await self.next_timestamp()
        
#         try:
#             await asyncio.wait_for(self._new_frame.wait(), timeout=0.1)
#         except asyncio.TimeoutError:
#             pass
#         finally:
#             self._new_frame.clear()
#         # print(f"updated frame: {frame}, shape: {frame.size}")
#         # Ensure we always have a valid frame
#         if self._frame_buffer is None:
#             self._frame_buffer = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
#         else:
#             frame_buffer = np.zeros((480, 640, 3), dtype=np.uint8)
#             frame_buffer[:, :, 0] = self._frame_buffer
#             self._frame_buffer = frame_buffer
            
#         # frame = VideoFrame.from_ndarray(self._frame_buffer, format='gray8')
#         frame = VideoFrame.from_ndarray(self._rgb_frame_buffer, format='rgb24')
#         frame.pts = pts
#         frame.time_base = time_base
#         return frame
import asyncio
import numpy as np
from av import AudioFrame
from aiortc import MediaStreamTrack
import time
import fractions

class DoraAudioStreamTrack(MediaStreamTrack):
    kind = "audio"  # 指定类型为音频

    def __init__(self):
        super().__init__()
        # self._frame_buffer = None
        self._new_frame = asyncio.Event()
        # self._start = None
        # self._timestamp = None
        
        # 音频参数
        self._sample_rate = 48000  # 48kHz
        self._frame_duration = 0.01  # 10ms
        self._samples_per_frame = int(self._sample_rate * self._frame_duration)  # 480 samples
        
        # 初始化测试音频
        t = np.linspace(0, self._frame_duration, self._samples_per_frame, endpoint=False)
        test_tone = np.sin(2 * np.pi * 440 * t)  # 440Hz A音
        # 重要：reshape 为 [1, samples] 的形状
        self._frame_buffer = (test_tone * 32767 * 0.8).astype(np.int16).reshape(1, -1)
        
        print(f"Audio track initialized: {self._samples_per_frame} samples per frame")

    async def recv(self):
        # print("recv called")
        if hasattr(self, "_timestamp"):
            self._timestamp += self._samples_per_frame
            wait = self._start + (self._timestamp / self._sample_rate) - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
        else:
            self._start = time.time()
            self._timestamp = 0

        try:
            await asyncio.wait_for(self._new_frame.wait(), timeout=0.1)
        except asyncio.TimeoutError:
            pass
        finally:
            self._new_frame.clear()

        if self._frame_buffer is None:
            print("Warning: Frame buffer is None, generating silence")
            # 重要：创建正确形状的静音数据
            self._frame_buffer = np.zeros((1, self._samples_per_frame), dtype=np.int16)
        # data = np.ones((1, self._samples_per_frame), dtype=np.int16)
        # 创建音频帧 - 使用 'mono' 而不是 'stereo'
        frame = AudioFrame.from_ndarray(
            # data,
            self._frame_buffer,  # 已经是正确的形状 [1, samples]
            format='s16',
            layout='mono'  # 使用单声道
        )
        
        frame.pts = self._timestamp
        frame.sample_rate = self._sample_rate
        frame.time_base = fractions.Fraction(1, self._sample_rate)
        
        return frame

    def update_frame(self, frame): 
        """
        Args:
            frame: numpy array, shape [samples], dtype=np.int16
        """
        if frame is not None and isinstance(frame, np.ndarray):
            frame = frame.astype(np.int16)
            # 重要：确保正确的形状 [1, samples]
            if frame.ndim == 1:
                frame = frame.reshape(1, -1)
            self._frame_buffer = frame
            self._new_frame.set()
import time
import threading
from collections import deque
import numpy as np
import sounddevice as sd


class AudioPlayer:
    def __init__(self):
        self.sample_rate = 48000
        self.channels = 2
        self.samples_per_20ms = int(self.sample_rate * 0.02)

        self.audio_buffer = deque()
        self.buffer_lock = threading.Lock()

        self.output_stream = sd.OutputStream(
            channels=self.channels,
            samplerate=self.sample_rate,
            dtype='int16'
        )

        self.playing = True
        self.playback_thread = threading.Thread(target=self.play_audio_loop, daemon=True)

    def start(self):
        self.output_stream.start()
        self.playback_thread.start()

    def stop(self):
        self.playing = False
        self.output_stream.stop()
        self.output_stream.close()

    def push_audio_frame(self, np_data):
        with self.buffer_lock:
            self.audio_buffer.append((time.time(), np_data))

    def play_audio_loop(self):
        expected_play_time = time.time()

        while self.playing:
            with self.buffer_lock:
                buffer_size = len(self.audio_buffer)

                # 如果队列太满，丢弃过旧的帧，避免延迟累积
                max_buffer_size = 10  # 最多积压10帧
                while len(self.audio_buffer) > max_buffer_size:
                    self.audio_buffer.popleft()

                if buffer_size == 0:
                    frame_to_play = np.zeros((self.samples_per_20ms, self.channels), dtype=np.int16)
                else:
                    frame_to_play = self.audio_buffer.popleft()[1]

            
            self.output_stream.write(frame_to_play)

            # 保证 20ms 播放一次
            expected_play_time += 0.02
            now = time.time()
            sleep_time = expected_play_time - now
            if sleep_time > 0:
                time.sleep(sleep_time)
            # else:
            #     # 如果 sleep_time < 0，说明播放跟不上，丢帧避免越来越卡
            #     print(f"[AudioPlayer] Playback falling behind, skipping {abs(sleep_time)*1000:.2f}ms")


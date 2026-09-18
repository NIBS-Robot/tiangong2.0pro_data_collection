from dora import Node
import numpy as np
import pyarrow as pa
import random
import string
import os

class RerunFakeDataPublisher():
    def __init__(self, data_types: list[str]):
        self.data_types = data_types
        
    def run(self):
        self.node = Node()
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "tick":
                    for data_type in self.data_types:
                        data_type = data_type.strip()
                        fake_data, metadata = self.generate_fake_data(data_type)
                        self.node.send_output(f"fake_{data_type}", pa.array(fake_data), metadata=metadata)
                elif event["id"] == "stop":
                    print("[RerunFakeDataPublisher] Exit node.")
                    break

    def generate_fake_data(self, type: str):
        if type == "data":
            data = np.random.randn(7)
            metadata = {"shape": [7, 1]}
        elif type == "img":
            data = np.random.randint(0, 255, size=(480, 640, 3), dtype=np.uint8).flatten()
            metadata = {"shape": [480, 640, 3]}
        elif type == "log":
            data = ''.join(random.choices(string.ascii_letters + string.digits, k=100))
            metadata = {}
        elif type == "tf":
            data = np.random.randn(7)
            metadata = {"shape": [1, 7]}
        elif type == "urdf":
            data = np.random.randn(7)
            metadata = {}
        elif type == "audio":
            # 标准音频参数
            SAMPLE_RATE = 48000  # WebRTC 标准采样率
            CHANNELS = 1         # 单声道
            DURATION = 0.02      # 20ms 的音频片段 (WebRTC 标准)
            
            # 生成正弦波作为示例
            t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION), endpoint=False)
            frequency = 440  # 440Hz (标准 A 音)
            audio_data = np.sin(2 * np.pi * frequency * t)
            
            # 确保数据类型正确 (16位整数)
            audio_data = (audio_data * 32767).astype(np.int16)
            
            data = audio_data
            metadata = {
                "sample_rate": SAMPLE_RATE,
                "channels": CHANNELS,
                "shape": [len(audio_data)],
                "dtype": "int16"
            }
        else:
            raise ValueError(f"Invalid data type: {type}")
        return data, metadata
        
if __name__ == "__main__":
    node = RerunFakeDataPublisher(data_types=os.getenv("PUBLISH_TYPE").split(","))
    node.run()
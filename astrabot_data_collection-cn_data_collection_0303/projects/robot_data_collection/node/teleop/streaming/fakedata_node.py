from dora import Node
import numpy as np
import pyarrow as pa
import random
import string
import os
import json
import time
import pandas as pd
from robot_common.utils.dora import DoraImageCodec, RGB8

STEREO_COLOR = os.getenv("STEREO_COLOR", "red_blue")


class FakeDataPublisher:
    def __init__(self, data_types: list[str]):
        self.data_types = data_types
        self.audio_file = None
        self.audio_info = None
        self._temp_wav_file = None
        self.start_time = time.time()  # 添加开始时间
        self.flag_state = True  # 添加flag状态
        if "evt1" in self.data_types:
            self.evt1_index = 0
            self.evt1_data = pd.read_parquet(
                os.path.join(os.path.dirname(__file__), "evt1_state.parquet")
            )["observation.state"].values
            self.evt1_forward = True  # 添加方向标志

    def _cleanup(self):
        if self.audio_file:
            self.audio_file.close()
        if self._temp_wav_file and os.path.exists(self._temp_wav_file):
            try:
                os.remove(self._temp_wav_file)
            except Exception:
                pass

    def run(self):
        self.node = Node()
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "tick":
                    for data_type in self.data_types:
                        data_type = data_type.strip()
                        fake_data, metadata = self.generate_fake_data(data_type)
                        self.node.send_output(
                            f"fake_{data_type}", pa.array(fake_data), metadata=metadata
                        )
                elif event["id"] == "stop":
                    print("[RerunFakeDataPublisher] Exit node.")
                    break

    def generate_fake_data(self, type: str):
        if type == "data":
            data = np.random.randn(7)
            metadata = {"shape": [7, 1]}
        elif type == "img":
            rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            data, metadata = DoraImageCodec.encode_array(
                rgb, RGB8(), src_color_format="rgb"
            )
        elif type == "log":
            data = ["Hello"]
            # data = [
            #     "".join(random.choices(string.ascii_letters + string.digits, k=100))
            # ]
            metadata = {}
        elif type == "flag":
            # 翻转flag状态
            self.flag_state = not self.flag_state
            data = [self.flag_state]
            metadata = {}
        elif type == "tf":
            data = np.random.randn(7)
            metadata = {"shape": [1, 7]}
        elif type == "urdf":
            data = np.random.randn(7)
            metadata = {}
        elif type == "datachannel":
            sample_dict = {
                "name": "robot_" + "".join(random.choices(string.ascii_letters, k=3)),
                "joints": list(np.random.uniform(-1, 1, 7)),
            }
            data = [json.dumps(sample_dict)]
            metadata = {"type": "json"}

        elif type == "stereo_left":
            t = (time.time() - self.start_time) % 4  # 4秒一个循环
            if t <= 2:
                intensity = t / 2  # 0-2秒：从黑到红
            else:
                intensity = 2 - (t - 2) / 2  # 2-4秒：从红到黑
            image = np.zeros((480, 640, 3), dtype=np.uint8)
            if STEREO_COLOR == "red_blue":
                image[:, :, 0] = np.uint8(255 * intensity)  # 红色通道
            elif STEREO_COLOR == "green_yellow":
                image[:, :, 1] = np.uint8(255 * intensity)  # 绿色通道
            elif STEREO_COLOR == "cyan_magenta":
                image[:, :, 1] = np.uint8(255 * intensity)  # 青色通道 (绿色)
                image[:, :, 2] = np.uint8(255 * intensity)  # 青色通道 (蓝色)
            elif STEREO_COLOR == "orange_purple":
                image[:, :, 0] = np.uint8(255 * intensity)  # 橙色通道 (红色)
                image[:, :, 1] = np.uint8(128 * intensity)  # 橙色通道 (绿色，一半强度)
            elif STEREO_COLOR == "pink_teal":
                image[:, :, 0] = np.uint8(255 * intensity)  # 粉色通道 (红色)
                image[:, :, 2] = np.uint8(128 * intensity)  # 粉色通道 (蓝色，一半强度)
            data, metadata = DoraImageCodec.encode_array(
                image, RGB8(), src_color_format="rgb"
            )

        elif type == "stereo_right":
            t = (time.time() - self.start_time) % 4  # 4秒一个循环
            if t <= 2:
                intensity = t / 2  # 0-2秒：从黑到蓝
            else:
                intensity = 2 - (t - 2) / 2  # 2-4秒：从蓝到黑
            image = np.zeros((480, 640, 3), dtype=np.uint8)
            if STEREO_COLOR == "red_blue":
                image[:, :, 2] = np.uint8(255 * intensity)  # 蓝色通道
            elif STEREO_COLOR == "green_yellow":
                image[:, :, 0] = np.uint8(255 * intensity)  # 黄色通道 (红色)
                image[:, :, 1] = np.uint8(255 * intensity)  # 黄色通道 (绿色)
            elif STEREO_COLOR == "cyan_magenta":
                image[:, :, 0] = np.uint8(255 * intensity)  # 洋红色通道 (红色)
                image[:, :, 2] = np.uint8(255 * intensity)  # 洋红色通道 (蓝色)
            elif STEREO_COLOR == "orange_purple":
                image[:, :, 1] = np.uint8(128 * intensity)  # 紫色通道 (绿色，一半强度)
                image[:, :, 2] = np.uint8(255 * intensity)  # 紫色通道 (蓝色)
            elif STEREO_COLOR == "pink_teal":
                image[:, :, 1] = np.uint8(255 * intensity)  # 青色通道 (绿色)
                image[:, :, 2] = np.uint8(255 * intensity)  # 青色通道 (蓝色)
            data, metadata = DoraImageCodec.encode_array(
                image, RGB8(), src_color_format="rgb"
            )

        elif type == "audio_file":
            # 每次读取20ms的数据
            chunk_size = int(self.audio_info["sample_rate"] * 0.02)
            audio_data = self.audio_file.read(chunk_size)

            # 如果读到文件末尾，重新开始
            if len(audio_data) < chunk_size:
                self.audio_file.seek(0)
                audio_data = self.audio_file.read(chunk_size)

            # 转换为int16格式
            audio_data = (audio_data * 32767).astype(np.int16)

            metadata = {
                "sample_rate": self.audio_info["sample_rate"],
                "channels": self.audio_info["channels"],
                "shape": [len(audio_data)],
                "dtype": "int16",
            }
            return audio_data, metadata

        elif type == "audio":
            SAMPLE_RATE = 48000
            CHANNELS = 1
            DURATION = 0.02
            current_time = time.time()
            t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION), endpoint=False)
            base_freq = 440 + 20 * np.sin(current_time * 0.5)
            frequencies = [
                base_freq,
                base_freq * (1 + 0.1 * np.sin(current_time * 2)),
                base_freq * 1.5 * (1 + 0.05 * np.sin(current_time * 3)),
            ]
            audio_data = np.zeros_like(t)
            for i, freq in enumerate(frequencies):
                amplitude = 0.3 * (1 + 0.2 * np.sin(current_time * (i + 1)))
                phase = current_time * (i + 1)
                audio_data += amplitude * np.sin(2 * np.pi * freq * t + phase)

            envelope = np.ones_like(t)
            attack_samples = int(0.002 * SAMPLE_RATE)
            decay_samples = int(0.002 * SAMPLE_RATE)
            envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
            envelope[-decay_samples:] = np.linspace(1, 0, decay_samples)

            audio_data = audio_data * envelope

            audio_data = audio_data / (np.max(np.abs(audio_data)) + 1e-6)  #
            audio_data = (audio_data * 32767 * 0.8).astype(np.int16)

            data = audio_data
            metadata = {
                "sample_rate": SAMPLE_RATE,
                "channels": CHANNELS,
                "shape": [len(audio_data)],
                "dtype": "int16",
            }
        elif type == "depth":
            pure_depth = np.random.randint(0, 255, (480, 640, 1), dtype=np.uint8)

            # Add 100 to each element and clamp the values between 0 and 255
            pure_depth = np.clip(pure_depth.astype(np.int16) - 50, 0, 255).astype(
                np.uint8
            )
            data = pure_depth.flatten()
            metadata = {"shape": [480, 640, 1]}

        elif type == "mask":
            pure_mask = np.random.randint(0, 255, (480, 640, 1), dtype=np.uint8)
            pure_mask = np.clip(pure_mask.astype(np.int16) + 50, 0, 255).astype(
                np.uint8
            )
            data = pure_mask.flatten()
            metadata = {"shape": [480, 640]}
        elif type == "evt1":
            if self.evt1_data is None:
                raise ValueError("EVT1 data not initialized")

            data = self.evt1_data[self.evt1_index]

            # 根据当前方向更新索引
            if self.evt1_forward:
                self.evt1_index += 1
                # 到达末尾时切换方向
                if self.evt1_index >= len(self.evt1_data):
                    self.evt1_forward = False
                    self.evt1_index = (
                        len(self.evt1_data) - 2
                    )  # 避免重复发送最后一个数据
            else:
                self.evt1_index -= 1
                # 到达开头时切换方向
                if self.evt1_index < 0:
                    self.evt1_forward = True
                    self.evt1_index = 1  # 避免重复发送第一个数据

            metadata = {"shape": [1, 16]}
            return data, metadata
        elif type == "3darray":
            data = np.arange(640 * 480 * 3).reshape(640, 480, 3)
            data, metadata = DoraImageCodec.encode_array(
                data, RGB8(), src_color_format="rgb"
            )
        elif type == "dict":
            data = [{"a": 1, "b": 2}]
            metadata = {"type": "json"}
        elif type == "large_dict":
            # data = [{"a": np.random.randn(500)}]
            data = [
                {
                    "observation_states_joint_angle_left": np.array(
                        [
                            1.579523,
                            0.994838,
                            -1.713913,
                            0.923279,
                            -0.038397,
                            0.60912,
                            1.408481,
                        ]
                    ),
                    "observation_states_joint_angle_right": np.array(
                        [
                            1.384046,
                            -1.047198,
                            -1.347394,
                            0.823795,
                            -0.047124,
                            0.621337,
                            -1.485275,
                        ]
                    ),
                    "observation_states_ee_pose_left": np.array(
                        [
                            467.14902,
                            34.198074,
                            362.86908,
                            -2.905488,
                            -1.087701,
                            -1.484555,
                        ]
                    ),
                    "observation_states_ee_pose_right": np.array(
                        [433.6492, -59.326984, 375.3034, 2.643021, -0.990233, 1.72749]
                    ),
                    "observation_states_gripper_position_left": np.array(
                        [839.0], dtype=np.float32
                    ),
                    "observation_states_gripper_position_right": np.array(
                        [840.0], dtype=np.float32
                    ),
                    "action_left": np.array(
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32
                    ),
                    "action_right": np.array(
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32
                    ),
                }
            ]
            metadata = {"type": "json"}
        else:
            raise ValueError(f"Invalid data type: {type}")
        return data, metadata


if __name__ == "__main__":
    node = FakeDataPublisher(data_types=os.getenv("PUBLISH_TYPE").split(","))
    node.run()

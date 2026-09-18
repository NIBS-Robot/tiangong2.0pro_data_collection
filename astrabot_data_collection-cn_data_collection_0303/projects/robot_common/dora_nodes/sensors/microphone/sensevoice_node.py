"""
Author: jinhong.yu yjh849625800@gmail.com
Date: 2025-04-15 17:35:18
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-04-24 18:32:27
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/microphone/sensevoice_node.py
Description:
"""

from dora import Node
import numpy as np
import os
from scipy import signal
import logging
from sensevoice.onnx.sense_voice_ort_session import SenseVoiceInferenceSession
from sensevoice.utils.frontend import WavFrontend
from sensevoice.utils.fsmn_vad import FSMNVad
import pyarrow as pa

# import json
# import wave
from huggingface_hub import snapshot_download


class SenseVoiceWrapper:
    LANGUAGE_INDEX_MAP = {
        "auto": 0,
        "zh": 3,
        "en": 4,
        # "yue": 7,
        # "ja": 11,
        # "ko": 12,
        "nospeech": 13,
    }
    DOWNLOAD_MODEL_PATH = os.path.join(os.path.dirname(__file__), ".cache")

    def __init__(
        self, language: str = "auto", device: str = "cpu", num_threads: int = 4
    ):
        """
        Initialize the SenseVoiceWrapper.

        Args:
            language (str): The language to use for the SenseVoice model.
            device (str): The device to use for the SenseVoice model.
            num_threads (int): The number of threads to use for the SenseVoice model.
        """
        self.target_sr = 16000
        if not os.path.exists(self.DOWNLOAD_MODEL_PATH):
            logging.info(
                "Downloading model from huggingface hub from https://huggingface.co/lovemefan/SenseVoice-onnx"
            )
            logging.info(
                "You can speed up with  `export HF_ENDPOINT=https://hf-mirror.com`"
            )
            snapshot_download(
                repo_id="lovemefan/SenseVoice-onnx", local_dir=self.DOWNLOAD_MODEL_PATH
            )
        self.front = WavFrontend(os.path.join(self.DOWNLOAD_MODEL_PATH, "am.mvn"))

        self.model = SenseVoiceInferenceSession(
            os.path.join(self.DOWNLOAD_MODEL_PATH, "embedding.npy"),
            os.path.join(self.DOWNLOAD_MODEL_PATH, "sense-voice-encoder.onnx"),
            os.path.join(
                self.DOWNLOAD_MODEL_PATH, "chn_jpn_yue_eng_ko_spectok.bpe.model"
            ),
            device,
            num_threads,
        )
        self.vad = FSMNVad(self.DOWNLOAD_MODEL_PATH)
        self.lang_index = self.LANGUAGE_INDEX_MAP[language]
        self.device = device
        self.num_threads = num_threads

    # def downsample_audio(self, audio_data: np.ndarray, input_sampling_rate: int) -> np.ndarray:
    #     resampling_factor = self.target_sr / input_sampling_rate
    #     resampled_length = int(audio_data.shape[0] * resampling_factor)
    #     frame_resampled = signal.resample(audio_data, resampled_length)
    #     return frame_resampled

    def process_audio_chunk(self, audio_data: np.ndarray) -> str | None:
        try:
            audio_feats = self.front.get_features(audio_data)
            asr_result = self.model(
                audio_feats[None, ...], language=self.lang_index, use_itn=False
            )
            return asr_result
        except Exception as e:
            logging.error(f"Error processing audio: {e}")
            return None

    def parse_sensevoice_result(self, result: str) -> dict:
        parts = result.split(">")
        tags = [p.strip("<|") for p in parts[:-1]]
        return {
            "language": tags[0],
            "emotion": tags[1],
            "type": tags[2],
            "itn": tags[3],
            "text": parts[-1],
        }

    def run(self, audio_data: np.ndarray) -> str | None:
        result = self.process_audio_chunk(audio_data)
        if result:
            return self.parse_sensevoice_result(result)
        return None


def main():
    # downsampling config
    original_sr = float(os.getenv("INPUT_SAMPLING_RATE", 48000))
    language = os.getenv("LANGUAGE_CHOICE", "auto")
    device = -1 if os.getenv("ASR_DEVICE") == "cpu" else int(os.getenv("ASR_DEVICE"))
    num_threads = int(os.getenv("NUM_THREADS", 4))

    target_sr = 16000
    resampling_factor = target_sr / original_sr

    sensevoice_wrapper = SenseVoiceWrapper(
        language=language, device=device, num_threads=num_threads
    )

    node = Node()
    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "mic_data":
                print(f"Received mic data: {event['value']}")
                frame = event["value"].to_numpy()
                # frame = frame.reshape(event["metadata"]["shape"]).flatten()  # (sample_rate * time, 1)
                print(f"Audio Frame shape: {frame.shape}")

                # resampling from 48kHz to 16kHz
                resampled_length = int(frame.shape[0] * resampling_factor)
                frame_resampled = signal.resample(frame, resampled_length)
                result = sensevoice_wrapper.run(frame_resampled)
                if result:
                    print(f"Parsed result: {result}")
                    result["text"] = result["text"].strip()
                    print(f"Transcript text: {result['text']}")
                    node.send_output("transcript_text", pa.array([result["text"]]))

            elif event["id"] == "stop":
                print("[Mic Transcript] Received stop signal")
                break


if __name__ == "__main__":
    main()

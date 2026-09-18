"""
Author: jinhong.yu yjh849625800@gmail.com
Date: 2025-03-05 12:04:50
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-04-23 12:50:53
FilePath: /code/projects/robot_learning/robot_learning/data_collection_dora/node/teleop/streaming/readers_nodes/sensevoice_node.py
Description:
"""

from dora import Node
import numpy as np
import time
import os
from scipy import signal
import logging
from sensevoice.onnx.sense_voice_ort_session import SenseVoiceInferenceSession
from sensevoice.utils.frontend import WavFrontend
from sensevoice.utils.fsmn_vad import FSMNVad
import pyarrow as pa
import json
from collections import deque

from huggingface_hub import snapshot_download

node = Node()


last_process_time = time.time()

# downsampling config
original_sr = 48000  # webRTC OUTPUT SAMPLING RATE
target_sr = 16000  # SenseVoice INPUT SAMPLING RATE
resampling_factor = target_sr / original_sr

languages_choices = {
    "auto": 0,
    "zh": 3,
    "en": 4,
    # "yue": 7,
    # "ja": 11,
    # "ko": 12,
    "nospeech": 13,
}

language = os.getenv("LANGUAGE_CHOICE", "en")
device = -1 if os.getenv("ASR_DEVICE") == "cpu" else int(os.getenv("ASR_DEVICE"))
num_threads = int(os.getenv("NUM_THREADS", 4))
window_size = int(os.getenv("WINDOW_SIZE", 1))  # 5s transcript window
overlap_size = int(os.getenv("OVERLAP_SIZE", 1))  # 1s overlap
record_last_snippet = (
    False if os.getenv("RECORD_LAST_SNIPPET", False) == "False" else True
)

# download model
download_model_path = os.path.join(os.path.dirname(__file__), "downloads")
if not os.path.exists(download_model_path):
    logging.info(
        "Downloading model from huggingface hub from https://huggingface.co/lovemefan/SenseVoice-onnx"
    )
    logging.info("You can speed up with  `export HF_ENDPOINT=https://hf-mirror.com`")
    snapshot_download(
        repo_id="lovemefan/SenseVoice-onnx", local_dir=download_model_path
    )
front = WavFrontend(os.path.join(download_model_path, "am.mvn"))
model = SenseVoiceInferenceSession(
    os.path.join(download_model_path, "embedding.npy"),
    os.path.join(download_model_path, "sense-voice-encoder.onnx"),
    os.path.join(download_model_path, "chn_jpn_yue_eng_ko_spectok.bpe.model"),
    device,
    num_threads,
)
vad = FSMNVad(download_model_path)


def process_audio_chunk(audio_data):
    try:
        audio_feats = front.get_features(audio_data)
        asr_result = model(
            audio_feats[None, ...], language=languages_choices[language], use_itn=False
        )
        return asr_result
    except Exception as e:
        logging.error(f"Error processing audio: {e}")
        return None


def parse_sensevoice_result(result: str) -> dict:
    parts = result.split(">")
    tags = [p.strip("<|") for p in parts[:-1]]
    return {
        "language": tags[0],
        "emotion": tags[1],
        "type": tags[2],
        "itn": tags[3],
        "text": parts[-1],
    }


previous_listening_State = False
listening_audio_track = False
# recognizing_audio_track = True
pcm_data = []
streaming_pcm_data = deque(
    maxlen=3 * 20
)  # maintain 3 seconds of audio data, each frame is 20ms in 16kHz


def send_audio_text(pcm_data: list, dora_topic: str, recording: bool):
    if len(pcm_data) >= window_size * 20 and not listening_audio_track:
        print("Processing audio chunk")
        audio_chunk = np.concatenate(pcm_data, axis=0).flatten()
        result = process_audio_chunk(audio_chunk)
        print(f"min max of audio chunk: {np.min(audio_chunk)}, {np.max(audio_chunk)}")
        if result:
            parsed_result = parse_sensevoice_result(result)
            print(f"Parsed result: {parsed_result}")
            node.send_output(dora_topic, pa.array([json.dumps(parsed_result)]))
        # save this audio chunk if needed
        # if recording:
        #     try:
        #         save_dir = os.path.abspath(f"{dora_topic}_wav")
        #         if not os.path.exists(save_dir):
        #             os.makedirs(save_dir)
        #         filename = os.path.join(save_dir, f"{time.strftime('%Y%m%d_%H%M%S')}.wav")
        #         with wave.open(filename, 'wb') as wf:
        #             wf.setnchannels(1)
        #             wf.setsampwidth(2)
        #             wf.setframerate(16000)
        #             wf.writeframes(audio_chunk.tobytes())
        #         print(f"Last snippet wav now recorded: {filename}")
        #     except Exception as e:
        #         logging.error(f"Failed to save audio file: {e}")


for event in node:
    if event["type"] == "INPUT":
        if event["id"] == "mic_data":
            # take 48000 Hz stereoaudio data, each frame is 20ms (1920 samples)
            frame = event["value"].to_numpy()
            # stereo to mono
            frame = frame.reshape(event["metadata"]["shape"])  # (1, 1920)
            frame_stereo = frame.reshape(1, -1, 2)  # (1, 960, 2)
            frame_mono = np.mean(frame_stereo, axis=2)  # (1, 960)

            # resampling from 48kHz to 16kHz
            resampled_length = int(frame_mono.shape[1] * resampling_factor)
            frame_resampled = signal.resample(frame_mono[0], resampled_length)
            frame_resampled = frame_resampled.reshape(1, -1)

            # update streaming pcm data;
            streaming_pcm_data.append(frame_resampled)

            # update pcm data for specific listening trigger;
            if listening_audio_track:
                if not previous_listening_State:
                    print("Start listening...")
                pcm_data.append(frame_resampled)
                previous_listening_State = True
            else:
                if previous_listening_State:
                    print("Stop listening...")
                previous_listening_State = False

        elif event["id"] == "listening":
            listening_audio_track = not listening_audio_track
            send_audio_text(
                pcm_data=pcm_data,
                dora_topic="transcript_text",
                recording=record_last_snippet,
            )
            pcm_data = []
            print(f"Listening audio track: {listening_audio_track}")

        elif event["id"] == "streaming_tick":
            if len(streaming_pcm_data) > 0 and not listening_audio_track:
                send_audio_text(
                    pcm_data=list(streaming_pcm_data),
                    dora_topic="streaming_text",
                    recording=record_last_snippet,
                )

        elif event["id"] == "stop":
            print("[Mic Transcript] Received stop signal")
            break

"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-04-23 10:34:16
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-05-07 12:44:53
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/microphone/mic_usb_node.py
Description: Audio recording class with thread-based control
"""

import dora
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import queue

# import pynput
# from pynput import keyboard
# from pynput.keyboard import Key, Events
import pyarrow as pa
import os


class AudioRecorder:
    def __init__(self, sample_rate=44100, channels=1):
        """
        Initialize the AudioRecorder.

        Args:
            sample_rate (int): Sampling rate in Hz
            channels (int): Number of audio channels (1 for mono, 2 for stereo)
        """
        self.sample_rate = sample_rate
        self.channels = channels
        # self.mono = mono
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.stream = None
        self.last_recorded_chunk = None
        # self.recording_thread = None

    def audio_callback(self, indata, frames, time, status):
        """Callback function for the audio stream"""
        if status:
            print(f"Status: {status}")
        if self.is_recording:
            self.audio_queue.put(indata.copy())

    def start(self):
        """Start recording in a new thread"""
        if self.is_recording:
            print("Already recording!")
            return
        # clear the queue
        self.audio_queue = queue.Queue()
        self.is_recording = True
        self.stream = sd.InputStream(
            callback=self.audio_callback,
            channels=self.channels,
            samplerate=self.sample_rate,
            dtype=np.float32,
        )
        self.stream.start()
        print("Recording started...")

    def stop_recording(self, output_file: str | None = None) -> np.ndarray | None:
        """
        Stop recording and save to WAV file

        Args:
            output_file (str): Path to save the WAV file

        Returns:
            numpy.ndarray: The recorded audio data
        """
        print("Sending output!")
        if not self.is_recording:
            print("Not recording!")
            return None

        self.is_recording = False

        # Stop the stream
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        # Combine all audio chunks
        audio_chunks = []
        while not self.audio_queue.empty():
            audio_chunks.append(self.audio_queue.get())

        if len(audio_chunks) > 0:
            # Combine all chunks
            recording_data = np.concatenate(audio_chunks)
            if output_file:
                # Convert to 16-bit PCM
                wav_data = np.int16(recording_data * 32767)

                # Save as WAV file
                write(output_file, self.sample_rate, wav_data)
                print(f"Recording saved to {output_file}")
            self.last_recorded_chunk = recording_data
            return recording_data
        else:
            print("No audio was recorded.")
            return None

    def save(self, output_file: str) -> np.ndarray | None:
        wav_data = np.int16(self.last_recorded_chunk * 32767)
        # Save as WAV file
        write(output_file, self.sample_rate, wav_data)
        print(f"Recording saved to {output_file}")

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


if __name__ == "__main__":
    sample_rate = int(os.getenv("SAMPLE_RATE", 48000))
    output_wav_file = os.getenv("OUTPUT", None)
    output_wav_file = str(output_wav_file) if output_wav_file is not None else None
    print(f"Audio Recorder Sample Rate: {sample_rate}")
    recorder = AudioRecorder(sample_rate=sample_rate)
    node = dora.Node()
    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "toggle_recording":
                if recorder.is_recording:
                    result = recorder.stop_recording(
                        output_file=output_wav_file
                    ).flatten()
                    print("Recording stopped.")
                    node.send_output("audio_data", pa.array(result))
                else:
                    recorder.start()
                    print("Recording started")
            elif event["id"] == "stop":
                break
    recorder.close()

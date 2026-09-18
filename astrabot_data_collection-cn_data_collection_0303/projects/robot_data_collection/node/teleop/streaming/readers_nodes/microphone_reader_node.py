'''
Author: yu-jinh yjh849625800@gmail.com
Date: 2025-02-16 08:42:46
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-03-16 20:17:40
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/teleop/streaming/readers_nodes/microphone_reader_node.py
Description: Real-time speech recognition using Whisper model
'''
from dora import Node
import numpy as np
import wave
import time

# from audio_player import AudioPlayer
# import whisper


# Initialize Whisper model
# model = whisper.load_model("base")  # You can choose "tiny", "base", "small", "medium", or "large"

node = Node()
# audio_player = AudioPlayer()    
# audio_player.start()
pcm_data = []
last_process_time = time.time()

# def process_audio(audio_data):
#     # Convert audio data to the format expected by Whisper
#     audio_float32 = audio_data.astype(np.float32) / 32768.0  # Normalize to [-1, 1]
    
#     # Transcribe the audio
#     result = model.transcribe(audio_float32)
#     return result["text"]

for event in node:
    if event["type"] == "INPUT":
        if event["id"] == "mic_data":
            frame = event["value"].to_numpy()
            frame = frame.reshape(event["metadata"]["shape"])
            print("audio_frame arrived", time.time())
            print(np.max(frame), np.min(frame))
            print("audio_frame arrived", time.time())
            print(np.max(frame), np.min(frame))
            pcm_data.append(frame)

            #  
            if len(pcm_data) >= 10 * 50: 
                pcm_array = np.concatenate(pcm_data, axis=0)
                with wave.open("received_audio.wav", 'wb') as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)  # int16 = 2 bytes
                    wf.setframerate(48000)
                    wf.writeframes(pcm_array.tobytes())
                print("wav now recoding...")
            # current_time = time.time()
            # if current_time - last_process_time >= 2.0:  # Process every 2 seconds
            #     if len(pcm_data) > 0:
            #         pcm_array = np.concatenate(pcm_data, axis=0)
                    
            #         # Process audio with Whisper
            #         text = process_audio(pcm_array)
            #         print(f"Recognized text: {text}")
                    
            #         pcm_data = []  # Clear the buffer
            #         last_process_time = current_time

            # audio_player.push_audio_frame(frame)

        if event["id"] == "stop":
            print("[Microphone] Received stop signal")
            break

# audio_player.stop()


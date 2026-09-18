from dora import Node
import os
import time
import numpy as np
# import asyncio
from multiprocessing import Process, Queue, Event
# from robot_data_collection.node.teleop.streaming.webrtc_server import WebRTCServer
from webrtc_server_new import WebRTCServer
import json
import pyarrow as pa
# import threading
# Dora节点设置
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8080"))
# IMAGE_WIDTH = int(os.getenv("IMAGE_WIDTH", "640"))
# IMAGE_HEIGHT = int(os.getenv("IMAGE_HEIGHT", "480"))
CHANNELS = [ch.strip() for ch in os.getenv("CHANNELS").split(",")]

node = Node()

shared = {
    "video": Queue(maxsize=5),
    "depth": Queue(maxsize=5),
    "mask": Queue(maxsize=5),
    "audio": Queue(maxsize=5),
    "datachannel": Queue(maxsize=5),
    "asr_voice_text": Queue(maxsize=5),
    "datachannel_received": Queue(maxsize=5),
    "mic_received": Queue(maxsize=5),
    "stop": Event(),
    "stereo_left_image": Queue(maxsize=5),
    "stereo_right_image": Queue(maxsize=5),
}
class AstrabotState:
    def __init__(self):
        self.joint_angle_l = None
        self.joint_angle_r = None
        self.gripper_l = None
        self.gripper_r = None
        
    def get_state_dict(self):
        joints = np.concatenate([self.joint_angle_l, self.gripper_l, self.joint_angle_r, self.gripper_r]).tolist()
        return {"joints": joints}
astrabot_state = AstrabotState()


# a frame for image depth and audio, which will be sent to the client together
datachannel_frame = {
    "depth": None,
}
print(f"channels: {CHANNELS}")
server = WebRTCServer(host=HOST, port=PORT, channels=CHANNELS, shared=shared)

server_process = Process(target=server.run, daemon=True)
server_process.start()

time.sleep(2)
print("[WebRTC] Server task created and running")

try:
    for event in node:
        if event["type"] == "INPUT":
            # receiving data from datasources topics
            if event["id"] == "image":
                image = event["value"].to_numpy()
                # metadata = {"shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3)}
                shape = event["metadata"]["shape"]
                image = image.reshape(shape)
                shared["video"].put(image)
            elif event["id"] == "depth":
                #TODO: process the depth to RGB and fliter the abnormal value before sending to client
                depth = event["value"].to_numpy()
                # metadata = {"shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 1)}
                shape = event["metadata"]["shape"]
                depth = (depth / (depth.max() - depth.min()) * 255).astype(np.uint8)
                depth = depth.reshape(shape)
                shared["depth"].put(depth)
            elif event["id"] == "audio":
                audio = event["value"].to_numpy().flatten()
                shared["audio"].put(audio)
            elif event["id"] == "datachannel":
                json_data = json.dumps({"joints": event["value"].to_numpy().tolist()})
                # print(f"Sending data: {json_data}")
                shared["datachannel"].put(json_data)
            elif event["id"] == "asr_voice_text":
                voice_text = event["value"]
                shared["asr_voice_text"].put(voice_text)
            # stereo camera left and right image
            elif event["id"] == "stereo_left_image":
                image = event["value"].to_numpy()
                shape = event["metadata"]["shape"]
                # print(f"stereo_left_image shape: {shape}")
                image = image.reshape(shape)
                shared["stereo_left_image"].put(image)
            elif event["id"] == "stereo_right_image":
                image = event["value"].to_numpy()
                shape = event["metadata"]["shape"]
                # print(f"stereo_right_image shape: {shape}")
                image = image.reshape(shape)
                shared["stereo_right_image"].put(image)
                
            # states from astrabot node:
            elif event["id"] == "joint_angle_l":
                astrabot_state.joint_angle_l = event["value"].to_numpy().flatten()
            elif event["id"] == "joint_angle_r":
                astrabot_state.joint_angle_r = event["value"].to_numpy().flatten()
            elif event["id"] == "gripper_l":
                astrabot_state.gripper_l = event["value"].to_numpy().flatten()
            elif event["id"] == "gripper_r":
                astrabot_state.gripper_r = event["value"].to_numpy().flatten()
            elif event["id"] == "tick_astrabot_state":
                shared["datachannel"].put(json.dumps(astrabot_state.get_state_dict()))
                
            
            # sending data to topics
            elif event["id"] == "tick":
                # sending intersection of ray and video canvas to topic "uv_data"
                if not shared["datachannel_received"].empty():
                    uv_data = shared["datachannel_received"].get_nowait()
                    if uv_data is not None:
                        print(f"received uv_data: {uv_data}")
                        node.send_output("uv_data", pa.array([uv_data]))

                # sending microphone data to topic "mic_data" if updated
                if not shared["mic_received"].empty():
                    mic_data = shared["mic_received"].get_nowait()
                    if mic_data is not None:
                        audio_frame = mic_data["frame"]
                        shape = mic_data["shape"]
                        node.send_output("mic_data", pa.array(audio_frame), metadata={"shape": shape})
                        # print(f"Sending audio frame at time: {time.time()}")

            # stop the server       
            elif event["id"] == "stop":
                print("[WebRTC] Received stop signal")
                shared["stop"].set()
                # Give some time for the server to clean up
                time.sleep(1)
                # Force terminate if process hasn't exited
                if server_process.is_alive():
                    print("[WebRTC] Force terminating server process")
                    server_process.terminate()
                    server_process.join(timeout=5)  # Wait up to 5 seconds for termination
                    
                    if server_process.is_alive():
                        print("[WebRTC] Process still alive, forcing kill")
                        server_process.kill()  # More aggressive termination
                        server_process.join()  # Wait for kill to complete
                        
                print("[WebRTC] Server process terminated")
                break
finally:
    try:
        # Ensure cleanup happens even if there's an error
        if server_process.is_alive():
            server_process.terminate()
            server_process.join(timeout=1)
            if server_process.is_alive():
                server_process.kill()
                server_process.join(timeout=1)
    except KeyboardInterrupt:
        if server_process.is_alive():
            server_process.kill()
            server_process.join(timeout=1)
    except Exception as e:
        print(f"Error during cleanup: {e}")
        if server_process.is_alive():
            server_process.kill()
            server_process.join(timeout=1)

print("[WebRTC] Cleanup complete")
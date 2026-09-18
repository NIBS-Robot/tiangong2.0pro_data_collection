from dora import Node
import os
import time
import numpy as np
import asyncio
from multiprocessing import Process, Queue, Event
from robot_data_collection.node.teleop.streaming.webrtc_server import WebRTCServer
# from robot_common.dora_nodes.node_struct.dora_node import DoraNode
from robot_common.constants import LIB_DIR
# from robot_data_collection.node.teleop.streaming.webrtc_server import WebRTCServer
# from webrtc_server import WebRTCServer
import json
import pyarrow as pa

class AstrabotState:
    def __init__(self):
        self.joint_angle_l = None
        self.joint_angle_r = None
        self.gripper_l = None
        self.gripper_r = None
        
    def get_state_dict(self):
        joints = np.concatenate([self.joint_angle_l, self.gripper_l, self.joint_angle_r, self.gripper_r]).tolist()
        return {"joints": joints}
class WebRTCServerNode():
    def __init__(self, server, shared):
        self.node = Node()
        self.shared = shared
        self.server = server
        self.astrabot_state = AstrabotState()
    
    def run(self):
        server_process = Process(target=self.run_webrtc_server, args=(self.server,), daemon=True)
        server_process.start() 
        time.sleep(2) 
        try:
            for event in self.node:
                if event["type"] == "INPUT":
                    # receiving data from datasources topics
                    if event["id"] == "image":
                        image = event["value"].to_numpy()
                        # metadata = {"shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3)}
                        shape = event["metadata"]["shape"]
                        image = image.reshape(shape)
                        self.shared["video"].put(image)
                    elif event["id"] == "depth":
                        #TODO: process the depth to RGB and fliter the abnormal value before sending to client
                        depth = event["value"].to_numpy()
                        # metadata = {"shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 1)}
                        shape = event["metadata"]["shape"]
                        depth = (depth / (depth.max() - depth.min()) * 255).astype(np.uint8)
                        depth = depth.reshape(shape)
                        self.shared["depth"].put(depth)
                    elif event["id"] == "audio":
                        audio = event["value"].to_numpy().flatten()
                        self.shared["audio"].put(audio)
                    elif event["id"] == "datachannel":
                        json_data = json.dumps({"joints": event["value"].to_numpy().tolist()})
                        # print(f"Sending data: {json_data}")
                        self.shared["datachannel"].put(json_data)
                    elif event["id"] == "asr_voice_text":
                        json_data = str(event["value"][0])
                        print(f"Received voice text: {json_data}")
                        self.shared["asr_voice_text"].put(json_data)
                        # node.send_output("asr_voice_text", pa.array([voice_text]))
                        
                    # stereo camera left and right image
                    elif event["id"] == "stereo_left_image":
                        image = event["value"].to_numpy()
                        shape = event["metadata"]["shape"]
                        # print(f"stereo_left_image shape: {shape}")
                        image = image.reshape(shape)
                        self.shared["stereo_left_image"].put(image)
                    elif event["id"] == "stereo_right_image":
                        image = event["value"].to_numpy()
                        shape = event["metadata"]["shape"]
                        # print(f"stereo_right_image shape: {shape}")
                        image = image.reshape(shape)
                        self.shared["stereo_right_image"].put(image)
                        
                    # states from astrabot node:
                    elif event["id"] == "joint_angle_l":
                        self.astrabot_state.joint_angle_l = event["value"].to_numpy().flatten()
                    elif event["id"] == "joint_angle_r":
                        self.astrabot_state.joint_angle_r = event["value"].to_numpy().flatten()
                    elif event["id"] == "gripper_l":
                        self.astrabot_state.gripper_l = event["value"].to_numpy().flatten()
                    elif event["id"] == "gripper_r":
                        self.astrabot_state.gripper_r = event["value"].to_numpy().flatten()
                    elif event["id"] == "tick_astrabot_state":
                        self.shared["datachannel"].put(json.dumps(self.astrabot_state.get_state_dict()))
                        
            
                    # sending data to topics
                    elif event["id"] == "tick":
                        # sending intersection of ray and video canvas to topic "uv_data"
                        try:
                            if not self.shared["datachannel_received"].empty():
                                uv_data = self.shared["datachannel_received"].get_nowait()
                                if uv_data is not None:
                                    print(f"received uv_data: {uv_data}")
                                    self.node.send_output("uv_data", pa.array([uv_data]))
                        except Exception:
                            # print(f"error getting uv_data: {e}")
                            pass

                        # sending microphone data to topic "mic_data" if updated
                        try:
                            mic_data = self.shared["mic_received"].get_nowait()
                            if mic_data is not None:
                                audio_frame = mic_data["frame"]
                                shape = mic_data["shape"]
                                self.node.send_output("mic_data", pa.array(audio_frame), metadata={"shape": shape})
                                # print(f"Sending audio frame at time: {time.time()}")
                        except Exception:
                            # print(f"error getting mic_data: {e}")
                            pass

                    # stop the server       
                    elif event["id"] == "stop":
                        print("[WebRTC] Received stop signal")
                        self.shared["stop"].set()
                        # Giv   e some time for the server to clean up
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

    def run_webrtc_server(self, server):
        try:
            asyncio.run(server.run())
        except Exception as e:
            print(f"[WebRTC] Server error: {e}")
        finally:
            print("[WebRTC] Server process exiting")

    @classmethod
    def get_yaml(cls):
        """
        generate dora node yaml config for comfyui
        :param project_path: str, the path of the project 
        :return: dict
        """

        return {
            "id": "webrtc_channel",
            "custom": {
                "source": f"{LIB_DIR}/data_collection_dora/node/teleop/streaming/webrtc.py",
                "inputs": {
                    "stereo_left_image": "zed/left_image",
                    "stereo_right_image": "zed/right_image",
                    # "image": "zed/left_image",
                    "stop": "keyboard/esc"
                },
                "outputs": [
                    "uv_data",
                    "mic_data",
                ],
                "envs": {
                    "HOST": "0.0.0.0",
                    "PORT": 50100,
                    "CHANNELS": "stereo"
                }
            }
        }

if __name__ == "__main__":
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8080"))
    CHANNELS = [ch.strip() for ch in os.getenv("CHANNELS").split(",")]
    shared = {
        # image
        "video": Queue(maxsize=10),
        "depth": Queue(maxsize=10),
        "mask": Queue(maxsize=10),
        "audio": Queue(maxsize=10),
        "stereo_left_image": Queue(maxsize=10),
        "stereo_right_image": Queue(maxsize=10),
        
        # datas
        "datachannel": Queue(maxsize=10),
        "asr_voice_text": Queue(maxsize=10),
        "datachannel_received": Queue(maxsize=10),
        "mic_received": Queue(maxsize=10),
        
        # signal
        "stop": Event(),

    }
    server = WebRTCServer(host=HOST, port=PORT, channels=CHANNELS, shared=shared)
    node = WebRTCServerNode(server, shared)
    node.run()

# HOST = os.getenv("HOST", "0.0.0.0")
# PORT = int(os.getenv("PORT", "8080"))
# CHANNELS = [ch.strip() for ch in os.getenv("CHANNELS").split(",")]

# node = Node()

# shared = {
#     # image
#     "frame": Queue(maxsize=10),
#     "depth": Queue(maxsize=10),
#     "mask": Queue(maxsize=10),
#     "audio": Queue(maxsize=10),
#     "stereo_left_image": Queue(maxsize=10),
#     "stereo_right_image": Queue(maxsize=10),
    
#     # datas
#     "datachannel": Queue(maxsize=10),
#     "asr_voice_text": Queue(maxsize=10),
#     "datachannel_received": Queue(maxsize=10),
#     "mic_received": Queue(maxsize=10),
    
#     # signal
#     "stop": Event(),

# }

# astrabot_state = AstrabotState()


# print(f"channels: {CHANNELS}")
# server = WebRTCServer(host=HOST, port=PORT, channels=CHANNELS, shared=shared)

# def run_webrtc_server(server):
#     print(f"[WebRTC] Starting WebRTC server on {HOST}:{PORT}")
#     try:
#         asyncio.run(server.run())
#     except Exception as e:
#         print(f"[WebRTC] Server error: {e}")
#     finally:
#         print("[WebRTC] Server process exiting")

# server_process = Process(target=run_webrtc_server, args=(server,), daemon=True)
# server_process.start()

# time.sleep(2)
# print("[WebRTC] Server task created and running")

# try:
#     for event in node:
#         if event["type"] == "INPUT":
#             # receiving data from datasources topics
#             if event["id"] == "image":
#                 image = event["value"].to_numpy()
#                 # metadata = {"shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3)}
#                 shape = event["metadata"]["shape"]
#                 image = image.reshape(shape)
#                 shared["frame"].put(image)
#             elif event["id"] == "depth":
#                 #TODO: process the depth to RGB and fliter the abnormal value before sending to client
#                 depth = event["value"].to_numpy()
#                 # metadata = {"shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 1)}
#                 shape = event["metadata"]["shape"]
#                 depth = (depth / (depth.max() - depth.min()) * 255).astype(np.uint8)
#                 depth = depth.reshape(shape)
#                 shared["depth"].put(depth)
#             elif event["id"] == "audio":
#                 audio = event["value"].to_numpy().flatten()
#                 shared["audio"].put(audio)
#             elif event["id"] == "datachannel":
#                 json_data = json.dumps({"joints": event["value"].to_numpy().tolist()})
#                 # print(f"Sending data: {json_data}")
#                 shared["datachannel"].put(json_data)
#             elif event["id"] == "asr_voice_text":
#                 json_data = str(event["value"][0])
#                 print(f"Received voice text: {json_data}")
#                 shared["asr_voice_text"].put(json_data)
#                 # node.send_output("asr_voice_text", pa.array([voice_text]))
                
#             # stereo camera left and right image
#             elif event["id"] == "stereo_left_image":
#                 image = event["value"].to_numpy()
#                 shape = event["metadata"]["shape"]
#                 # print(f"stereo_left_image shape: {shape}")
#                 image = image.reshape(shape)
#                 shared["stereo_left_image"].put(image)
#             elif event["id"] == "stereo_right_image":
#                 image = event["value"].to_numpy()
#                 shape = event["metadata"]["shape"]
#                 # print(f"stereo_right_image shape: {shape}")
#                 image = image.reshape(shape)
#                 shared["stereo_right_image"].put(image)
                
#             # states from astrabot node:
#             elif event["id"] == "joint_angle_l":
#                 astrabot_state.joint_angle_l = event["value"].to_numpy().flatten()
#             elif event["id"] == "joint_angle_r":
#                 astrabot_state.joint_angle_r = event["value"].to_numpy().flatten()
#             elif event["id"] == "gripper_l":
#                 astrabot_state.gripper_l = event["value"].to_numpy().flatten()
#             elif event["id"] == "gripper_r":
#                 astrabot_state.gripper_r = event["value"].to_numpy().flatten()
#             elif event["id"] == "tick_astrabot_state":
#                 shared["datachannel"].put(json.dumps(astrabot_state.get_state_dict()))
                
            
#             # sending data to topics
#             elif event["id"] == "tick":
#                 # sending intersection of ray and video canvas to topic "uv_data"
#                 try:
#                     if not shared["datachannel_received"].empty():
#                         uv_data = shared["datachannel_received"].get_nowait()
#                         if uv_data is not None:
#                             print(f"received uv_data: {uv_data}")
#                             node.send_output("uv_data", pa.array([uv_data]))
#                 except Exception as e:
#                     # print(f"error getting uv_data: {e}")
#                     pass

#                 # sending microphone data to topic "mic_data" if updated
#                 try:
#                     mic_data = shared["mic_received"].get_nowait()
#                     if mic_data is not None:
#                         audio_frame = mic_data["frame"]
#                         shape = mic_data["shape"]
#                         node.send_output("mic_data", pa.array(audio_frame), metadata={"shape": shape})
#                         # print(f"Sending audio frame at time: {time.time()}")
#                 except Exception as e:
#                     # print(f"error getting mic_data: {e}")
#                     pass

#             # stop the server       
#             elif event["id"] == "stop":
#                 print("[WebRTC] Received stop signal")
#                 shared["stop"].set()
#                 # Give some time for the server to clean up
#                 time.sleep(1)
#                 # Force terminate if process hasn't exited
#                 if server_process.is_alive():
#                     print("[WebRTC] Force terminating server process")
#                     server_process.terminate()
#                     server_process.join(timeout=5)  # Wait up to 5 seconds for termination
                    
#                     if server_process.is_alive():
#                         print("[WebRTC] Process still alive, forcing kill")
#                         server_process.kill()  # More aggressive termination
#                         server_process.join()  # Wait for kill to complete
                        
#                 print("[WebRTC] Server process terminated")
#                 break
# finally:
#     try:
#         # Ensure cleanup happens even if there's an error
#         if server_process.is_alive():
#             server_process.terminate()
#             server_process.join(timeout=1)
#             if server_process.is_alive():
#                 server_process.kill()
#                 server_process.join(timeout=1)
#     except KeyboardInterrupt:
#         if server_process.is_alive():
#             server_process.kill()
#             server_process.join(timeout=1)
#     except Exception as e:
#         print(f"Error during cleanup: {e}")
#         if server_process.is_alive():
#             server_process.kill()
#             server_process.join(timeout=1)

# print("[WebRTC] Cleanup complete")
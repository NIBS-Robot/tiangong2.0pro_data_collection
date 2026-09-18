"""
Author: jinhong.yu
Date: 2025-01-09 16:42:51
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-06-16 13:13:56
FilePath: /code/projects/robot_learning/robot_learning/data_collection_dora/node/teleop/teleop_livekit_node.py
Description:

"""

from dora import Node
from robot_data_collection.node.teleop.streaming.livekit_streaming.livekit_teleop_handler import (
    LivekitTeleopHandler,
)

# from robot_common.dora_nodes.node_struct.dora_node import DoraNode
# from robot_common.constants import LIB_DIR
import pyarrow as pa
from multiprocessing import Queue, Event
import threading
import os

# import asyncio
# import logging
# from signal import SIGINT, SIGTERM
# from livekit import api, rtc
# import cv2
# import dora
# import yaml
import requests
import queue


LIVEKIT_SERVER_IP = os.getenv("LIVEKIT_SERVER_IP", None)
LIVEKIT_SERVER_PORT = os.getenv("LIVEKIT_SERVER_PORT", 7880)
LIVEKIT_TOKEN_PORT = os.getenv("LIVEKIT_TOKEN_PORT", 5000)
LIVEKIT_ROOM_NAME = os.getenv("LIVEKIT_ROOM_NAME", None)
LIVEKIT_IDENTITY = os.getenv("LIVEKIT_IDENTITY", None)


class TeleopAllInOneNode:
    def __init__(self) -> None:
        self.node = Node()

        self.frame_queue = Queue(maxsize=2)
        self.stop_event = Event()
        token = self.get_livekit_token()
        self.teleop_receiver = LivekitTeleopHandler(
            room_name=LIVEKIT_ROOM_NAME,
            identity=LIVEKIT_IDENTITY,
            server=f"ws://{LIVEKIT_SERVER_IP}:{LIVEKIT_SERVER_PORT}",
            frame_queue=self.frame_queue,
            stop_event=self.stop_event,
            token=token,
        )
        self.teleop_receiver_process = threading.Thread(
            target=self.teleop_receiver.run, daemon=True
        )

        self.data_name_list = {
            "Action_R",
            "Action_L",
            "Action_Head",
            "Button_A",
            "Button_B",
            "Button_X",
            "Button_Y",
            "Button_RJS",
            "Button_LJS",
            "Button_Touch_A",
            "Button_Touch_B",
            "Button_Touch_X",
            "Button_Touch_Y",
            "Button_Touch_RJS",
            "Button_Touch_LJS",
            "Button_Touch_IndexTrigger_R",
            "Button_Touch_IndexTrigger_L",
            "Axis_IndexTrigger_R",
            "Axis_IndexTrigger_L",
            "Axis_HandTrigger_R",
            "Axis_HandTrigger_L",
            "Axis_RJS",
            "Axis_LJS",
            "isSafe_R",
            "isSafe_L",
            "isActive_Head",  # send from VR, when safe and data["isActive_Head"] is true
            "Pose_to_CalibrationBase_R",
            "Pose_to_CalibrationBase_L",
            "Pose_to_CalibrationBase_Head",
            "Function_Calibrate",
            "Function_CurrentMode",
            "Function_EpisodeMarking",
            "Function_Exit",
        }

        self.prev_button_state = {
            "Button_A": None,
            "Button_B": None,
            "Button_X": None,
            "Button_Y": None,
            "Button_RJS": None,
            "Button_LJS": None,
            "Button_Touch_A": None,
            "Button_Touch_B": None,
            "Button_Touch_X": None,
            "Button_Touch_Y": None,
            "Button_Touch_RJS": None,
            "Button_Touch_LJS": None,
            "Button_Touch_IndexTrigger_R": None,
            "Button_Touch_IndexTrigger_L": None,
            "Function_Calibrate": None,
        }

        self.prev_key_state = {
            "Function_EpisodeMarking": "0",
            "Function_Exit": False,
        }

        self.is_valid = {
            "Action_R": False,
            "Action_L": False,
            "Action_Head": False,
        }

    def run(self):
        self.teleop_receiver_process.start()
        print("[Teleop] Teleop node spinning.")

        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "tick":
                    data = self.read_data()
                    # print(f"[Teleop] Data: {data}")
                    if data is None:
                        continue
                    for data_name in self.data_name_list:
                        if data_name in data and data[data_name] is not None:
                            if data_name.startswith("Button"):
                                if (
                                    data[data_name]
                                    is not self.prev_button_state[data_name]
                                ):
                                    print(
                                        f"[Teleop] {data_name} changed to {data[data_name]}"
                                    )
                                    self.node.send_output(
                                        data_name, pa.array([data[data_name]])
                                    )
                                    self.prev_button_state[data_name] = data[data_name]
                            elif data_name.startswith("Action_R"):
                                new_is_valid = (
                                    data["Axis_HandTrigger_R"] >= 0.5
                                    and data["isSafe_R"]
                                )
                                self.is_valid["Action_R"] = new_is_valid
                                self.node.send_output(
                                    data_name,
                                    pa.array(data[data_name]),
                                    metadata={"is_valid": self.is_valid["Action_R"]},
                                )
                            elif data_name.startswith("Action_L"):
                                self.is_valid["Action_L"] = (
                                    data["Axis_HandTrigger_L"] >= 0.5
                                    and data["isSafe_L"]
                                )
                                self.node.send_output(
                                    data_name,
                                    pa.array(data[data_name]),
                                    metadata={"is_valid": self.is_valid["Action_L"]},
                                )
                            elif data_name.startswith("isActive_Head"):
                                self.is_valid["Action_Head"] = data["isActive_Head"]
                            elif data_name.startswith("Action_Head"):
                                self.node.send_output(
                                    data_name,
                                    pa.array(data[data_name]),
                                    metadata={"is_valid": self.is_valid["Action_Head"]},
                                )
                            elif data_name.startswith("Pose_to_CalibrationBase"):
                                self.node.send_output(
                                    data_name, pa.array(data[data_name])
                                )
                            elif data_name.startswith("Function_EpisodeMarking"):
                                self.send_episode_marking(data, data_name)
                            elif data_name.startswith("Function_Exit"):
                                current_data = data[data_name]
                                if current_data and (
                                    current_data != self.prev_key_state[data_name]
                                ):
                                    print("fun_exit")
                                    self.node.send_output("Fun_exit", pa.array([0]))

                                self.prev_key_state[data_name] = current_data
                            else:
                                self.node.send_output(
                                    data_name, pa.array([data[data_name]])
                                )
                elif event["id"] == "send_text":
                    text_received = str(event["value"][0].as_py())
                    if text_received != self.prev_text:
                        self.prev_text = text_received
                        print(f"Sending text: {text_received}")
                        self.send_boardcast_info(text_received, "teleop-boardcast")
                if event["id"] == "stop":
                    self.stop()
                    break

    def stop(self):
        self.stop_event.set()
        if self.teleop_receiver_process.is_alive():
            self.teleop_receiver_process.join(timeout=1)
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except Exception as e:
                print(f"[Teleop] No data in frame queue. {e}")
                pass

    def read_data(self):
        try:
            frame_data = self.frame_queue.get(timeout=0.1)
            return frame_data
        except queue.Empty:
            return None
        except Exception as e:
            print(f"[Teleop] Error reading from frame queue: {e}")
            return None

    def get_livekit_token(self) -> str:
        """
        Get a LiveKit token from the token server.
        """
        try:
            response = requests.post(
                f"http://{LIVEKIT_SERVER_IP}:{LIVEKIT_TOKEN_PORT}/token",
                json={
                    "identity": LIVEKIT_IDENTITY,
                    "name": LIVEKIT_IDENTITY,
                    "ttl": 12,
                    "room": LIVEKIT_ROOM_NAME,
                },
            )
            if response.status_code == 200:
                return response.json()["token"]
            else:
                print(f"Failed to get token: {response.text}")
                return None
        except Exception as e:
            print(f"Error getting token: {e}")
            return None

    def send_episode_marking(self, data, data_name):
        current_data = data[data_name]
        # print(f"[udp node]marking data: {current_data}")
        if self.prev_key_state[data_name] != current_data:
            if current_data == 1:  # RJS push left
                self.node.send_output("Fun_status_corrected", pa.array([0]))
                print("fun_status_corrected")
            elif current_data == 2:  # RJS push up
                self.node.send_output("Fun_status_abort", pa.array([0]))
                print("fun_status_abort")
            elif current_data == 3:  # RJS push right
                self.node.send_output("Fun_status_smooth", pa.array([0]))
                print("fun_status_smooth")
            elif current_data == 4:  # RJS push down
                self.node.send_output("Fun_status_fail", pa.array([0]))
                print("fun_status_fail")
        self.prev_key_state[data_name] = current_data

    def send_boardcast_info(self, data: str, topic: str):
        data = f"BOARDCAST|{data}|END"
        self.teleop_receiver.send_datapacket(data, topic)


if __name__ == "__main__":
    node = TeleopAllInOneNode()
    node.run()

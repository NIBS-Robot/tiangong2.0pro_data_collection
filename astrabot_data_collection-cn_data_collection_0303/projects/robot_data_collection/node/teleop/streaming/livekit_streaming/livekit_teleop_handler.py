import asyncio
import logging
from typing import Union, Dict
import time
import threading
import numpy as np
from dataclasses import dataclass

# from datetime import timedelta
from multiprocessing import Queue, Event

from livekit import rtc
import dora
import pyarrow as pa


@dataclass
class TeleopFrame:
    timestamp: int
    sequence: int
    gripper_mode: int
    data: Dict[str, Union[bool, float, str, np.ndarray]]

    @classmethod
    def from_vr_data(
        cls,
        data_str: str,
        gripper_mode: int,
        previous_status: Dict[str, Union[bool, float, str, np.ndarray]],
    ) -> "TeleopFrame":
        # "VRDATA|{dataLength}|{serialize_data}|{sequenceNum++}|{timestamp}|{checksum}|END"
        message_parts = data_str.split("|")
        # if not cls.check_packet(message_parts):
        #     return cls.default_data()

        _, _, data, sequence, timestamp, _, _ = message_parts

        data_parts = data.split(";")

        try:
            data_dict = {
                # Actions: pose + quat + gripper
                "Action_R": list(map(float, data_parts[0].split(",")))
                + [float(data_parts[17])],
                "Action_L": list(map(float, data_parts[1].split(",")))
                + [float(data_parts[18])],
                "Action_Head": list(map(float, data_parts[2].split(","))) + [0.0],
                # Buttons: Boolean
                "Button_A": True if data_parts[3] == "1" else False,
                "Button_B": True if data_parts[4] == "1" else False,
                "Button_X": True if data_parts[5] == "1" else False,
                "Button_Y": True if data_parts[6] == "1" else False,
                "Button_RJS": True if data_parts[7] == "1" else False,
                "Button_LJS": True if data_parts[8] == "1" else False,
                # Touch Buttons: Boolean
                "Button_Touch_A": True if data_parts[9] == "1" else False,
                "Button_Touch_B": True if data_parts[10] == "1" else False,
                "Button_Touch_X": True if data_parts[11] == "1" else False,
                "Button_Touch_Y": True if data_parts[12] == "1" else False,
                "Button_Touch_RJS": True if data_parts[13] == "1" else False,
                "Button_Touch_LJS": True if data_parts[14] == "1" else False,
                "Button_Touch_IndexTrigger_R": True if data_parts[15] == "1" else False,
                "Button_Touch_IndexTrigger_L": True if data_parts[16] == "1" else False,
                # Axes: Float
                "Axis_IndexTrigger_R": float(data_parts[17]),
                "Axis_IndexTrigger_L": float(data_parts[18]),
                "Axis_HandTrigger_R": float(data_parts[19]),
                "Axis_HandTrigger_L": float(data_parts[20]),
                "Axis_RJS": list(map(float, data_parts[21].split(","))),
                "Axis_LJS": list(map(float, data_parts[22].split(","))),
                # Safety and active states
                "isSafe_R": True if data_parts[23] == "1" else False,
                "isSafe_L": True if data_parts[24] == "1" else False,
                "isActive_Head": True if data_parts[25] == "1" else False,
                "Pose_to_CalibrationBase_R": list(
                    map(float, data_parts[26].split(","))
                ),
                "Pose_to_CalibrationBase_L": list(
                    map(float, data_parts[27].split(","))
                ),
                "Pose_to_CalibrationBase_Head": list(
                    map(float, data_parts[28].split(","))
                ),
                # "Function_Calibrate": True if data_parts[29] == "1" else False,
                # "Function_CurrentMode": int(data_parts[30]),
                # "Function_EpisodeMarking": int(data_parts[31]),
                # "Function_Exit": True if data_parts[32] == "1" else False,
                "Function_JS_DPad_left": int(data_parts[29]),
                "Function_JS_DPad_right": int(data_parts[30]),
                "Signal_Mode": int(data_parts[31]),
            }
            data_dict = cls.update_gripper(data_dict, gripper_mode, previous_status)
            return cls(
                timestamp=int(timestamp),
                sequence=int(sequence),
                gripper_mode=gripper_mode,
                data=data_dict,
            )
        except Exception as e:
            print(f"Error processing VR data: {e}, skipping this frame")
            # print(f"data with error:{data_str}")
            # return cls.default_data(gripper_mode)
            return None

    @classmethod
    def update_gripper(
        cls,
        data_dict: Dict[str, Union[bool, float, str, np.ndarray]],
        gripper_mode: int,
        previous_status: Dict[str, Union[bool, float, str, np.ndarray]],
    ) -> Dict[str, Union[bool, float, str, np.ndarray]]:
        if data_dict["Signal_Mode"] == 0:
            if gripper_mode == 0:
                rjs = np.linalg.norm(data_dict["Axis_RJS"]) > 0.5
                ljs = np.linalg.norm(data_dict["Axis_LJS"]) > 0.5
                button_rising_edge_rjs = (rjs != previous_status["Button_RJS"]) and (
                    rjs
                )
                button_rising_edge_ljs = (ljs != previous_status["Button_LJS"]) and (
                    ljs
                )

                if button_rising_edge_rjs:
                    previous_status["right_gripper_pause_state"] = not previous_status[
                        "right_gripper_pause_state"
                    ]
                if previous_status["right_gripper_pause_state"]:
                    data_dict["Action_R"][-1] = previous_status["Axis_IndexTrigger_R"]
                else:
                    previous_status["Axis_IndexTrigger_R"] = data_dict[
                        "Axis_IndexTrigger_R"
                    ]

                if button_rising_edge_ljs:
                    previous_status["left_gripper_pause_state"] = not previous_status[
                        "left_gripper_pause_state"
                    ]
                if previous_status["left_gripper_pause_state"]:
                    data_dict["Action_L"][-1] = previous_status["Axis_IndexTrigger_L"]
                else:
                    previous_status["Axis_IndexTrigger_L"] = data_dict[
                        "Axis_IndexTrigger_L"
                    ]

                previous_status["Button_RJS"] = rjs
                previous_status["Button_LJS"] = ljs

            elif gripper_mode == 1:
                current_trigger_state = data_dict["Axis_IndexTrigger_R"] > 0.5
                if (
                    previous_status["Button_Touch_IndexTrigger_R"]
                    and not current_trigger_state
                ):
                    previous_status["trigger_toggle_state_R"] = not previous_status[
                        "trigger_toggle_state_R"
                    ]
                previous_status["Button_Touch_IndexTrigger_R"] = current_trigger_state
                data_dict["Action_R"][-1] = previous_status["trigger_toggle_state_R"]

                current_trigger_state = data_dict["Axis_IndexTrigger_L"] > 0.5
                if (
                    previous_status["Button_Touch_IndexTrigger_L"]
                    and not current_trigger_state
                ):
                    previous_status["trigger_toggle_state_L"] = not previous_status[
                        "trigger_toggle_state_L"
                    ]
                previous_status["Button_Touch_IndexTrigger_L"] = current_trigger_state
                data_dict["Action_L"][-1] = previous_status["trigger_toggle_state_L"]

            elif gripper_mode == 2:
                pass  # it is raw gripper mode by default
            else:
                raise ValueError(f"Invalid gripper mode: {gripper_mode}")
        return data_dict

    # @classmethod
    # def default_data(cls, gripper_mode: int = 0):
    #     return TeleopFrame(
    #         timestamp=0,
    #         sequence=0,
    #         gripper_mode=gripper_mode,
    #         data={
    #             # Actions: pose + quat + gripper (7 + 1 = 8个元素)
    #             "Action_R": [
    #                 0.0,
    #                 0.0,
    #                 0.0,
    #                 0.0,
    #                 0.0,
    #                 0.0,
    #                 1.0,
    #                 0.0,
    #             ],  # 7个pose+quat + 1个gripper
    #             "Action_L": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    #             "Action_Head": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    #             # Buttons: Boolean
    #             "Button_A": False,
    #             "Button_B": False,
    #             "Button_X": False,
    #             "Button_Y": False,
    #             "Button_RJS": False,
    #             "Button_LJS": False,
    #             # Touch Buttons: Boolean
    #             "Button_Touch_A": False,
    #             "Button_Touch_B": False,
    #             "Button_Touch_X": False,
    #             "Button_Touch_Y": False,
    #             "Button_Touch_RJS": False,
    #             "Button_Touch_LJS": False,
    #             "Button_Touch_IndexTrigger_R": False,
    #             "Button_Touch_IndexTrigger_L": False,
    #             # Axes: Float
    #             "Axis_IndexTrigger_R": 0.0,
    #             "Axis_IndexTrigger_L": 0.0,
    #             "Axis_HandTrigger_R": 0.0,
    #             "Axis_HandTrigger_L": 0.0,
    #             "Axis_RJS": [0.0, 0.0],
    #             "Axis_LJS": [0.0, 0.0],
    #             # Safety and active states
    #             "isSafe_R": False,
    #             "isSafe_L": False,
    #             "isActive_Head": False,
    #             # Pose_to_CalibrationBase: 7个元素 (从正常数据看是7个)
    #             "Pose_to_CalibrationBase_R": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    #             "Pose_to_CalibrationBase_L": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    #             "Pose_to_CalibrationBase_Head": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    #             # Function states
    #             "Function_JS_DPad_left": 0,
    #             "Function_JS_DPad_right": 0,
    #             "Signal_Mode": 0,
    #         },
    #     )


class LivekitTeleopHandler:
    def __init__(
        self,
        room_name: str,
        identity: str,
        server: str,
        frame_queue: Queue = None,
        stop_event: Event = None,
        dora_debug_mode: bool = False,
        token: str = None,
    ):
        self.room_name = room_name
        self.identity = identity
        self.room = None
        self.frame_queue = frame_queue or Queue()
        self.stop_event = stop_event or Event()
        self.server = server
        self.dora_debug_mode = dora_debug_mode
        self.token = token
        self.last_frame = TeleopFrame.default_data()
        self.topic_counter = {}
        self.lock = threading.Lock()
        self._running = False
        self._frame_count = 0
        self._last_frame_time = time.time()

    def start_topic_monitor(self):
        def monitor():
            while self._running and not self.stop_event.is_set():
                time.sleep(2)
                with self.lock:
                    current_time = time.time()
                    frame_rate = self._frame_count / (
                        current_time - self._last_frame_time
                    )
                    self._frame_count = 0
                    self._last_frame_time = current_time
                    print(f"Frame rate: {frame_rate:.1f} Hz")
                    for topic, count in self.topic_counter.items():
                        print(
                            f"Topic '{topic}' frequency: {count / 2:.1f} Hz in last 2s"
                        )
                        self.topic_counter[topic] = 0

        t = threading.Thread(target=monitor, daemon=True, name="TopicMonitor")
        t.start()

    async def connect(self):
        self.room = rtc.Room(loop=asyncio.get_event_loop())

        @self.room.on("data_received")
        def on_data_received(data: rtc.DataPacket):
            topic = getattr(data, "topic", "unknown")
            with self.lock:
                self.topic_counter[topic] = self.topic_counter.get(topic, 0) + 1
                if topic == "teleop":
                    try:
                        data_str = data.data.decode("utf-8")
                        frame = TeleopFrame.from_vr_data(data_str)
                        # logging.info(f"frame: {frame.data['Function_EpisodeMarking']}")

                        # send ack topic to the room
                        ack_message = f"ACK|{frame.timestamp}|END"
                        asyncio.create_task(
                            self.send_datapacket(ack_message, "teleop-ack")
                        )

                        if self.dora_debug_mode:
                            global action_r
                            action_r = frame.data["Action_R"]
                        if not self.frame_queue.full():
                            self.frame_queue.put(frame.data.copy(), block=False)
                            self._frame_count += 1
                            self.last_frame = frame
                    except Exception as e:
                        logging.error(f"Error processing VR data: {e}")
                        pass

        await self.room.connect(self.server, self.token)
        logging.info("connected to room %s", self.room.name)
        logging.info("participants: %s", self.room.remote_participants)

        await asyncio.sleep(1)
        # await self.room.local_participant.publish_data("hello world")

        # self.start_topic_monitor()

    async def disconnect(self):
        if self.room:
            await self.room.disconnect()
        self._running = False

    def get_latest_frame(self) -> Union[TeleopFrame, None]:
        try:
            frame = self.frame_queue.get_nowait()
            self.last_frame = frame
            return frame
        except Exception as e:
            print(f"[Teleop] No data in frame queue. {e}")
            return self.last_frame

    async def send_datapacket(self, data: str, topic: str):
        # print(f"Sending data: {data} to topic: {topic}")
        await self.room.local_participant.publish_data(
            data, reliable=False, destination_identities=["Quest"], topic=topic
        )

    def run(self):
        logging.basicConfig(
            level=logging.INFO,
            handlers=[logging.FileHandler("teleop.log"), logging.StreamHandler()],
        )

        self._running = True
        self._last_frame_time = time.time()

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def cleanup():
            await self.disconnect()
            loop.stop()

        async def main():
            await self.connect()
            try:
                while self._running and not self.stop_event.is_set():
                    await asyncio.sleep(0.001)
            except KeyboardInterrupt:
                await cleanup()

        try:
            loop.run_until_complete(main())
        except Exception as e:
            logging.error(f"Error in teleop process: {e}")
        finally:
            loop.close()


if __name__ == "__main__":
    stop_event = Event()
    frame_queue = Queue()

    teleop = LivekitTeleopHandler(
        frame_queue=frame_queue, stop_event=stop_event, dora_debug_mode=True
    )
    node = dora.Node()
    global action_r
    action_r = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    teleop_thread = threading.Thread(target=teleop.run, daemon=True)
    teleop_thread.start()

    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "tick":
                node.send_output("Action_R", pa.array(action_r))
            elif event["id"] == "stop":
                stop_event.set()
                break

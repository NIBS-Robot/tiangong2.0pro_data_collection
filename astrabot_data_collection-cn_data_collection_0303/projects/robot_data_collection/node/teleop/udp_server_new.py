import socket
import threading
import time
import numpy as np
from collections import deque
from scipy.spatial.transform import Rotation as R, Slerp
import math


class Frame:
    def __init__(self, part, sequence_num, timestamp, data=None):
        """
        data format:
        Please refer to the data format in the teleop_vr_unity/quest3_teleop/Assets/Scripts/Network/PoseTracking/TeleopPosePublisher.cs
        the order of the data is the same as the `messageClassification` in TeleopPosePublisher.cs
        """
        self.part = part
        self.sequence_num = int(sequence_num)
        self.timestamp = int(timestamp)
        self.hasTouchData = False
        if data is not None:
            # if part == "left":
            #     print(data)
            self.parse_data(data)
        else:
            self.set_default_data()
        # if part == "left":
        #     print(self.poseToCalibrationBase)

    def parse_data(self, data: str):
        self.split_data = data.strip().split(";")[:-1]  # the last element is empty
        # if self.part == "left":
        #     print(data)
        #     print(split_data)
        try:
            self.action = self.parse_array(self.get_from_split_data(0))
            if self.part == "head":
                # print(f"split_data: {split_data}")
                self.isActiveHead = self.get_from_split_data(1) == "1"
                self.poseToCalibrationBase = self.parse_array(
                    self.get_from_split_data(2)
                )
                self.functionCalibrationBase = self.get_from_split_data(3) == "1"
                self.functionCurrentMode = int(self.get_from_split_data(4))
                self.functionEpisodeMarking = int(self.get_from_split_data(5))
                self.functionExit = self.get_from_split_data(6) == "1"
                # print(f"functionExit: {self.get_from_split_data(6)}")
            else:
                self.buttonA = self.get_from_split_data(1) == "1"
                self.buttonB = self.get_from_split_data(2) == "1"
                self.buttonJS = self.get_from_split_data(3) == "1"
                self.axisIndexTrigger = float(self.get_from_split_data(4))
                self.axisHandTrigger = float(self.get_from_split_data(5))
                self.axisJS = self.parse_array(self.get_from_split_data(6))
                self.buttonTouchA = self.get_from_split_data(7) == "1"
                self.buttonTouchB = self.get_from_split_data(8) == "1"
                self.buttonTouchJS = self.get_from_split_data(9) == "1"
                self.buttonTouchIndexTrigger = self.get_from_split_data(10) == "1"
                self.isSafe = self.get_from_split_data(11) == "1"
                self.poseToCalibrationBase = self.parse_array(
                    self.get_from_split_data(12)
                )
        except Exception as e:
            if self.part == "left":
                print(f"exception: {e}")
            self.set_default_data()

    def parse_array(self, array: str):
        if array is None:
            return None
        np_array = np.array(list(map(float, array.strip().split(","))))
        return np_array

    def parse_head(self, data: str):
        split_data = data.strip().split(";")
        self.isActiveHead = split_data[1].strip() == "1"

    def set_default_data(self):
        self.action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        if self.part == "head":
            self.isActiveHead = False
            self.poseToCalibrationBase = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
            self.functionCalibrationBase = False
            self.functionCurrentMode = "0"
            self.functionEpisodeMarking = "0"
            self.functionExit = False
        else:
            self.isSafe = False
            self.axisIndexTrigger = 0.0
            self.axisHandTrigger = 0.0
            self.axisJS = np.array([0.0, 0.0])
            self.buttonA = False
            self.buttonB = False
            self.buttonJS = False
            self.hasTouchData = False
            self.buttonTouchA = False
            self.buttonTouchB = False
            self.buttonTouchJS = False
            self.buttonTouchIndexTrigger = False
            self.poseToCalibrationBase = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    def get_from_split_data(self, idx):
        if len(self.split_data) > idx:
            return self.split_data[idx].strip()
        else:
            return None


def run_threaded_command(command, args=(), daemon=False):
    thread = threading.Thread(target=command, args=args, daemon=daemon)
    thread.start()
    return thread


class OculusTeleopUDPServer:
    def __init__(self, config: dict) -> None:
        self.server_config = config["server"]
        self.stop_flag = False
        self.disconnect_timeout = 2
        self.buffer_size = 65535  # UDP buffer size
        self.is_running = False
        self.use_interpolation = False if config["use_interpolation"] == 0 else True

        self.broadcast_info = {
            "right": "",
            "left": "",
            "head": "",
        }
        # UDP sockets
        self.sockets = {
            "right": None,
            "left": None,
            "head": None,
        }

        # Connection status
        self.connected = {
            "right": False,
            "left": False,
            "head": False,
        }

        self.buffer = {
            "right": deque(maxlen=1),
            "left": deque(maxlen=1),
            "head": deque(maxlen=1),
        }
        self.last_sequence_num = {
            "right": -1,
            "left": -1,
            "head": -1,
        }
        self.prev_frame = {
            "right": None,
            "left": None,
            "head": None,
        }

        self.udp_workers = []

        self.current_sender_addr = {
            "right": None,
            "left": None,
            "head": None,
        }
        # Add this to track rejected addresses
        self.rejected_addrs = {
            "right": set(),
            "left": set(),
            "head": set(),
        }

    def run_udp_listener(self, part: str):
        try:
            # Create UDP socket
            self.sockets[part] = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sockets[part].setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sockets[part].bind(
                (self.server_config["host"], self.server_config["port"][part])
            )
            self.sockets[part].settimeout(0.1)  # Set timeout for non-blocking operation

            print(
                f"[Server] UDP server started on {self.server_config['host']}:{self.server_config['port'][part]}"
            )

            last_message_time = time.time()

            while not self.stop_flag:
                try:
                    # Receive data
                    data, addr = self.sockets[part].recvfrom(self.buffer_size)

                    # Check if this is a new connection or from the existing client
                    if self.current_sender_addr[part] is None:
                        # First connection, accept it
                        print(f"[Server] New connection from {addr} for {part}")
                        self.reset_for_new_connection(part, addr)
                        last_message_time = time.time()
                    elif addr[0] != self.current_sender_addr[part][0]:
                        # Only print and send reject message once per address
                        if addr[0] not in self.rejected_addrs[part]:
                            print(
                                f"[Server] Rejecting connection from {addr} for {part}, already connected to {self.current_sender_addr[part]}"
                            )
                            reject_message = (
                                f"REJECT|Connection already established|END"
                            )
                            self.sockets[part].sendto(
                                reject_message.encode("utf-8"), addr
                            )
                            self.rejected_addrs[part].add(addr[0])
                        continue
                    else:
                        # Same address as current connection, update last message time
                        last_message_time = time.time()

                    # Convert bytes to string
                    message = data.decode("utf-8")
                    # if part == "right":
                    #     print(message)

                    if not self.connected[part]:
                        print(f"[Server] Receiving message from {part} on {addr}")
                        self.connected[part] = True

                    # Process the packet
                    self.process_packet(message, part, addr)

                except socket.timeout:
                    # Check for timeout
                    if time.time() - last_message_time > self.disconnect_timeout:
                        # Connection timeout, reset connection
                        self.buffer[part].clear()
                        if self.connected[part]:
                            print(
                                f"[Server] Connection timeout for {part} from {self.current_sender_addr[part]}"
                            )
                            print(
                                f"[Server] waiting for {part} message on port {self.server_config['port'][part]}"
                            )
                            self.last_sequence_num[part] = -1
                            self.prev_frame[part] = None
                            self.connected[part] = False
                            self.current_sender_addr[part] = (
                                None  # Reset the sender address
                            )
                except Exception as e:
                    print(f"[Server] Error in listener {part}: {e}")
                    time.sleep(1)

        except Exception as e:
            print(f"[Server] Error in listener {part}: {e}")
        finally:
            if self.sockets[part]:
                self.sockets[part].close()
                print(
                    f"[Server] {part} connection on port {self.server_config['port'][part]} closed..."
                )

    def reset_for_new_connection(self, part: str, addr: str):
        self.current_sender_addr[part] = addr
        self.connected[part] = True
        self.last_sequence_num[part] = -1
        self.prev_frame[part] = None
        self.buffer[part].clear()
        self.rejected_addrs[part].clear()
        print(f"[Server] Established connection with {addr} for {part}")

    def start(self):
        """Start all UDP listeners"""
        parts = ["right", "left", "head"]
        for part in parts:
            print(f"[Server] Starting {part} listener...")
            worker = run_threaded_command(self.run_udp_listener, args=(part,))
            self.udp_workers.append(worker)
        self.is_running = True

    def stop(self):
        """Stop all UDP listeners"""
        self.stop_flag = True
        print("[Teleop] stopping UDP server...")
        # Wait for all UDP worker threads to finish
        for worker in self.udp_workers:
            if worker.is_alive():
                worker.join(timeout=0.3)

        # Clear all messages and close sockets
        for part in ["right", "left", "head"]:
            self.buffer[part].clear()
            if self.sockets[part]:
                try:
                    self.sockets[part].close()
                except Exception as e:
                    print(f"[Teleop] Error closing socket for {part}: {e}")

        self.udp_workers.clear()
        self.is_running = False
        print("[Teleop] UDP server stopped.")

    def process_packet(self, message: str, part: str, sender_addr) -> tuple[bool, str]:
        """
        Format: "VRDATA|length|data|sequence_num|timestamp|checksum|END"
        Check data packet validity and prase as a frame object
        Then add to frame buffer if needed.
        """

        is_valid, frame = self.verify_packet(message, part)
        package_pass = False
        if is_valid:
            if self.last_sequence_num[part] == -1:
                self.last_sequence_num[part] = frame.sequence_num
                self.buffer[part].append(frame)
                self.prev_frame[part] = frame
                package_pass = True
            elif frame.sequence_num > int(self.last_sequence_num[part]):
                missing_frames = (
                    frame.sequence_num - int(self.last_sequence_num[part]) - 1
                )
                if missing_frames != 0 and self.use_interpolation:
                    # TODO: currently, the interpolation is buggy, set use_interpolation to false by default
                    last_frame = self.prev_frame[part]
                    frame_list = self.intepolate_frame(
                        last_frame, frame, missing_frames
                    )
                    self.buffer[part].extend(frame_list)
                    self.last_sequence_num[part] = frame.sequence_num
                    self.prev_frame[part] = frame
                    package_pass = True
                else:
                    self.buffer[part].append(frame)
                    self.last_sequence_num[part] = frame.sequence_num
                    self.prev_frame[part] = frame
                    package_pass = True
            else:
                if part == "right":
                    print("sequence number is less than the last sequence number")
                # If the sequence number is less than the last sequence number,
                # it means the packet is out of order, discard the packet by not adding to buffer.
                package_pass = False
        else:
            # if the packet is invalid, discard the packet by not adding to buffer.
            package_pass = False
        if package_pass:
            ack_message = f"ACK|{part}|{self.last_sequence_num[part]};{self.broadcast_info[part]}|END"
            self.sockets[part].sendto(ack_message.encode("utf-8"), sender_addr)

        return package_pass

    def intepolate_frame(
        self, part: str, last_frame: Frame, frame: Frame, missing_frames: int
    ) -> list[Frame]:
        """
        Interpolate missing frames between last_frame and frame
        """
        (
            last_pose,
            last_quat,
        ) = last_frame.action[:3], last_frame.action[3:]
        current_pose, current_quat = frame.action[:3], frame.action[3:]
        key_times = [0, 1]
        key_rots = R.from_quat([last_quat, current_quat])
        slerp = Slerp(key_times, key_rots)

        inter_frames = []
        for i in range(missing_frames):
            t = i / missing_frames
            sequence_num = last_frame.sequence_num + i + 1
            inter_timestamp = math.ceil(
                self.lerp(last_frame.timestamp, frame.timestamp, t)
            )
            inter_frame = Frame(part, sequence_num, inter_timestamp)

            inter_pose = self.lerp(last_pose, current_pose, t)
            inter_quat = slerp([t]).as_quat()[0]
            inter_frame.action = np.concatenate([inter_pose, inter_quat])

            if hasattr(frame, "isActiveHead"):
                inter_frame.isActiveHead = frame.isActiveHead

            else:
                inter_frame.axisIndexTrigger = self.lerp(
                    last_frame.axisIndexTrigger, frame.axisIndexTrigger, t
                )
                inter_frame.axisHandTrigger = self.lerp(
                    last_frame.axisHandTrigger, frame.axisHandTrigger, t
                )
                inter_frame.axisJS = np.array(
                    [
                        self.lerp(last_frame.axisJS[0], frame.axisJS[0], t),
                        self.lerp(last_frame.axisJS[1], frame.axisJS[1], t),
                    ]
                )
                inter_frame.buttonA = last_frame.buttonA
                inter_frame.buttonB = last_frame.buttonB
                inter_frame.buttonJS = last_frame.buttonJS
                inter_frame.isSafe = last_frame.isSafe
                if last_frame.hasTouchData:
                    inter_frame.hasTouchData = True
                    inter_frame.buttonTouchA = last_frame.buttonTouchA
                    inter_frame.buttonTouchB = last_frame.buttonTouchB
                    inter_frame.buttonTouchJS = last_frame.buttonTouchJS
                    inter_frame.buttonTouchIndexTrigger = (
                        last_frame.buttonTouchIndexTrigger
                    )

            inter_frames.append(inter_frame)
        inter_frames.append(frame)
        return inter_frames

    def lerp(self, start, end, t):
        return start + t * (end - start)

    def update_broadcast_info(self, part: str, info: str):
        self.broadcast_info[part] = info

    def get_latest_message(self, part: str) -> str:
        """Get the latest message for a specific part"""
        if not self.latest_message[part]:
            return None
        return self.latest_message[part][-1]

    def verify_packet(self, message: str, part: str) -> tuple[bool, str]:
        try:
            # Incoming message verify:
            # Split the message into components
            message_parts = message.split("|")
            if len(message_parts) != 7:
                print(f"[Server] Invalid message format: {message}")
                return False, None
            header, length, data, sequence_num, timestamp, checksum, end = message_parts

            frame = Frame(part, sequence_num, timestamp, data=data)
            # Verify header and end marker
            if header != "VRDATA" or end != "END":
                print("[Server] Invalid header or end marker")
                return False, None

            # Verify length
            if int(length) != len(data):
                print("[Server] Length mmatch")
                return False, None

            # Verify checksum
            calculated_checksum = sum(ord(c) for c in data)
            if calculated_checksum != int(checksum):
                print("[Server] Checksum mismatch")
                return False, None

            return True, frame
        except Exception as e:
            print(f"[Server] Error verifying packet: {e}")
            return False, None

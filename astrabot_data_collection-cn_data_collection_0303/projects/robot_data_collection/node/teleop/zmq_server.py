'''
Author: jinhong.yu yjh849625800@gmail.com
Date: 2025-02-28 17:08:05
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-04-14 18:48:22
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/teleop/zmq_server.py
Description: 

'''
import time
import zmq
import threading
from collections import deque


def run_threaded_command(command, args=(), daemon=False):
    thread = threading.Thread(target=command, args=args, daemon=daemon)
    thread.start()
    return thread

class OculusTeleopServer:
    def __init__(self, config: dict) -> None:
        self.server_config = config["server"]
        self.stop_flag = False
        self.disconnect_timeout = 2
        self.latest_message = {
            "right": deque(maxlen=1),
            "left": deque(maxlen=1),
            "head": deque(maxlen=1),
        }

        self.pollers = {
            "right": None,
            "left": None,
            "head": None,
        }
        self.sockets = {
            "right": None,
            "left": None,
            "head": None,
        }
        
        self.socket_contexts = {
            "right": None,
            "left": None,
            "head": None,
        }
        self.connected = {
            "right": False,
            "left": False,
            "head": False,
        }
        self.zmq_workers = []

    def run_zmq_listener(self, part: str):
        try:
            self.socket_contexts[part] = zmq.Context()
            self.sockets[part] = self.socket_contexts[part].socket(zmq.PULL)
            self.sockets[part].setsockopt(zmq.RCVHWM, 1)
            self.sockets[part].bind(f"tcp://{self.server_config['host']}:{self.server_config['port'][part]}")
            print(f"[Server] ZMQ Pull server started on port {self.server_config['port'][part]}")

            self.pollers[part] = zmq.Poller()
            self.pollers[part].register(self.sockets[part], zmq.POLLIN)
            
            last_message_time = time.time()
            
            def verify_packet(message: str) -> tuple[bool, str]:
                try:
                    # Split the message into components
                    parts = message.split('|')
                    if len(parts) != 6:
                        print(f"[Server] Invalid message format: {message}")
                        return False, ""
                    
                    header, length, data, timestamp, checksum, end = parts
                    
                    # Verify header and end marker
                    if header != "VRDATA" or end != "END":
                        print("[Server] Invalid header or end marker")
                        return False, ""
                    
                    # Verify length
                    if int(length) != len(data):
                        print("[Server] Length mismatch")
                        return False, ""
                    
                    # Verify checksum
                    calculated_checksum = sum(ord(c) for c in data)
                    if calculated_checksum != int(checksum):
                        print("[Server] Checksum mismatch")
                        return False, ""
                    
                    return True, data
                except Exception as e:
                    print(f"[Server] Error verifying packet: {e}")
                    return False, ""
            
            while not self.stop_flag:
                try:
                    socks = dict(self.pollers[part].poll(100))
                    if self.sockets[part] in socks and socks[self.sockets[part]] == zmq.POLLIN:
                        message = self.sockets[part].recv_string()
                        last_message_time = time.time()
                        # if not self.connected[part]:
                        #     print(f"[Server] Receiving message from {part} on port {self.server_config['port'][part]}")
                        #     self.connected[part] = True
                        # self.latest_message[part].append(message) 

                        # Verify packet
                        is_valid, data = self.verify_packet(message)
                        if is_valid:
                            if not self.connected[part]:
                                # print(f"[Server] Receiving message from {part} on port {self.server_config['port'][part]}")
                                self.connected[part] = True
                            self.latest_message[part].append(message)
                        else:
                            print(f"[Server] Invalid packet received from {part}")
                    elif time.time() - last_message_time > self.disconnect_timeout:
                        self.latest_message[part].clear()
                        if self.connected[part]:
                            print(f"[Server] waiting for {part} message on port {self.server_config['port'][part]}")
                            self.connected[part] = False
                except zmq.ZMQError as e:
                    print(f"[Server] ZMQ error in listener {part}: {e}")
                    time.sleep(1)
        except Exception as e:
            print(f"[Server] Error in listener {part}: {e}")
        finally:
            self.pollers[part].unregister(self.sockets[part])
            self.sockets[part].close()
            self.socket_contexts[part].term()
            print(f"[Server] {part} connection on port {self.server_config['port'][part]} closed...")

    def start(self):
        parts = ["right", "left", "head"]
        for part in parts:
            print(f"[Server] Starting {part} listener...")
            worker = run_threaded_command(self.run_zmq_listener, args=(part,))
            self.zmq_workers.append(worker)
        
    def stop(self):
        self.stop_flag = True
        # for worker in self.zmq_workers:
        #     worker.join(timeout=2)
        self.latest_message["right"].clear()
        self.latest_message["left"].clear()
        self.latest_message["head"].clear()
        self.zmq_workers.clear()
        print("[Teleop] ZMQ TCP server stopped.")
        
    def verify_packet(self, message: str) -> tuple[bool, str]:
        try:
            # Split the message into components
            parts = message.split('|')
            if len(parts) != 6:
                print(f"[Server] Invalid message format: {message}")
                return False, ""
            
            header, length, data, timestamp, checksum, end = parts
            
            # Verify header and end marker
            if header != "VRDATA" or end != "END":
                print("[Server] Invalid header or end marker")
                return False, ""
            
            # Verify length
            if int(length) != len(data):
                print("[Server] Length mismatch")
                return False, ""
            
            # Verify checksum
            calculated_checksum = sum(ord(c) for c in data)
            if calculated_checksum != int(checksum):
                print("[Server] Checksum mismatch")
                return False, ""
            
            return True, data
        except Exception as e:
            print(f"[Server] Error verifying packet: {e}")
            return False, ""
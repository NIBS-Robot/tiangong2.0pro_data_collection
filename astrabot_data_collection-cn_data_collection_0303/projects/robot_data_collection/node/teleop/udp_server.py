'''
Author: Assistant
Description: UDP server for VR teleop data collection
'''
import socket
import threading
import time
from collections import deque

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
        # Store latest messages
        self.latest_message = {
            "right": deque(maxlen=1),
            "left": deque(maxlen=1),
            "head": deque(maxlen=1),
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
        
        self.udp_workers = []

    def run_udp_listener(self, part: str):
        try:
            # Create UDP socket
            self.sockets[part] = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sockets[part].setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sockets[part].bind((self.server_config['host'], self.server_config['port'][part]))
            self.sockets[part].settimeout(0.1)  # Set timeout for non-blocking operation
            
            print(f"[Server] UDP server started on {self.server_config['host']}:{self.server_config['port'][part]}")
            
            last_message_time = time.time()
            
            while not self.stop_flag:
                try:
                    # Receive data
                    data, addr = self.sockets[part].recvfrom(self.buffer_size)
                    last_message_time = time.time()
                    
                    # Convert bytes to string
                    message = data.decode('utf-8')
                    
                    # Verify packet using the same format as ZMQ server
                    is_valid, data = self.verify_packet(message)
                    if is_valid:
                        if not self.connected[part]:
                            print(f"[Server] Receiving message from {part} on {addr}")
                            self.connected[part] = True
                        # if part == "right":
                        #     print(f"[Server] Received message from {part}: {message}")
                        self.latest_message[part].append(message)
                    else:
                        print(f"[Server] Invalid packet received from {part}")
                        
                except socket.timeout:
                    # Check for timeout
                    if time.time() - last_message_time > self.disconnect_timeout:
                        self.latest_message[part].clear()
                        if self.connected[part]:
                            print(f"[Server] waiting for {part} message on port {self.server_config['port'][part]}")
                            self.connected[part] = False
                except Exception as e:
                    print(f"[Server] Error in listener {part}: {e}")
                    time.sleep(1)
                    
        except Exception as e:
            print(f"[Server] Error in listener {part}: {e}")
        finally:
            if self.sockets[part]:
                self.sockets[part].close()
                print(f"[Server] {part} connection on port {self.server_config['port'][part]} closed...")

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
            self.latest_message[part].clear()
            if self.sockets[part]:
                try:
                    self.sockets[part].close()
                except Exception as e:
                    print(f"[Teleop] Error closing socket for {part}: {e}")
        
        self.udp_workers.clear()
        self.is_running = False
        print("[Teleop] UDP server stopped.")

    def verify_packet(self, message: str) -> tuple[bool, str]:
        """
        Verify packet using the same format as ZMQ server:
        Format: "VRDATA|length|data|timestamp|checksum|END"
        """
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

    def get_latest_message(self, part: str) -> str:
        """Get the latest message for a specific part"""
        if not self.latest_message[part]:
            return None
        return self.latest_message[part][-1]

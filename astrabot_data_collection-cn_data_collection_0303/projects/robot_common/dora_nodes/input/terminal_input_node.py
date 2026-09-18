'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-03-08 16:27:30
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-03-12 16:12:20
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/input/terminal_input_node.py
Description: 
'''

import sys
import socket
from dora import Node
import pyarrow as pa


def debug_print(msg):
    """Print directly to stderr to bypass Dora's logging"""
    sys.stderr.write(f"{msg}\n")
    sys.stderr.flush()


def main():
    node = Node()

    # Create a socket server
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    host = "127.0.0.1"
    port = 65432

    server.bind((host, port))
    server.listen(1)

    debug_print("\n=== Terminal Input Node Started ===")
    debug_print("To send prompts, in another terminal run:")
    debug_print(f"nc {host} {port}")
    debug_print("Then type your prompts and press Enter")
    debug_print("Or type 'exit' to quit\n")

    try:
        while True:
            # Accept connection
            debug_print("Waiting for connection...")
            conn, addr = server.accept()
            debug_print(f"Connected by {addr}")

            # Send welcome message
            conn.send(
                "Connected to prompt node. Type your prompts and press Enter.\n".encode()
            )

            # Handle this connection
            while True:
                try:
                    data = conn.recv(1024)
                    if not data:
                        break

                    message = data.decode().strip()
                    debug_print(f"Received: '{message}'")

                    if message.lower() == "exit":
                        debug_print("Exit command received")
                        conn.send("Exiting...\n".encode())
                        return

                    # Send the input as a prompt
                    # debug_print(f"Sending prompt: '{message}'")
                    # Convert the message to the format expected by the segmentation node
                    
                    node.send_output("prompt", pa.array([message], type=pa.string()))
                    conn.send(f"✓ Sent: '{message}'\n".encode())

                except Exception as e:
                    debug_print(f"Error processing message: {e}")
                    break

            conn.close()
            debug_print("Connection closed")

    except KeyboardInterrupt:
        debug_print("Keyboard interrupt received")
    except Exception as e:
        debug_print(f"Error: {e}")
    finally:
        # Cleanup
        server.close()
        debug_print("Server closed")

        # Send stop signal to other nodes
        node.send_output("stop", pa.array([True]))


if __name__ == "__main__":
    main()

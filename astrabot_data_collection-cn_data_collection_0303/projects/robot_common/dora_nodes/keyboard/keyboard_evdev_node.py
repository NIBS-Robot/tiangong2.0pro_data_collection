'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-31 16:23:27
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-10 20:05:23
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/keyboard/keyboard_evdev_node.py
Description: 

'''
# import os
import sys
import select
from evdev import InputDevice, categorize, ecodes, list_devices
import pyarrow as pa
from dora import Node
#import time

def main():
    try:
        node = Node()
        null_msg = pa.array([0])
        print("[Keyboard] Keyboard node spinning...")
        
        # Find keyboard device
        print("\nAvailable input devices:")
        keyboard_path = None
        for path in list_devices():
            try:
                dev = InputDevice(path)
                print(f"  {path}: {dev.name}")
                if "AT Translated Set 2 keyboard" in dev.name:
                    keyboard_path = path
                    dev.close()
                    break
            except Exception as e:
                print(f"Error closing device: {path}, e: {e}")
                continue

        if keyboard_path is None:
            print("No keyboard found!")
            sys.exit(1)

        device = InputDevice(keyboard_path)
        print(f"Using keyboard: {device.name}")
        print("Waiting for keyboard events...")

        # Create an epoll object
        epoll = select.epoll()
        epoll.register(device.fileno(), select.EPOLLIN)
        
        try:
            while True:
                # Check if dora is still running
                if node.next(0.001) is None:
                    break

                events = epoll.poll(0.1)  # 100ms timeout
                if not events:
                    continue

                for event in device.read():
                    print(f"Debug: Raw event - type:{event.type} code:{event.code} value:{event.value}")
                    
                    if event.type == ecodes.EV_KEY:
                        key_event = categorize(event)
                        print(f"Debug: Key event - {key_event}")
                        
                        if event.value == 0:  # Key release
                            if event.code == ecodes.KEY_SPACE:
                                node.send_output("space", null_msg)
                                print("Sent: space")
                            elif event.code == ecodes.KEY_BACKSPACE:
                                node.send_output("backspace", null_msg)
                                print("Sent: backspace")
                            elif event.code == ecodes.KEY_LEFTCTRL:
                                node.send_output("ctrl_l", null_msg)
                                print("Sent: ctrl_l")
                            elif event.code == ecodes.KEY_ESC:
                                print("[Keyboard] Sending STOP signal")
                                node.send_output("esc", null_msg)
                                return
                            elif event.code == ecodes.KEY_LEFTSHIFT:
                                node.send_output("shift_l", null_msg)
                                print("Sent: shift_l")
                            elif event.code == ecodes.KEY_L:
                                node.send_output("letter_l", null_msg)
                                print("Sent: letter_l")

        finally:
            epoll.unregister(device.fileno())
            epoll.close()
            device.close()

    except PermissionError:
        print("Permission denied accessing keyboard device.")
        print("Try running with sudo or add your user to the 'input' group:")
        print("    sudo usermod -a -G input $USER")
        sys.exit(1)
    except Exception as e:
        print(f"Initialization error: {str(e)}")
        print(f"Python version: {sys.version}")
        sys.exit(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received, exiting...")
        sys.exit(0)
    except Exception as e:
        print(f"Fatal error: {str(e)}")
        sys.exit(1)
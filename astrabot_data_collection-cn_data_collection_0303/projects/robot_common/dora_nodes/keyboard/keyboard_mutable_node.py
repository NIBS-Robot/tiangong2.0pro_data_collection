'''
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-30 16:48:18
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-11 01:04:47
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/keyboard/keyboard_mutable_node.py
Description: 
A keyboard node that can be disabled by a disable_keys signal.
This is useful when we need keyboard typing in another node,
while we don't want to trigger the keyboard signals sent by this node.
'''

from pynput import keyboard
from pynput.keyboard import Key, Events
import pyarrow as pa
from dora import Node


def main():
    node = Node()
    null_msg = pa.array([1])
    disable_keys = False
    print("[Keyboard] Keyboard node spinning...")

    with keyboard.Events() as events:
        while True:
            # Get the next Dora event, which may includes disable_keys signal.
            dora_next_event = node.next(0.001)
            # print(f"[Keyboard] Dora next event: {dora_next_event}")
            if dora_next_event is None:
                # Break if dora stopped.
                break
            elif dora_next_event["type"] == "INPUT" \
                    and dora_next_event["id"] == "disable_keys":
                # Get the disable_keys signal.
                disable_keys = bool(dora_next_event["value"].to_numpy()[0])
                print(f"[Keyboard] disable key control: {disable_keys}")
            # except Exception as e:
            #     print(f"[Keyboard] Error: {dora_next_event}")

            # Get keyboard event.
            event = events.get(0.1)
            if event is None:
                # Continue if no keyboard event.
                continue
            if isinstance(event, Events.Release):
                if event.key == Key.esc:
                    # Esc is always on as it is a stop signal.
                    print("[Keyboard] Sending STOP signal to all nodes.")
                    node.send_output("esc", null_msg)
                    break
                if disable_keys:
                    # Skip all the keyboard events except esc if disable_keys is on.
                    continue
                match event.key:
                    case Key.space:
                        node.send_output("space", null_msg)
                    case Key.delete:
                        node.send_output("delete", null_msg)
                    case Key.backspace:
                        node.send_output("backspace", null_msg)
                    case Key.ctrl_r:
                        # print("ctrl_r")
                        node.send_output("ctrl_r", null_msg)
                    case Key.shift_r:
                        # print("shift_r")
                        node.send_output("shift_r", null_msg)
                    case Key.shift_l:
                        # print("shift_r")
                        node.send_output("shift_l", null_msg)
                    case Key.ctrl_l:
                        # print("ctrl_l")
                        node.send_output("ctrl_l", null_msg)
                    case Key.alt_r:
                        # print("alt_r")
                        node.send_output("alt_r", null_msg)
                    case Key.alt_l:
                        # print("alt_l")
                        node.send_output("alt_l", null_msg)
                    case Key.enter:
                        # print("enter")
                        node.send_output("enter", null_msg)


if __name__ == "__main__":
    main()


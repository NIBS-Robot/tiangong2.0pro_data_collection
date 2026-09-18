'''
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-30 16:48:18
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-01-31 23:53:17
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/keyboard/keyboard_r_node.py
Description: 
'''

from pynput import keyboard
from pynput.keyboard import Key, Events
import pyarrow as pa
from dora import Node

node = Node()
null_msg = pa.array([1])
print("[Keyboard] Keyboard node spinning...")
with keyboard.Events() as events:
    while True:
        event = events.get(0.1)
        # if event is not None and isinstance(event, Events.Press):
        #     if event.key == Key.space and space == False:
        #         cursor += 1
        #         node.send_output("space", pa.array([cursor]))
        #         space = True
        if event is not None and isinstance(event, Events.Release):
            if event.key == Key.space:
                node.send_output("space", null_msg)
                # print("space")
            elif event.key == Key.delete:
                node.send_output("delete", null_msg)
            elif event.key == Key.backspace:
                node.send_output("backspace", null_msg)
            elif event.key == Key.ctrl_r:
                # print("ctrl_r")
                node.send_output("ctrl_r", null_msg)
            elif event.key == Key.shift_r:
                # print("shift_r")
                node.send_output("shift_r", null_msg)
            elif event.key == Key.shift_l:
                # print("shift_r")
                node.send_output("shift_l", null_msg)
            elif event.key == Key.ctrl_l:
                # print("ctrl_l")
                node.send_output("ctrl_l", null_msg)
            elif event.key == Key.esc:
                print("[Keyboard] Sending STOP signal to all nodes.")
                node.send_output("esc", null_msg)
                break
            elif event.key == Key.alt_r:
                # print("alt_r")
                node.send_output("alt_r", null_msg)
            elif event.key == Key.alt_l:
                # print("alt_l")
                node.send_output("alt_l", null_msg)
            elif event.key == Key.enter:
                # print("enter")
                node.send_output("enter", null_msg)
            elif event.key == Key.page_up:
                print("page_up")
                node.send_output("page_up", null_msg)
            elif event.key == Key.page_down:
                print("page_down")
                node.send_output("page_down", null_msg)                
        if node.next(0.001) is None:
            break

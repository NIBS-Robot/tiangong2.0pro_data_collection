"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-31 16:23:27
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-15 11:30:39
FilePath: /code/projects/robot_learning/robot_learning/dora_node/keyboard/keyboard_node.py
Description:

"""

from pynput import keyboard
from pynput.keyboard import Key, Events
import pyarrow as pa
from dora import Node
import os
from robot_runtime.dora import (
    DoraNodeChild,
    PythonSource,
    NodeInput,
    TimerOutput,
    NodeOutput,
)


class KeyboardNode(DoraNodeChild):
    def _source(self):
        return PythonSource(module="robot_common.dora_nodes.keyboard.keyboard_node")

    def _inputs(self):
        return [
            NodeInput(name="tick", data_type="timer").with_source(
                TimerOutput(interval="millis/5")
            )
        ]

    def _outputs(self):
        return [
            NodeOutput(name="space"),
            NodeOutput(name="backspace"),
            NodeOutput(name="ctrl_l"),
            NodeOutput(name="esc"),
            NodeOutput(name="shift_l"),
            NodeOutput(name="letter_l"),
        ]


def main():
    node = Node()
    null_msg = pa.array([0])
    print("[Keyboard] Keyboard node spinning...")
    print("My FDs:", len(os.listdir(f"/proc/{os.getpid()}/fd")))

    with keyboard.Events() as events:
        while True:
            # respond to stop signal
            dora_event = node.next(0.01)
            if dora_event is None or dora_event["type"] == "STOP":
                break

            event = events.get(0.01)
            # if event is not None and isinstance(event, Events.Press):
            #     if event.key == keyboard.KeyCode.from_char('l') or event.key == keyboard.KeyCode.from_char('L'):
            #         # print("L pressed")
            #         node.send_output("l_pressed", null_msg)
            # if event.key == Key.space and space == False:
            #     cursor += 1
            #     node.send_output("space", pa.array([cursor]))
            #     space = True
            if event is None:
                continue
            if isinstance(event, Events.Release):
                if event.key == Key.space:
                    node.send_output("space", null_msg)
                    print("space")
                elif event.key == Key.backspace:
                    node.send_output("backspace", null_msg)
                elif event.key == Key.ctrl_l:
                    print("ctrl_l")
                    node.send_output("ctrl_l", null_msg)
                elif event.key == Key.esc:
                    print("[Keyboard] Sending STOP signal to all nodes.")
                    node.send_output("esc", null_msg)
                    break
                elif event.key == Key.shift_l:
                    print("shift_l")
                    node.send_output("shift_l", null_msg)
                elif event.key == keyboard.KeyCode.from_char(
                    "l"
                ) or event.key == keyboard.KeyCode.from_char("L"):
                    print("letter_l")
                    node.send_output("letter_l", null_msg)
                # elif event.key == Key.enter:
                #     print("enter")
                #     node.send_output("enter", pa.array([0]))


if __name__ == "__main__":
    main()

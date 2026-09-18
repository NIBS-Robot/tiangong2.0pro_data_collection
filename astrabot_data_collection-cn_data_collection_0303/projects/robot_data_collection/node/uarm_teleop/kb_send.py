#!/usr/bin/env python3
"""
U-Arm 遥操键盘辅助脚本。
在运行 dora run 的同一终端中执行此脚本，即可将按键转发给 uarm_teleop 节点。

用法:
  python3 kb_send.py

按键:
  A=录制 B=重置Skill Q=终止
  R=成功 F=失败 T=中断 E=纠正 I=抬头 K=低头

注意: X (下一个skill) 和 Y (完成) 已屏蔽，专注录制单个 skill。
"""
import sys
import os
import time
import select
import termios
import tty

CMD_FILE = "/tmp/uarm_kb_cmd"

def main():
    # 检查是否在终端中
    if not sys.stdin.isatty():
        # 尝试打开 /dev/tty
        try:
            fd = open("/dev/tty", "r")
        except OSError:
            print("错误：无法打开终端。请在终端中运行此脚本。")
            sys.exit(1)
    else:
        fd = sys.stdin

    fileno = fd.fileno()
    old = termios.tcgetattr(fileno)
    tty.setraw(fileno)
    print("键盘转发已启动 (按 Q 退出)")
    print("A=录制 B=重置Skill")
    print("R=成功 F=失败 T=中断 E=纠正 I=抬头 K=低头")
    print("-" * 40)

    try:
        while True:
            ready, _, _ = select.select([fd], [], [], 0.1)
            if ready:
                ch = fd.read(1).lower()
                if not ch:
                    continue
                # 写入命令文件
                with open(CMD_FILE, "w") as f:
                    f.write(ch)
                if ch == "q":
                    print("\n退出")
                    break
                print(f"→ 发送: {ch.upper()}", flush=True)
    finally:
        termios.tcsetattr(fileno, termios.TCSANOW, old)
        if fd is not sys.stdin:
            fd.close()

if __name__ == "__main__":
    main()

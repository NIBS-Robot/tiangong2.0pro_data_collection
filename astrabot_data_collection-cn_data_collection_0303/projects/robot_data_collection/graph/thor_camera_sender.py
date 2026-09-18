#!/usr/bin/env python3
"""
Thor 端相机视频流发送程序
在 Thor 机器人/机器上运行，读取指定相机视频流并通过 TCP 外发。
用法: python thor_camera_sender.py [--camera 0] [--port 9999] [--quality 80]
"""

import argparse
import socket
import struct
import sys

import cv2


def main():
    parser = argparse.ArgumentParser(description="Thor 相机视频流发送端")
    parser.add_argument(
        "--camera",
        type=int,
        default=2,
        help="/dev/video2"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9999,
        help="9999 10000 10001",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=80,
        help="80",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="192.168.123.102",
        help="192.168.123.102",
    )
    args = parser.parse_args()

    # 打开相机（支持摄像头索引或路径）
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"错误: 无法打开相机 {args.camera}", file=sys.stderr)
        sys.exit(1)

    # 可选：设置分辨率以控制带宽
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    encode_params = [cv2.IMWRITE_JPEG_QUALITY, max(1, min(100, args.quality))]

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(1)
    print(f"Thor 发送端: 相机 {args.camera}，监听 {args.host}:{args.port}，等待客户端连接...")

    conn = None
    try:
        while True:
            conn, addr = server.accept()
            print(f"客户端已连接: {addr}")
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        print("读取帧失败", file=sys.stderr)
                        break
                    _, jpeg = cv2.imencode(".jpg", frame, encode_params)
                    data = jpeg.tobytes()
                    # 协议: 4 字节大端表示长度 + 数据
                    conn.sendall(struct.pack(">I", len(data)))
                    conn.sendall(data)
            except (BrokenPipeError, ConnectionResetError, OSError) as e:
                print(f"连接断开: {e}")
            finally:
                if conn is not None:
                    conn.close()
    except KeyboardInterrupt:
        print("\n已退出")
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        server.close()
        cap.release()


if __name__ == "__main__":
    main()

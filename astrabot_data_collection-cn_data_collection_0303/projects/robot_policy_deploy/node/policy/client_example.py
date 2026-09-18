#!/usr/bin/env python
"""推理服务器示例客户端。

用法:
    python client_example.py \
        --task "Pick up the red cube" \
        --head /path/to/head.jpg \
        --left_wrist /path/to/left.jpg \
        --right_wrist /path/to/right.jpg \
        --state "[0.1, 0.2, ...]"          # 可选, 不传则用全零

相机参数均可省略, 省略的相机将在服务器端被屏蔽(mask);
也可用 --disabled_cameras left_wrist 显式屏蔽某一路。
"""
import argparse
import base64
import io
import json
import sys

import requests
from PIL import Image


def image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read()
    # 验证是合法图片, 非 JPEG/PNG 自动转成 JPEG
    try:
        Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        print(f"无法读取图片 {path}: {exc}", file=sys.stderr)
        sys.exit(1)
    return base64.b64encode(raw).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="发送推理请求")
    parser.add_argument("--url", default="http://127.0.0.1:4320")
    parser.add_argument("--task", required=True, help="任务文本")
    parser.add_argument("--head", default=None, help="头部相机图像路径(可省略)")
    parser.add_argument("--left_wrist", default=None, help="左腕相机图像路径(可省略)")
    parser.add_argument("--right_wrist", default=None, help="右腕相机图像路径(可省略)")
    parser.add_argument("--disabled_cameras", default=None, help="显式屏蔽的相机, 逗号分隔, 如 head,left_wrist")
    parser.add_argument("--state", default=None, help="34 维关节状态的 JSON 数组")
    args = parser.parse_args()

    if args.state:
        state = json.loads(args.state)
    else:
        state = [0.0] * 34
    if len(state) != 34:
        print(f"state 长度必须为 34, 实际为 {len(state)}", file=sys.stderr)
        sys.exit(1)

    images = {
        cam: image_to_base64(path)
        for cam, path in (
            ("head", args.head),
            ("left_wrist", args.left_wrist),
            ("right_wrist", args.right_wrist),
        )
        if path
    }
    if not images:
        print("至少需要提供一路相机图像", file=sys.stderr)
        sys.exit(1)

    payload = {
        "task": args.task,
        "state": state,
        "images": images,
    }
    if args.disabled_cameras:
        payload["disabled_cameras"] = [
            cam.strip() for cam in args.disabled_cameras.split(",") if cam.strip()
        ]

    resp = requests.post(f"{args.url}/infer", json=payload, timeout=120)
    resp.raise_for_status()
    result = resp.json()
    print(f"推理耗时: {result['inference_time_ms']} ms")
    print(f"动作(20 维): {result['action']}")
    print(f"动作块长度: {len(result['action_chunk'])}")


if __name__ == "__main__":
    main()

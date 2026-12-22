#!/usr/bin/env python3
"""Launch policy inference with human-correction data collection."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRAPH = HERE / "graph" / "tiangong2pro_policy_data_collection.yaml"
LEROBOT_SRC = Path(os.environ.get("LEROBOT_SRC", "/root/lerobot/src")).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Start Tiangong 2 Pro policy inference and intervention recording. "
            "The policy server must already be running."
        )
    )
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--server-address", required=True)
    parser.add_argument("--pretrained-name-or-path", required=True)
    parser.add_argument("--policy-type", default="smolvla")
    parser.add_argument("--policy-device", default="cuda")
    parser.add_argument("--actions-per-chunk", type=int, default=50)
    parser.add_argument("--chunk-size-threshold", type=float, default=0.7)
    parser.add_argument(
        "--aggregate-fn-name",
        choices=("weighted_average", "latest_only", "average", "conservative"),
        default="weighted_average",
    )
    parser.add_argument("--fps", type=int, default=15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if not args.task.strip():
        raise SystemExit("--task cannot be empty")
    dataset_root = args.dataset_root.expanduser().resolve()
    if dataset_root.exists():
        raise SystemExit(f"Refusing to reuse an existing dataset root: {dataset_root}")
    if not (
        LEROBOT_SRC / "lerobot" / "async_inference" / "collection_worker.py"
    ).is_file():
        raise SystemExit(
            f"LeRobot source was not found at {LEROBOT_SRC}; set LEROBOT_SRC to the LeRobot checkout."
        )
    dora_bin = shutil.which("dora")
    if dora_bin is None:
        raise SystemExit(
            "`dora` is not on PATH. Activate the collection environment first."
        )
    if importlib.util.find_spec("grpc") is None:
        raise SystemExit(
            "grpcio is missing from this Python environment. Run `uv sync` in the "
            "data-collection environment before launching."
        )

    env = os.environ.copy()
    env.update(
        {
            "LEROBOT_SRC": str(LEROBOT_SRC),
            "POLICY_DATASET_ROOT": str(dataset_root),
            "POLICY_TASK": args.task,
            "POLICY_SERVER_ADDRESS": args.server_address,
            "POLICY_PRETRAINED_NAME_OR_PATH": args.pretrained_name_or_path,
            "POLICY_TYPE": args.policy_type,
            "POLICY_DEVICE": args.policy_device,
            "POLICY_ACTIONS_PER_CHUNK": str(args.actions_per_chunk),
            "POLICY_CHUNK_SIZE_THRESHOLD": str(args.chunk_size_threshold),
            "POLICY_AGGREGATE_FN": args.aggregate_fn_name,
            "POLICY_COLLECTION_FPS": str(args.fps),
        }
    )
    os.execvpe(dora_bin, [dora_bin, "run", str(GRAPH)], env)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Launch policy inference with human-correction data collection."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRAPH = HERE / "graph" / "tiangong2pro_policy_data_collection.yaml"
LEROBOT_SRC = Path(os.environ.get("LEROBOT_SRC", "/root/lerobot/src")).resolve()
POLICY_CODEBASE_VERSION = "v2.0"
POLICY_DATASET_FEATURES = {
    "observation_images_head": (480, 640, 3),
    "observation_images_left_wrist": (480, 640, 3),
    "observation_images_right_wrist": (480, 640, 3),
    "observation_states_joint_angle_left": (7,),
    "observation_states_joint_angle_right": (7,),
    "observation_states_joint_angle_head": (3,),
    "observation_states_ee_pose_left": (9,),
    "observation_states_ee_pose_right": (9,),
    "observation_states_gripper_left": (1,),
    "observation_states_gripper_right": (1,),
    "action_left": (10,),
    "action_right": (10,),
    "action_source": (1,),
}


def validate_dataset_root(dataset_root: Path, fps: int) -> bool:
    """Return True when resuming a compatible policy dataset."""
    if not dataset_root.exists():
        return False
    if not dataset_root.is_dir():
        raise ValueError(f"Dataset root exists but is not a directory: {dataset_root}")

    meta_dir = dataset_root / "meta"
    info_path = meta_dir / "info.json"
    episodes_path = meta_dir / "episodes.jsonl"
    if not info_path.is_file():
        raise ValueError(
            f"Existing directory is not a valid dataset: missing {info_path}"
        )
    if not episodes_path.is_file():
        raise ValueError(
            f"Existing directory is not a valid dataset: missing {episodes_path}"
        )

    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read dataset metadata {info_path}: {exc}") from exc
    if not isinstance(info, dict):
        raise TypeError(f"Dataset metadata must be a JSON object: {info_path}")
    if info.get("codebase_version") != POLICY_CODEBASE_VERSION:
        raise ValueError(
            f"Unsupported dataset version: {info.get('codebase_version')!r}; "
            f"expected {POLICY_CODEBASE_VERSION!r}"
        )
    if info.get("robot_type") != "tiangong2pro":
        raise ValueError(
            f"Dataset robot_type must be 'tiangong2pro', got {info.get('robot_type')!r}"
        )
    if info.get("fps") != fps:
        raise ValueError(
            f"Dataset fps is {info.get('fps')!r}, but --fps is {fps}; "
            "pass the matching --fps to resume it"
        )

    features = info.get("features")
    if not isinstance(features, dict):
        raise TypeError(f"Dataset metadata has no valid features mapping: {info_path}")
    for name, expected_shape in POLICY_DATASET_FEATURES.items():
        if name not in features:
            raise ValueError(f"Existing dataset is missing required feature {name!r}")
        feature = features[name]
        if not isinstance(feature, dict):
            raise TypeError(f"Feature {name!r} metadata must be a JSON object")
        if tuple(feature.get("shape", ())) != expected_shape:
            raise ValueError(
                f"Feature {name!r} has shape {feature.get('shape')!r}; "
                f"expected {list(expected_shape)!r}"
            )
    if features["action_source"].get("dtype") != "uint8":
        raise ValueError(
            "Existing dataset feature 'action_source' must have dtype 'uint8'"
        )

    try:
        lines = episodes_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read {episodes_path}: {exc}") from exc
    episode_indices: list[int] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            episode = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {episodes_path}:{line_number}: {exc}"
            ) from exc
        if not isinstance(episode, dict):
            raise TypeError(f"Invalid episode record in {episodes_path}:{line_number}")
        episode_index = episode.get("episode_index")
        episode_length = episode.get("length")
        if (
            not isinstance(episode_index, int)
            or isinstance(episode_index, bool)
            or episode_index < 0
        ):
            raise ValueError(f"Invalid episode_index in {episodes_path}:{line_number}")
        if (
            not isinstance(episode_length, int)
            or isinstance(episode_length, bool)
            or episode_length <= 0
        ):
            raise ValueError(f"Invalid episode length in {episodes_path}:{line_number}")
        episode_indices.append(episode_index)
    if not episode_indices:
        raise ValueError(f"Existing dataset contains no episodes: {episodes_path}")
    if len(episode_indices) != len(set(episode_indices)):
        raise ValueError(
            f"Existing dataset contains duplicate episode indices: {episodes_path}"
        )

    chunks_size = info.get("chunks_size")
    data_path = info.get("data_path")
    if (
        not isinstance(chunks_size, int)
        or chunks_size <= 0
        or not isinstance(data_path, str)
    ):
        raise ValueError(
            f"Dataset metadata has invalid data path configuration: {info_path}"
        )
    for episode_index in episode_indices:
        try:
            relative_path = data_path.format(
                episode_chunk=episode_index // chunks_size,
                episode_index=episode_index,
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"Invalid dataset data_path template: {data_path!r}"
            ) from exc
        if not (dataset_root / relative_path).is_file():
            raise ValueError(
                f"Existing dataset is missing episode data file: {relative_path}"
            )
    return True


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
    try:
        resuming = validate_dataset_root(dataset_root, args.fps)
    except (TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    if resuming:
        print(f"[policy_collection] Resuming dataset: {dataset_root}")
    else:
        print(f"[policy_collection] Creating dataset: {dataset_root}")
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

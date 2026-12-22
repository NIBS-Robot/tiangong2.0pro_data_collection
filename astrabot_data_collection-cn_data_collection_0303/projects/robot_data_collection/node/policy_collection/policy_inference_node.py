"""Dora adapter for the robot-independent policy inference worker."""

from __future__ import annotations

import os
import pickle  # nosec
import sys
from pathlib import Path
from typing import Any

import dora
import pyarrow as pa

LEROBOT_SRC = Path(os.environ.get("LEROBOT_SRC", "/root/lerobot/src")).resolve()
if str(LEROBOT_SRC) not in sys.path:
    sys.path.insert(0, str(LEROBOT_SRC))

try:
    from lerobot.async_inference.collection_worker import (  # type: ignore
        CollectionPolicyWorker,
        CollectionWorkerConfig,
    )
except ImportError as exc:
    raise ImportError(
        f"Unable to import the LeRobot collection worker from {LEROBOT_SRC}. "
        "Set LEROBOT_SRC and install the worker's grpcio dependency in the active environment."
    ) from exc


def _decode(event: dict[str, Any]) -> Any:
    value = event["value"]
    try:
        raw = value[0].as_py()
    except (AttributeError, IndexError, TypeError):
        raw = value.to_pylist()[0]
    return pickle.loads(raw)  # nosec


def _send_pickled(node: dora.Node, output: str, value: dict[str, Any]) -> None:
    node.send_output(output, pa.array([pickle.dumps(value)], type=pa.binary()))


def main() -> None:
    width = int(os.environ.get("POLICY_IMAGE_WIDTH", "640"))
    height = int(os.environ.get("POLICY_IMAGE_HEIGHT", "480"))
    config = CollectionWorkerConfig(
        server_address=os.environ["POLICY_SERVER_ADDRESS"],
        task=os.environ["POLICY_TASK"],
        policy_type=os.environ["POLICY_TYPE"],
        pretrained_name_or_path=os.environ["POLICY_PRETRAINED_NAME_OR_PATH"],
        policy_device=os.environ.get("POLICY_DEVICE", "cuda"),
        actions_per_chunk=int(os.environ.get("POLICY_ACTIONS_PER_CHUNK", "50")),
        chunk_size_threshold=float(
            os.environ.get("POLICY_CHUNK_SIZE_THRESHOLD", "0.7")
        ),
        aggregate_fn_name=os.environ.get("POLICY_AGGREGATE_FN", "weighted_average"),
        camera_shapes=(
            ("head", (height, width, 3)),
            ("left_wrist", (height, width, 3)),
            ("right_wrist", (height, width, 3)),
        ),
    )
    worker = CollectionPolicyWorker(config)
    worker.start()
    node = dora.Node()

    def forward_status() -> None:
        while (fault := worker.pop_fault()) is not None:
            node.send_output("policy_fault", pa.array([fault]))

    try:
        for event in node:
            if event["type"] != "INPUT":
                continue
            event_id = event["id"]
            if event_id == "policy_command":
                command = _decode(event)
                action = command.get("action")
                if action == "start":
                    worker.begin_epoch(int(command["epoch"]))
                elif action == "cancel":
                    worker.cancel_epoch(command.get("cancelled_epoch"))
            elif event_id == "observation_frame":
                frame = _decode(event)
                epoch = int(frame["epoch"])
                timestep = worker.submit_observation(epoch, frame["observation"])
                if timestep is not None:
                    node.send_output(
                        "policy_observation_ack", pa.array([epoch], type=pa.int64())
                    )
                action = worker.pop_action()
                if action is not None:
                    _send_pickled(node, "policy_action", action)
            forward_status()
    finally:
        worker.stop()


if __name__ == "__main__":
    main()

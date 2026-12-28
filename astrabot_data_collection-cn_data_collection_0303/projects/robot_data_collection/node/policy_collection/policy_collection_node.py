"""Sole robot owner and recorder for policy/intervention data collection.

The node combines the physical controller, action-source arbitration, frame
snapshotting and dataset writes in one process.  The inference worker exchanges
Dora messages with this node and never creates a ROS controller of its own.
"""

from __future__ import annotations

import json
import os
import pickle  # nosec
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import dora
import numpy as np
import pyarrow as pa
import rclpy
from std_msgs.msg import Float64, String

THIS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = THIS_DIR.parents[1]
PROJECTS_DIR = PROJECT_DIR.parent
for path in (PROJECT_DIR, PROJECTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from robot_common.dora_nodes.tiangong2pro.robot_control_tiangong2pro import (
    Tiangong2ProRobotController,
)
from robot_common.skills.skill_metadata import SkillMetadata
from robot_data_collection.common.dataset_recorders import (
    LeRobotDatasetRecorder,
)
from robot_data_collection.node.policy_collection.action_math import (
    ARM_DIM,
    GRIPPER_INDEX,
    ActionSafetyLimiter,
    RobotClientGripperController,
    SafetyLimits,
    action_from_state,
    action_to_reference_payload,
    settled_state_error,
    validate_action,
)
from robot_data_collection.node.policy_collection.camera import normalize_camera_image
from robot_data_collection.node.policy_collection.runtime import (
    ActionSource,
    ControlMode,
    ControlRuntime,
    PolicyCommand,
    SegmentTracker,
)

CAMERA_KEYS = (
    "observation_images_head",
    "observation_images_left_wrist",
    "observation_images_right_wrist",
)
CAMERA_MODEL_NAMES = {
    "observation_images_head": "head",
    "observation_images_left_wrist": "left_wrist",
    "observation_images_right_wrist": "right_wrist",
}
GRIPPER_TRIGGER_PRESS_THRESHOLD = Tiangong2ProRobotController.GRIPPER_OPEN_THRESHOLD
GRIPPER_TRIGGER_RELEASE_THRESHOLD = Tiangong2ProRobotController.GRIPPER_CLOSE_THRESHOLD
GRIPPER_STATE_THRESHOLD = 0.5
RESET_HOLD_SECONDS = 1.0
MPC_REFERENCE_TIMEOUT_SECONDS = 2.0  # tiangong2pro_controller.cpp referenceCallback
MPC_REFERENCE_WAIT_MARGIN_SECONDS = 0.2


def _arrow_value(event: dict[str, Any]) -> Any:
    value = event["value"]
    try:
        return value[0].as_py()
    except (AttributeError, IndexError, TypeError):
        return value.to_pylist()[0]


def _decode_pickle(event: dict[str, Any]) -> Any:
    return pickle.loads(_arrow_value(event))  # nosec


def _bool_pressed(event: dict[str, Any]) -> bool:
    value = _arrow_value(event)
    if isinstance(value, (list, np.ndarray)):
        return bool(np.asarray(value).reshape(-1)[0])
    return bool(value)


def _resolve_initial_skill(
    skill_ids: list[str], skill_library: str | Path
) -> tuple[str, str]:
    if not skill_ids:
        raise ValueError("Skill config must define at least one skill")
    configured_skill_id = skill_ids[0]
    metadata = SkillMetadata.from_yaml(
        Path(skill_library) / f"{configured_skill_id}.yaml"
    )
    if metadata.skill_id != configured_skill_id:
        raise ValueError(
            f"Skill metadata id {metadata.skill_id!r} does not match "
            f"configured id {configured_skill_id!r}"
        )
    return metadata.skill_id, metadata.get_minimal_prompt()


class PolicyCollectionNode:
    def __init__(self) -> None:
        self.task = os.environ.get("POLICY_TASK", "").strip()
        if not self.task:
            raise ValueError("POLICY_TASK must be set for policy data collection")
        self.dataset_root = os.environ.get("POLICY_DATASET_ROOT", "").strip()
        if not self.dataset_root:
            raise ValueError("POLICY_DATASET_ROOT must be set")
        self.fps = int(os.environ.get("POLICY_COLLECTION_FPS", "15"))
        self.image_height = int(os.environ.get("POLICY_IMAGE_HEIGHT", "480"))
        self.image_width = int(os.environ.get("POLICY_IMAGE_WIDTH", "640"))
        self.image_max_age = float(os.environ.get("POLICY_IMAGE_MAX_AGE", "0.5"))
        self.settle_timeout = float(os.environ.get("POLICY_SETTLE_TIMEOUT", "5.0"))
        self.settle_ticks_required = int(os.environ.get("POLICY_SETTLE_TICKS", "3"))
        self.settle_position_tolerance = float(
            os.environ.get("POLICY_SETTLE_POSITION_TOLERANCE", "0.015")
        )
        self.settle_rotation_tolerance = float(
            os.environ.get("POLICY_SETTLE_ROTATION_TOLERANCE", "0.08")
        )
        limits = SafetyLimits(
            max_position_delta_m=float(
                os.environ.get("POLICY_MAX_POSITION_DELTA_M", "0.05")
            ),
            max_rotation_delta_rad=float(
                os.environ.get("POLICY_MAX_ROTATION_DELTA_RAD", "0.17")
            ),
        )
        self.runtime = ControlRuntime(
            policy_timeout_s=float(os.environ.get("POLICY_ACTION_TIMEOUT", "5.0"))
        )
        self.segments = SegmentTracker()
        self.safety_limits = limits

        if not rclpy.ok():
            rclpy.init()
        self.robot = Tiangong2ProRobotController(
            robot_type="tiangong2pro", enable_filter=False
        )
        self.robot.setup()
        self.node = dora.Node()

        task_id = os.environ.get("POLICY_TASK_ID", "tiangong2pro:policy_collection")
        skill_config = os.environ.get(
            "POLICY_SKILL_CONFIG",
            str(PROJECT_DIR / "config" / "tiangong2pro" / "tiangong2pro_test.yaml"),
        )
        skill_library = os.environ.get(
            "POLICY_SKILL_LIBRARY",
            str(
                PROJECTS_DIR
                / "robot_planning"
                / "skill"
                / "skill_library"
                / "tiangong2pro"
            ),
        )
        self.recorder = LeRobotDatasetRecorder(
            robot_type="tiangong2pro",
            root=self.dataset_root,
            use_videos=bool(int(os.environ.get("POLICY_USE_VIDEOS", "1"))),
            image_writer_threads=int(
                os.environ.get("POLICY_IMAGE_WRITER_THREADS", "8")
            ),
            video_encode_method=os.environ.get("POLICY_VIDEO_ENCODE_METHOD", "imageio"),
            skill_config_path=skill_config,
            skill_library_path=skill_library,
            send_instruction=False,
            task_id=task_id,
            fps=self.fps,
            repo_id=os.environ.get("POLICY_REPO_ID", "dataset/policy_collection"),
            live_upload=False,
            include_action_source=True,
            use_root_for_new_dataset=True,
        )
        self.initial_skill_id, self.initial_skill_instruction = _resolve_initial_skill(
            self.recorder.skill_ids, skill_library
        )
        self.recorder.set_current_skill(
            self.initial_skill_id, self.initial_skill_instruction
        )

        self.images: dict[str, np.ndarray] = {}
        self.image_received_at: dict[str, float] = {}
        self.teleop: dict[str, tuple[np.ndarray, bool, float]] = {}
        self.policy_actions: deque[dict[str, Any]] = deque(maxlen=512)
        self.policy_faults: deque[str] = deque(maxlen=32)
        self.policy_acks: deque[int] = deque(maxlen=32)
        self.limiter: ActionSafetyLimiter | None = None
        self.model_gripper = RobotClientGripperController()
        self.applied_action: np.ndarray | None = None
        self.frozen_left_pose: np.ndarray | None = None
        self.last_state: dict[str, Any] | None = None
        self.pending_start = False
        self.pending_finalize: tuple[str, str, bool] | None = None
        self.waiting_for_settle = False
        self.settle_since: float | None = None
        self.settled_ticks = 0
        self.settle_previous_action: np.ndarray | None = None
        self.rebase_human_origin = False
        self.human_gripper_session = False
        self.human_gripper: dict[str, dict[str, bool | float | None]] = {}
        self._human_action_requested = False
        self._human_pose_active = False
        self.reset_button_down = False
        self.reset_button_pressed_at: float | None = None
        self.reference_publish_paused = False
        self.last_reference_publish_at: float | None = None
        self.should_exit = False
        self.last_status = ""

    def _send_pickled(self, output: str, value: dict[str, Any]) -> None:
        self.node.send_output(output, pa.array([pickle.dumps(value)], type=pa.binary()))

    def _send_policy_command(self, command: PolicyCommand | None) -> None:
        if command is not None:
            self._send_pickled("policy_command", command.to_dict())

    def _on_button(self, event_id: str, event: dict[str, Any]) -> None:
        if not _bool_pressed(event):
            return
        if event_id == "record_toggle":
            if self.runtime.mode is ControlMode.IDLE:
                self.pending_start = True
        elif event_id == "pause":
            self._request_pause("operator_pause")
        elif event_id == "resume":
            update = self.runtime.request_resume(time.monotonic())
            self._send_policy_command(update.command)
            if update.command is not None:
                self.human_gripper_session = False
                self.waiting_for_settle = True
                self.settle_since = time.monotonic()
                self.settled_ticks = 0
                self.settle_previous_action = None
        elif event_id in ("status_smooth", "status_corrected"):
            if self.runtime.episode_active and self.pending_finalize is None:
                self.pending_finalize = ("success", event_id, False)
        elif event_id == "status_fail":
            if self.runtime.episode_active and self.pending_finalize is None:
                self.pending_finalize = ("fail", "operator_fail", False)
        elif event_id == "status_abort":
            if self.runtime.episode_active and self.pending_finalize is None:
                self.pending_finalize = ("abort", "operator_abort", False)
        elif event_id == "terminate":
            if self.runtime.episode_active:
                self.pending_finalize = ("abort", "terminate_signal", True)
            else:
                self.should_exit = True

    def _request_pause(self, reason: str) -> None:
        update = self.runtime.request_pause(reason)
        self._send_policy_command(update.command)
        self.waiting_for_settle = False
        self.rebase_human_origin = (
            update.command is not None or self.runtime.episode_active
        )

    def _reset_allowed(self) -> bool:
        return (
            self.runtime.mode is ControlMode.IDLE
            and not self.runtime.episode_active
            and not self.recorder.episode_start
            and not self.recorder.pending_save_episode
            and not self.pending_start
            and self.pending_finalize is None
        )

    def _handle_reset_button(self, pressed: bool, now: float) -> None:
        if pressed:
            if not self.reset_button_down:
                self.reset_button_down = True
                self.reset_button_pressed_at = now
                self.reference_publish_paused = self._reset_allowed()
            return
        if not self.reset_button_down:
            return
        pressed_at = self.reset_button_pressed_at
        self.reset_button_down = False
        self.reset_button_pressed_at = None
        if pressed_at is None or now - pressed_at < RESET_HOLD_SECONDS:
            self.reference_publish_paused = False
            return
        self._reset_to_initial()

    def _wait_for_mpc_reference_timeout(self) -> None:
        now = time.monotonic()
        if self.last_reference_publish_at is None:
            remaining = (
                MPC_REFERENCE_TIMEOUT_SECONDS + MPC_REFERENCE_WAIT_MARGIN_SECONDS
            )
        else:
            deadline = (
                self.last_reference_publish_at
                + MPC_REFERENCE_TIMEOUT_SECONDS
                + MPC_REFERENCE_WAIT_MARGIN_SECONDS
            )
            remaining = deadline - now
        if remaining > 0.0:
            print(
                f"[policy_collection] Waiting {remaining:.2f}s for MPC reference timeout",
                flush=True,
            )
            time.sleep(remaining)

    def _reset_to_initial(self) -> None:
        if not self._reset_allowed():
            self.reference_publish_paused = False
            print(
                "[policy_collection] Reset ignored: episode is not idle",
                flush=True,
            )
            return
        self.reference_publish_paused = True
        try:
            self._wait_for_mpc_reference_timeout()
            print("[policy_collection] Resetting robot and skill", flush=True)
            self.robot.reset()
        except Exception as exc:  # noqa: BLE001 - reset failure must not kill collection
            self.reference_publish_paused = False
            print(f"[policy_collection] Reset failed: {exc}", flush=True)
            return
        self.limiter = None
        self.model_gripper.reset()
        self.applied_action = None
        self.frozen_left_pose = None
        self.last_state = None
        self.segments.reset()
        self.policy_actions.clear()
        self.policy_faults.clear()
        self.policy_acks.clear()
        self.teleop.clear()
        self.rebase_human_origin = False
        self.human_gripper_session = False
        self.human_gripper = {}
        self._human_action_requested = False
        self.waiting_for_settle = False
        self.settle_since = None
        self.settled_ticks = 0
        self.settle_previous_action = None
        self.pending_start = False
        self.recorder.set_current_skill(
            self.initial_skill_id, self.initial_skill_instruction
        )
        self.reference_publish_paused = False
        print(
            f"[policy_collection] Reset complete skill={self.initial_skill_id}",
            flush=True,
        )

    def _start_episode(self, now: float) -> None:
        assert self.last_state is not None
        self.reference_publish_paused = False
        self.reset_button_down = False
        self.reset_button_pressed_at = None
        self.recorder.set_current_skill(
            self.initial_skill_id, self.initial_skill_instruction
        )
        started = self.recorder.toggle_recording()
        if not started:
            raise RuntimeError("Recorder refused to start a new episode")
        self.pending_start = False
        self.segments.reset()
        self.frozen_left_pose = action_from_state(self.last_state)[
            :GRIPPER_INDEX
        ].copy()
        update = self.runtime.begin_episode(now)
        self._send_policy_command(update.command)
        self.waiting_for_settle = False
        self.rebase_human_origin = False
        self.human_gripper_session = False

    def _begin_finalize(self) -> None:
        assert self.pending_finalize is not None
        outcome, reason, stop_after = self.pending_finalize
        update = self.runtime.begin_finalize(reason)
        self._send_policy_command(update.command)
        self.waiting_for_settle = False
        self.human_gripper_session = False
        stopped = not self.recorder.toggle_recording()
        if not stopped:
            raise RuntimeError("Recorder did not stop the active episode")
        quality = (
            "abort"
            if outcome == "abort"
            else (
                "fail"
                if outcome == "fail"
                else ("corrected" if self.runtime.has_human_correction else "smooth")
            )
        )
        metadata = {
            "task": self.task,
            "policy_type": os.environ.get("POLICY_TYPE", "unknown"),
            "pretrained_name_or_path": os.environ.get(
                "POLICY_PRETRAINED_NAME_OR_PATH", "unknown"
            ),
            "policy_server_address": os.environ.get("POLICY_SERVER_ADDRESS", "unknown"),
            "collection_outcome": outcome,
            "control_segments": self.segments.snapshot(),
            "action_source_definition": {
                "0": "model_inference",
                "1": "human",
                "2": "hold",
                "3": "system",
            },
            "policy_interactions": self.runtime.policy_intervention_count,
        }
        self.recorder.save_episode(quality, add_meta=metadata)
        self.runtime.finish_finalize()
        self.limiter = None
        self.applied_action = None
        self.frozen_left_pose = None
        self.rebase_human_origin = True
        print(
            f"[policy_collection] episode finalized outcome={outcome} quality={quality} "
            f"frames={self.segments.frame_count} segments={len(metadata['control_segments'])}",
            flush=True,
        )
        self.pending_finalize = None
        if stop_after:
            self.should_exit = True

    def _record_current_frame(self) -> None:
        if (
            not self.runtime.episode_active
            or self.runtime.source not in (ActionSource.MODEL, ActionSource.HUMAN)
            or (
                self.runtime.source == ActionSource.HUMAN
                and not self._human_action_requested
            )
            or self.last_state is None
            or self.applied_action is None
        ):
            return
        if any(key not in self.images for key in CAMERA_KEYS):
            return
        obs = self._record_observation(
            self.last_state, self.applied_action, self.images
        )
        source = self.runtime.source
        self.recorder.add_frame_with_source(obs, int(source))
        self.segments.add(source, self.runtime.active_policy_epoch, self.runtime.reason)

    @staticmethod
    def _record_observation(
        state: dict[str, Any], action: np.ndarray, images: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        obs: dict[str, np.ndarray] = {
            **{key: np.asarray(value).reshape(-1) for key, value in images.items()},
            "observation_states_joint_angle_left": np.asarray(
                state["joint_angle_l"], dtype=np.float32
            ),
            "observation_states_joint_angle_right": np.asarray(
                state["joint_angle_r"], dtype=np.float32
            ),
            "observation_states_joint_angle_head": np.asarray(
                state["joint_angle_head"], dtype=np.float32
            ),
            "observation_states_ee_pose_left": np.asarray(
                state["ee_pose_l"], dtype=np.float32
            ),
            "observation_states_ee_pose_right": np.asarray(
                state["ee_pose_r"], dtype=np.float32
            ),
            "observation_states_gripper_left": np.asarray(
                [state["gripper_l"]], dtype=np.float32
            ),
            "observation_states_gripper_right": np.asarray(
                [state["gripper_r"]], dtype=np.float32
            ),
            "action_left": action[:ARM_DIM].astype(np.float32),
            "action_right": action[ARM_DIM:].astype(np.float32),
        }
        return {key: value.reshape(-1) for key, value in obs.items()}

    def _model_observation(self, state: dict[str, Any]) -> dict[str, Any]:
        observation: dict[str, Any] = {}
        for key, model_name in CAMERA_MODEL_NAMES.items():
            observation[model_name] = np.asarray(self.images[key])
        for side, joint_key, pose_key, gripper_key in (
            ("left", "joint_angle_l", "ee_pose_l", "gripper_l"),
            ("right", "joint_angle_r", "ee_pose_r", "gripper_r"),
        ):
            joints = np.asarray(state[joint_key]).reshape(-1)
            pose = np.asarray(state[pose_key]).reshape(-1)
            for index, value in enumerate(joints):
                observation[f"observation_states_joint_angle_{side}.j{index}"] = float(
                    value
                )
            for index, value in enumerate(pose):
                observation[f"observation_states_ee_pose_{side}.e{index}"] = float(
                    value
                )
            observation[f"observation_states_gripper_{side}"] = float(
                state[gripper_key]
            )
        return observation

    def _publish_action(
        self, action: np.ndarray, publish_reference: bool = True
    ) -> None:
        if publish_reference and not self.reference_publish_paused:
            payload = action_to_reference_payload(action)
            message = String()
            message.data = json.dumps(payload)
            publisher = self.robot.pub_dict.get("action")
            if publisher is not None:
                publisher.publish(message)
                self.last_reference_publish_at = time.monotonic()
        for side, index in (("left", 9), ("right", 19)):
            gripper_publisher = self.robot.pub_dict.get(f"{side}_gripper")
            if gripper_publisher is not None:
                gripper = Float64()
                gripper.data = float(action[index])
                gripper_publisher.publish(gripper)

    def _ensure_human_gripper_session(self) -> None:
        if self.human_gripper_session:
            return
        self.human_gripper_session = True
        self.human_gripper = {
            side: {"armed": False, "command": None} for side in ("left", "right")
        }

    def _update_human_gripper_trigger(self, side: str, raw: np.ndarray) -> None:
        if self.applied_action is None:
            return
        offset = 0 if side == "left" else ARM_DIM
        state = self.human_gripper[side]
        trigger = float(np.clip(raw[7], 0.0, 1.0))
        if trigger > GRIPPER_TRIGGER_PRESS_THRESHOLD:
            state["armed"] = True
        elif state["armed"] and trigger < GRIPPER_TRIGGER_RELEASE_THRESHOLD:
            state["armed"] = False
            if state["command"] is None:
                current = float(self.applied_action[offset + GRIPPER_INDEX])
                state["command"] = 0.0 if current >= GRIPPER_STATE_THRESHOLD else 1.0
            else:
                state["command"] = 1.0 - float(state["command"])

    def _human_target(self) -> np.ndarray | None:
        self._human_pose_active = False
        if (
            not self.runtime.allow_manual_control()
            or self.applied_action is None
            or self.last_state is None
        ):
            return None
        now = time.monotonic()
        if self.rebase_human_origin:
            for side in ("left", "right"):
                self.robot.set_new_origin(side)
            self.rebase_human_origin = False
        self._ensure_human_gripper_session()
        measured = action_from_state(self.last_state)
        target = self.applied_action.copy()
        human_action_requested = False
        for side, offset in (("left", 0), ("right", ARM_DIM)):
            gripper_index = offset + GRIPPER_INDEX
            current_gripper = float(self.applied_action[gripper_index])
            latched = self.human_gripper[side]["command"]
            desired_gripper = float(latched) if latched is not None else current_gripper
            if not np.isclose(desired_gripper, current_gripper):
                human_action_requested = True
            target[gripper_index] = desired_gripper
            self.robot.gripper_state[side]["cmd"] = desired_gripper

            if side == "left" and self.frozen_left_pose is not None:
                target[offset:gripper_index] = self.frozen_left_pose
                self.robot.set_new_origin(side)
                continue

            teleop = self.teleop.get(side)
            teleop_valid = False
            if teleop is not None:
                raw, valid, received_at = teleop
                teleop_valid = (
                    valid
                    and now - received_at <= 0.25
                    and raw.shape[0] >= 8
                    and np.all(np.isfinite(raw))
                )
            if teleop_valid:
                converted = self.robot.abs_quat_to_rot6d(
                    raw,
                    side,
                    return_raw=True,
                    return_filtered=False,
                )["raw_vr_data"]
                target[offset : offset + ARM_DIM] = np.asarray(
                    converted, dtype=np.float64
                )
                target[gripper_index] = desired_gripper
                human_action_requested = True
                self._human_pose_active = True
                continue

            # Keep the measured pose as the target on release; _tick suppresses
            # /reference/pose while neither arm has a valid enable trigger.
            self.robot.set_new_origin(side)
            target[offset:gripper_index] = measured[offset:gripper_index]
            if self.limiter is not None:
                self.limiter.current[offset:gripper_index] = measured[
                    offset:gripper_index
                ]

        self._human_action_requested = human_action_requested
        return target

    def _images_fresh(self, now: float) -> bool:
        if any(key not in self.images for key in CAMERA_KEYS):
            return False
        return all(
            now - self.image_received_at.get(key, -float("inf")) <= self.image_max_age
            for key in CAMERA_KEYS
        )

    def _policy_action_for_tick(self, now: float) -> np.ndarray | None:
        while self.policy_actions:
            item = self.policy_actions.popleft()
            epoch = item.get("epoch")
            if not isinstance(epoch, int):
                continue
            try:
                target = validate_action(item["action"])
            except (KeyError, TypeError, ValueError) as exc:
                self._request_pause(f"invalid_policy_action: {exc}")
                return None
            if self.runtime.accept_policy_action(epoch, now):
                return self._apply_left_arm_freeze(self.model_gripper.step(target))
        return None

    def _apply_left_arm_freeze(self, action: np.ndarray) -> np.ndarray:
        result = np.asarray(action, dtype=np.float64).copy()
        if self.frozen_left_pose is not None:
            result[:GRIPPER_INDEX] = self.frozen_left_pose
        return result

    def _update_settle(self, now: float) -> bool:
        if not self.waiting_for_settle:
            return True
        assert self.applied_action is not None and self.last_state is not None
        if self.settle_since is None:
            self.settle_since = now
        measured = action_from_state(self.last_state)
        settled = False
        if self.settle_previous_action is not None:
            error = settled_state_error(measured, self.settle_previous_action)
            settled = (
                error["position_m"] <= self.settle_position_tolerance
                and error["rotation_rad"] <= self.settle_rotation_tolerance
                and error["gripper"] <= 0.05
            )
        self.settle_previous_action = measured.copy()
        self.settled_ticks = self.settled_ticks + 1 if settled else 0
        if self.settled_ticks >= self.settle_ticks_required:
            # Start a fresh limiter from the measured pose. The old command
            # target may be unreachable even though the robot is stationary.
            self.limiter = ActionSafetyLimiter(measured, self.safety_limits)
            self.applied_action = self.limiter.limit(
                self._apply_left_arm_freeze(measured)
            )
            self.waiting_for_settle = False
            return True
        if now - self.settle_since > self.settle_timeout:
            self._request_pause("settle_timeout")
        return False

    def _drain_policy_replies(self, now: float) -> None:
        while self.policy_acks:
            ack_epoch = self.policy_acks.popleft()
            if ack_epoch == self.runtime.active_policy_epoch:
                self.runtime.mark_policy_observation_sent(now)
        while self.policy_faults:
            fault = self.policy_faults.popleft()
            if self.runtime.active_policy_epoch is not None:
                self._request_pause(fault)

    def _tick(self, now: float) -> None:
        if self.pending_start and not self.recorder.episode_start:
            try:
                self.last_state = self.robot.get_state()
            except Exception:  # noqa: BLE001 - ROS lookup errors vary by rclpy backend
                return
            if self._images_fresh(now):
                initial = action_from_state(self.last_state)
                self.limiter = ActionSafetyLimiter(initial, self.safety_limits)
                self.applied_action = self.limiter.current.copy()
                self._start_episode(now)

        scan = self.runtime.tick(now)
        self._send_policy_command(scan.command)

        if self.pending_finalize is not None:
            self._begin_finalize()
            return

        if (
            self.limiter is None or self.applied_action is None
        ) and not self.runtime.allow_manual_control():
            return
        # Acknowledgments are processed before actions so a very fast inference
        # response cannot lose its first action to topic ordering.
        self._drain_policy_replies(now)
        try:
            state = self.robot.get_state()
            self.last_state = state
        except Exception as exc:  # noqa: BLE001 - TF/rclpy errors vary by backend
            if self.runtime.episode_active:
                self._request_pause("robot_state_error")
            print(f"[policy_collection] State unavailable: {exc}", flush=True)
            return

        if self.limiter is None or self.applied_action is None:
            initial = action_from_state(state)
            self.limiter = ActionSafetyLimiter(initial, self.safety_limits)
            self.applied_action = self.limiter.current.copy()
            self.rebase_human_origin = True

        if self.runtime.episode_active and not self._images_fresh(now):
            self.pending_finalize = ("abort", "camera_stream_stale", False)
            self._begin_finalize()
            return

        fresh_policy_action = False
        if self.runtime.active_policy_epoch is not None and self._update_settle(now):
            policy_target = self._policy_action_for_tick(now)
            if policy_target is not None:
                self.applied_action = self.limiter.limit(policy_target)
                self._publish_action(self.applied_action)
                fresh_policy_action = True

        publish_reference = True
        if self.runtime.allow_manual_control():
            publish_reference = False
            human_target = self._human_target()
            if human_target is not None:
                self.applied_action = self.limiter.limit(human_target)
                if self.runtime.episode_active and self._human_action_requested:
                    self.runtime.mark_human_action()
                fresh_policy_action = False
                publish_reference = self._human_pose_active

        if self.runtime.mode is ControlMode.POLICY and not fresh_policy_action:
            self.runtime.mark_hold("policy_waiting_for_action")
        if not self.runtime.episode_active:
            if self.runtime.allow_manual_control():
                self._publish_action(
                    self.applied_action, publish_reference=publish_reference
                )
            return

        # A policy chunk is consumed only after the current, synchronized frame
        # has been recorded.  The worker evaluates the same observation.
        self._publish_action(
            self.applied_action, publish_reference=publish_reference
        )
        self._record_current_frame()

        epoch = self.runtime.active_policy_epoch
        if epoch is not None and not self.waiting_for_settle:
            self._send_pickled(
                "observation_frame",
                {"epoch": epoch, "observation": self._model_observation(state)},
            )

    def _handle_event(self, event: dict[str, Any]) -> None:
        event_id = event["id"]
        if event_id in CAMERA_KEYS:
            self.images[event_id] = normalize_camera_image(
                event["value"].to_numpy(), self.image_height, self.image_width
            )
            self.image_received_at[event_id] = time.monotonic()
        elif event_id in ("action_l", "action_r"):
            side = "left" if event_id == "action_l" else "right"
            value = event["value"].to_numpy().reshape(-1)
            metadata = event.get("metadata", {}) or {}
            valid = metadata.get("is_valid", True)
            if isinstance(valid, str):
                valid = valid.lower() not in ("false", "0", "no")
            self.teleop[side] = (value, bool(valid), time.monotonic())
            if (
                self.runtime.allow_manual_control()
                and value.shape[0] >= 8
                and np.all(np.isfinite(value))
            ):
                self._ensure_human_gripper_session()
                self._update_human_gripper_trigger(side, value)
        elif event_id == "policy_action":
            self.policy_actions.append(_decode_pickle(event))
        elif event_id == "policy_fault":
            self.policy_faults.append(str(_arrow_value(event)))
        elif event_id == "policy_observation_ack":
            self.policy_acks.append(int(_arrow_value(event)))
        elif event_id == "reset":
            self._handle_reset_button(_bool_pressed(event), time.monotonic())
        elif event_id in (
            "record_toggle",
            "pause",
            "resume",
            "status_smooth",
            "status_corrected",
            "status_fail",
            "status_abort",
            "terminate",
        ):
            self._on_button(event_id, event)

    def _status(self) -> None:
        status = (
            f"mode={self.runtime.mode.value} source={int(self.runtime.source)} "
            f"epoch={self.runtime.active_policy_epoch} reason={self.runtime.reason} "
            f"frames={self.segments.frame_count} recording={self.runtime.episode_active}"
        )
        if status != self.last_status:
            print(f"[policy_collection] {status}", flush=True)
            self.last_status = status

    def run(self) -> None:
        try:
            for event in self.node:
                if event["type"] == "INPUT":
                    if event["id"] == "tick":
                        self._tick(time.monotonic())
                        self._status()
                    else:
                        self._handle_event(event)
                if self.should_exit:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            if self.runtime.episode_active:
                self.pending_finalize = ("abort", "process_shutdown", False)
                try:
                    self._begin_finalize()
                except Exception as exc:  # noqa: BLE001 - preserve process cleanup
                    print(
                        f"[policy_collection] Shutdown finalize failed: {exc}",
                        flush=True,
                    )
            self.recorder.cleanup()
            try:
                rclpy.shutdown()
                self.robot.stop_spin_thread()
            except Exception as exc:  # noqa: BLE001 - rclpy may already be shut down
                print(f"[policy_collection] ROS cleanup warning: {exc}", flush=True)


def main() -> None:
    PolicyCollectionNode().run()


if __name__ == "__main__":
    main()

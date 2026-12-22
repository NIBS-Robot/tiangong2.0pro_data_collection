"""Deterministic control ownership and episode labelling for policy collection.

This module has no Dora or ROS dependencies.  The hardware adapter feeds it
button, teleop and model-action events and applies the decisions it returns.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum, IntEnum
from typing import Any


class ActionSource(IntEnum):
    """Values stored in the top-level ``action_source`` dataset column."""

    MODEL = 0
    HUMAN = 1
    HOLD = 2
    SYSTEM = 3


class ControlMode(str, Enum):
    IDLE = "idle"
    WAITING_POLICY = "waiting_policy"
    POLICY = "policy"
    PAUSED = "paused"
    HUMAN = "human"
    FINALIZING = "finalizing"


@dataclass(frozen=True)
class PolicyCommand:
    action: str
    epoch: int | None = None
    cancelled_epoch: int | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeUpdate:
    command: PolicyCommand | None = None


class ControlRuntime:
    """Track which controller may send a command and which inference epoch is live."""

    def __init__(self, policy_timeout_s: float = 5.0):
        if policy_timeout_s <= 0:
            raise ValueError("policy_timeout_s must be positive")
        self.policy_timeout_s = policy_timeout_s
        self.mode = ControlMode.IDLE
        self.source = ActionSource.HOLD
        self.episode_active = False
        self.policy_epoch: int | None = None
        self._last_epoch = 0
        self._observation_started = False
        self._last_policy_activity: float | None = None
        self.reason = "ready"
        self.policy_interactions = 0
        self._saw_human_in_episode = False

    @property
    def active_policy_epoch(self) -> int | None:
        return self.policy_epoch

    @property
    def policy_intervention_count(self) -> int:
        return self.policy_interactions

    @property
    def has_human_correction(self) -> bool:
        return self._saw_human_in_episode

    def begin_episode(self, now: float) -> RuntimeUpdate:
        if self.episode_active or self.mode is not ControlMode.IDLE:
            return RuntimeUpdate()
        self.episode_active = True
        self._last_epoch = 0
        self.policy_interactions = 0
        self._saw_human_in_episode = False
        return self._start_epoch(now, "episode_started")

    def _start_epoch(self, now: float, reason: str) -> RuntimeUpdate:
        self._last_epoch += 1
        self.policy_epoch = self._last_epoch
        self._observation_started = False
        self._last_policy_activity = None
        self.mode = ControlMode.WAITING_POLICY
        self.source = ActionSource.HOLD
        self.reason = reason
        return RuntimeUpdate(
            PolicyCommand("start", epoch=self.policy_epoch, reason=reason)
        )

    def request_pause(self, reason: str = "operator_pause") -> RuntimeUpdate:
        if not self.episode_active or self.mode in (
            ControlMode.IDLE,
            ControlMode.FINALIZING,
        ):
            return RuntimeUpdate()
        command = self._cancel_policy(reason)
        self.mode = ControlMode.PAUSED
        self.source = ActionSource.HOLD
        self.reason = reason
        return RuntimeUpdate(command)

    def _cancel_policy(self, reason: str) -> PolicyCommand | None:
        epoch = self.policy_epoch
        self.policy_epoch = None
        self._observation_started = False
        self._last_policy_activity = None
        if epoch is None:
            return None
        return PolicyCommand("cancel", cancelled_epoch=epoch, reason=reason)

    def request_resume(self, now: float) -> RuntimeUpdate:
        if not self.episode_active or self.mode not in (
            ControlMode.PAUSED,
            ControlMode.HUMAN,
        ):
            return RuntimeUpdate()
        self.policy_interactions += 1
        self.reason = "resume_requested_waiting_for_settle"
        return self._start_epoch(now, "resume_requested_waiting_for_settle")

    def mark_policy_observation_sent(self, now: float) -> bool:
        if self.mode is not ControlMode.WAITING_POLICY or self.policy_epoch is None:
            return False
        self._observation_started = True
        self._last_policy_activity = now
        return True

    def allow_human_action(self) -> bool:
        return (
            self.episode_active
            and self.policy_epoch is None
            and self.mode in (ControlMode.PAUSED, ControlMode.HUMAN)
        )

    def allow_manual_control(self) -> bool:
        return self.allow_human_action() or (
            not self.episode_active and self.mode is ControlMode.IDLE
        )

    def mark_human_action(self, reason: str = "human_action") -> bool:
        if not self.allow_human_action():
            return False
        self.mode = ControlMode.HUMAN
        self.source = ActionSource.HUMAN
        self.reason = reason
        self._saw_human_in_episode = True
        return True

    def accept_policy_action(self, epoch: int, now: float) -> bool:
        if (
            not self.episode_active
            or self.policy_epoch is None
            or epoch != self.policy_epoch
            or not self._observation_started
            or self.mode not in (ControlMode.WAITING_POLICY, ControlMode.POLICY)
        ):
            return False
        self.mode = ControlMode.POLICY
        self.source = ActionSource.MODEL
        self.reason = "model_action"
        self._last_policy_activity = now
        return True

    def tick(self, now: float) -> RuntimeUpdate:
        if (
            self.mode in (ControlMode.WAITING_POLICY, ControlMode.POLICY)
            and self.policy_epoch is not None
            and self._observation_started
            and self._last_policy_activity is not None
            and now - self._last_policy_activity > self.policy_timeout_s
        ):
            return self.request_pause("policy_timeout")
        return RuntimeUpdate()

    def begin_finalize(self, reason: str) -> RuntimeUpdate:
        if not self.episode_active:
            return RuntimeUpdate()
        command = self._cancel_policy(reason)
        self.mode = ControlMode.FINALIZING
        self.source = ActionSource.HOLD
        self.reason = reason
        return RuntimeUpdate(command)

    def finish_finalize(self) -> None:
        self.mode = ControlMode.IDLE
        self.source = ActionSource.HOLD
        self.episode_active = False
        self.policy_epoch = None
        self._observation_started = False
        self._last_policy_activity = None
        self.reason = "episode_saved"

    def system_action(self, reason: str) -> bool:
        if not self.episode_active or self.policy_epoch is not None:
            return False
        self.source = ActionSource.SYSTEM
        self.reason = reason
        return True

    def mark_hold(self, reason: str = "holding") -> None:
        self.source = ActionSource.HOLD
        self.reason = reason


class SegmentTracker:
    """Build exact, gap-free frame ranges describing the stored action source."""

    def __init__(self) -> None:
        self._segments: list[dict[str, Any]] = []
        self._frame_count = 0

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def reset(self) -> None:
        self._segments.clear()
        self._frame_count = 0

    def add(self, source: ActionSource, policy_epoch: int | None, reason: str) -> None:
        source_value = int(source)
        if self._segments:
            last = self._segments[-1]
            if (
                last["action_source"] == source_value
                and last["policy_epoch"] == policy_epoch
            ):
                last["end_frame"] = self._frame_count + 1
            else:
                self._segments.append(
                    {
                        "start_frame": self._frame_count,
                        "end_frame": self._frame_count + 1,
                        "action_source": source_value,
                        "policy_epoch": policy_epoch,
                        "reason": reason,
                    }
                )
        else:
            self._segments.append(
                {
                    "start_frame": 0,
                    "end_frame": 1,
                    "action_source": source_value,
                    "policy_epoch": policy_epoch,
                    "reason": reason,
                }
            )
        self._frame_count += 1

    def snapshot(self) -> list[dict[str, Any]]:
        segments = [dict(segment) for segment in self._segments]
        expected_start = 0
        for segment in segments:
            if segment["start_frame"] != expected_start:
                raise RuntimeError(f"Non-contiguous control segments: {segments}")
            expected_start = segment["end_frame"]
        if expected_start != self._frame_count:
            raise RuntimeError("Control segments do not cover every recorded frame")
        return segments

"""Shared action conversion and safety limiting for model and human commands."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

ACTION_DIM = 20
ARM_DIM = 10
ROT6_SLICE = slice(3, 9)
GRIPPER_INDEX = 9
GRIPPER_SMOOTHING_ALPHA = 0.3
GRIPPER_BINARY_OPEN_THRESHOLD = 0.6
GRIPPER_BINARY_CLOSE_THRESHOLD = 0.3


def rot6d_to_rotation(rot6d: np.ndarray) -> Rotation:
    raw = np.asarray(rot6d, dtype=np.float64)
    if raw.shape != (6,) or not np.all(np.isfinite(raw)):
        raise ValueError(f"Expected finite rotation_6d with shape (6,), got {raw!r}")
    first = raw[:3]
    second = raw[3:6]
    first_norm = np.linalg.norm(first)
    if first_norm < 1e-8:
        raise ValueError("Degenerate rotation_6d")
    first = first / first_norm
    second = second - np.dot(first, second) * first
    second_norm = np.linalg.norm(second)
    if second_norm < 1e-8:
        raise ValueError("Degenerate rotation_6d")
    second = second / second_norm
    third = np.cross(first, second)
    return Rotation.from_matrix(np.vstack([first, second, third]))


def rotation_to_rot6d(rotation: Rotation) -> np.ndarray:
    return rotation.as_matrix()[:2].reshape(6).astype(np.float64)


def action_from_state(state: dict) -> np.ndarray:
    values = [
        *np.asarray(state["ee_pose_l"], dtype=np.float64).reshape(-1),
        float(state["gripper_l"]),
        *np.asarray(state["ee_pose_r"], dtype=np.float64).reshape(-1),
        float(state["gripper_r"]),
    ]
    action = np.asarray(values, dtype=np.float64)
    if action.shape != (ACTION_DIM,):
        raise ValueError(
            f"Robot state produced action shape {action.shape}, expected ({ACTION_DIM},)"
        )
    return action


def validate_action(action: np.ndarray) -> np.ndarray:
    result = np.asarray(action, dtype=np.float64).reshape(-1)
    if result.shape != (ACTION_DIM,):
        raise ValueError(
            f"Expected a {ACTION_DIM}-element action, got shape {result.shape}"
        )
    if not np.all(np.isfinite(result)):
        raise ValueError("Action contains NaN or infinity")
    # Validate both rotations before the limiter interpolates them.
    for offset in (0, ARM_DIM):
        rot6d_to_rotation(result[offset + 3 : offset + 9])
    return result


@dataclass(frozen=True)
class SafetyLimits:
    max_position_delta_m: float = 0.05
    max_rotation_delta_rad: float = 0.17

    def __post_init__(self) -> None:
        if min(self.max_position_delta_m, self.max_rotation_delta_rad) <= 0:
            raise ValueError("All safety limits must be positive")


class ActionSafetyLimiter:
    """Limit every source to the same bounded change from the last command."""

    def __init__(self, initial_action: np.ndarray, limits: SafetyLimits):
        self.current = validate_action(initial_action).copy()
        self.current[9] = float(np.clip(self.current[9], 0.0, 1.0))
        self.current[19] = float(np.clip(self.current[19], 0.0, 1.0))
        self.limits = limits

    def limit(self, target: np.ndarray) -> np.ndarray:
        target = validate_action(target).copy()
        limited = self.current.copy()
        for offset in (0, ARM_DIM):
            previous_pos = self.current[offset : offset + 3]
            target_pos = target[offset : offset + 3]
            delta = target_pos - previous_pos
            distance = float(np.linalg.norm(delta))
            if distance > self.limits.max_position_delta_m:
                delta *= self.limits.max_position_delta_m / distance
            limited[offset : offset + 3] = previous_pos + delta

            previous_rot = rot6d_to_rotation(self.current[offset + 3 : offset + 9])
            target_rot = rot6d_to_rotation(target[offset + 3 : offset + 9])
            relative = previous_rot.inv() * target_rot
            rotvec = relative.as_rotvec()
            angle = float(np.linalg.norm(rotvec))
            if angle > self.limits.max_rotation_delta_rad:
                rotvec *= self.limits.max_rotation_delta_rad / angle
            new_rot = previous_rot * Rotation.from_rotvec(rotvec)
            limited[offset + 3 : offset + 9] = rotation_to_rot6d(new_rot)

            gripper_index = offset + GRIPPER_INDEX
            limited[gripper_index] = float(np.clip(target[gripper_index], 0.0, 1.0))
        self.current = limited
        return limited.copy()


class RobotClientGripperController:
    """Mirror robot_client's EMA and binary-hysteresis gripper control."""

    def __init__(self) -> None:
        self.filtered = {"left": 0.0, "right": 0.0}
        self.command = {"left": 0.0, "right": 0.0}

    def reset(self) -> None:
        for side in ("left", "right"):
            self.filtered[side] = 0.0
            self.command[side] = 0.0

    def step(self, action: np.ndarray) -> np.ndarray:
        result = validate_action(action).copy()
        for side, offset in (("left", 0), ("right", ARM_DIM)):
            index = offset + GRIPPER_INDEX
            target = float(np.clip(result[index], 0.0, 1.0))
            filtered = self.filtered[side] + GRIPPER_SMOOTHING_ALPHA * (
                target - self.filtered[side]
            )
            command = self.command[side]
            if filtered >= GRIPPER_BINARY_OPEN_THRESHOLD:
                command = 1.0
            elif filtered <= GRIPPER_BINARY_CLOSE_THRESHOLD:
                command = 0.0
            self.filtered[side] = filtered
            self.command[side] = command
            result[index] = command
        return result


def action_to_reference_payload(
    action: np.ndarray,
) -> dict[str, dict[str, list[float]]]:
    action = validate_action(action)
    payload: dict[str, dict[str, list[float]]] = {}
    for arm_name, offset in (("left_arm", 0), ("right_arm", ARM_DIM)):
        quat = rot6d_to_rotation(action[offset + 3 : offset + 9]).as_quat()
        payload[arm_name] = {
            "position": action[offset : offset + 3].tolist(),
            "orientation": quat.tolist(),
        }
    return payload


def settled_state_error(
    observed_action: np.ndarray, target_action: np.ndarray
) -> dict[str, float]:
    observed = validate_action(observed_action)
    target = validate_action(target_action)
    position_errors = []
    rotation_errors = []
    gripper_errors = []
    for offset in (0, ARM_DIM):
        position_errors.append(
            float(
                np.linalg.norm(
                    observed[offset : offset + 3] - target[offset : offset + 3]
                )
            )
        )
        relative = rot6d_to_rotation(
            target[offset + 3 : offset + 9]
        ).inv() * rot6d_to_rotation(observed[offset + 3 : offset + 9])
        rotation_errors.append(float(np.linalg.norm(relative.as_rotvec())))
        gripper_errors.append(
            abs(
                float(observed[offset + GRIPPER_INDEX] - target[offset + GRIPPER_INDEX])
            )
        )
    return {
        "position_m": max(position_errors),
        "rotation_rad": max(rotation_errors),
        "gripper": max(gripper_errors),
    }

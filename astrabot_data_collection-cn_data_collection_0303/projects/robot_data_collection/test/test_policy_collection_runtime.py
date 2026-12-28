import sys
import time
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from robot_data_collection.common.dataset_recorders import LeRobotDatasetRecorder
from robot_data_collection.node.policy_collection.action_math import (
    GRIPPER_BINARY_CLOSE_THRESHOLD,
    GRIPPER_BINARY_OPEN_THRESHOLD,
    ActionSafetyLimiter,
    RobotClientGripperController,
    SafetyLimits,
    action_from_state,
    rot6d_to_rotation,
    settled_state_error,
)
from robot_data_collection.node.policy_collection.camera import normalize_camera_image
from robot_data_collection.node.policy_collection.policy_collection_node import (
    PolicyCollectionNode,
    _resolve_initial_skill,
)
from robot_data_collection.node.policy_collection.runtime import (
    ActionSource,
    ControlMode,
    ControlRuntime,
    SegmentTracker,
)

IDENTITY_ROT6D = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])


def action(position: float = 0.0, gripper: float = 0.0) -> np.ndarray:
    arm = np.concatenate(([position, 0.0, 0.0], IDENTITY_ROT6D, [gripper]))
    return np.concatenate((arm, arm))


def state_for_action(value: np.ndarray) -> dict:
    return {
        "ee_pose_l": value[:9],
        "gripper_l": value[9],
        "ee_pose_r": value[10:19],
        "gripper_r": value[19],
    }


class _TeleopValue:
    def __init__(self, value: np.ndarray) -> None:
        self._value = np.asarray(value)

    def to_numpy(self) -> np.ndarray:
        return self._value


class ControlRuntimeTests(unittest.TestCase):
    def test_model_must_wait_for_observation_and_current_epoch(self):
        runtime = ControlRuntime(policy_timeout_s=2.0)
        start = runtime.begin_episode(1.0)
        self.assertEqual(start.command.action, "start")
        self.assertEqual(runtime.mode, ControlMode.WAITING_POLICY)
        self.assertFalse(runtime.accept_policy_action(1, 1.1))
        self.assertTrue(runtime.mark_policy_observation_sent(1.1))
        self.assertTrue(runtime.accept_policy_action(1, 1.2))
        self.assertEqual(runtime.source, ActionSource.MODEL)
        self.assertFalse(runtime.accept_policy_action(9, 1.3))

    def test_pause_releases_ownership_and_discards_old_epoch(self):
        runtime = ControlRuntime()
        runtime.begin_episode(1.0)
        runtime.mark_policy_observation_sent(1.1)
        runtime.accept_policy_action(1, 1.2)
        pause = runtime.request_pause("operator_pause")
        self.assertEqual(pause.command.action, "cancel")
        self.assertEqual(pause.command.cancelled_epoch, 1)
        self.assertTrue(runtime.allow_human_action())
        self.assertTrue(runtime.mark_human_action())
        self.assertEqual(runtime.source, ActionSource.HUMAN)
        self.assertFalse(runtime.accept_policy_action(1, 1.4))

    def test_resume_waits_for_fresh_epoch(self):
        runtime = ControlRuntime()
        runtime.begin_episode(1.0)
        runtime.mark_policy_observation_sent(1.1)
        runtime.accept_policy_action(1, 1.2)
        runtime.request_pause()
        runtime.mark_human_action()
        resume = runtime.request_resume(2.0)
        self.assertEqual(resume.command.epoch, 2)
        self.assertFalse(runtime.accept_policy_action(1, 2.1))
        self.assertFalse(runtime.accept_policy_action(2, 2.1))
        runtime.mark_policy_observation_sent(2.2)
        self.assertTrue(runtime.accept_policy_action(2, 2.3))

    def test_policy_timeout_returns_to_hold_and_releases_human_control(self):
        runtime = ControlRuntime(policy_timeout_s=1.0)
        runtime.begin_episode(0.0)
        runtime.mark_policy_observation_sent(0.1)
        runtime.accept_policy_action(1, 0.2)
        update = runtime.tick(1.5)
        self.assertEqual(update.command.action, "cancel")
        self.assertEqual(runtime.mode, ControlMode.PAUSED)
        self.assertEqual(runtime.source, ActionSource.HOLD)
        self.assertTrue(runtime.allow_human_action())

    def test_idle_allows_manual_control_without_starting_episode(self):
        runtime = ControlRuntime()

        self.assertTrue(runtime.allow_manual_control())
        self.assertFalse(runtime.allow_human_action())
        self.assertFalse(runtime.mark_human_action())
        self.assertEqual(runtime.mode, ControlMode.IDLE)
        self.assertFalse(runtime.episode_active)

        runtime.begin_episode(0.0)
        self.assertFalse(runtime.allow_manual_control())
        runtime.mark_policy_observation_sent(0.1)
        runtime.accept_policy_action(1, 0.2)
        runtime.request_pause()
        self.assertTrue(runtime.allow_manual_control())


class SegmentTrackerTests(unittest.TestCase):
    def test_segments_cover_every_frame_and_merge_adjacent_sources(self):
        tracker = SegmentTracker()
        tracker.add(ActionSource.HOLD, 1, "start")
        tracker.add(ActionSource.HOLD, 1, "still waiting")
        tracker.add(ActionSource.MODEL, 1, "model")
        tracker.add(ActionSource.HOLD, 1, "pause")
        tracker.add(ActionSource.HUMAN, None, "human")
        tracker.add(ActionSource.HUMAN, None, "human")
        tracker.add(ActionSource.HOLD, 2, "resume")
        tracker.add(ActionSource.MODEL, 2, "model")
        segments = tracker.snapshot()
        self.assertEqual(
            [segment["action_source"] for segment in segments], [2, 0, 2, 1, 2, 0]
        )
        self.assertEqual(
            [segment["start_frame"] for segment in segments], [0, 2, 3, 4, 6, 7]
        )
        self.assertEqual(segments[-1]["end_frame"], 8)
        self.assertEqual(segments[-1]["policy_epoch"], 2)


class ActionMathTests(unittest.TestCase):
    def test_limiter_bounds_arms_but_not_gripper(self):
        limiter = ActionSafetyLimiter(
            action(),
            SafetyLimits(
                max_position_delta_m=0.01,
                max_rotation_delta_rad=0.05,
            ),
        )
        target = action(position=1.0, gripper=1.0)
        limited = limiter.limit(target)
        self.assertAlmostEqual(np.linalg.norm(limited[:3]), 0.01, places=8)
        self.assertEqual(limited[9], 1.0)
        self.assertEqual(limited[19], 1.0)
        self.assertTrue(np.all(np.isfinite(limited)))

    def test_limiter_bounds_rotation_without_changing_representation(self):
        limiter = ActionSafetyLimiter(
            action(),
            SafetyLimits(
                max_position_delta_m=0.05,
                max_rotation_delta_rad=0.05,
            ),
        )
        turned = Rotation.from_euler("z", np.pi / 2).as_matrix()[:2].reshape(6)
        target = action()
        target[3:9] = turned
        limited = limiter.limit(target)
        relative = (
            Rotation.from_matrix(
                np.vstack(
                    [
                        limited[3:6],
                        limited[6:9],
                        np.cross(limited[3:6], limited[6:9]),
                    ]
                )
            )
            .inv()
            .as_rotvec()
        )
        self.assertAlmostEqual(np.linalg.norm(relative), 0.05, places=8)

    def test_settle_error_compares_measured_pose_to_applied_target(self):
        target = action(position=0.2, gripper=0.5)
        observed = action(position=0.205, gripper=0.5)
        error = settled_state_error(observed, target)
        self.assertAlmostEqual(error["position_m"], 0.005, places=8)
        self.assertAlmostEqual(error["rotation_rad"], 0.0, places=8)
        self.assertAlmostEqual(error["gripper"], 0.0, places=8)

    def test_action_from_state_uses_both_arms(self):
        state = {
            "ee_pose_l": np.concatenate(([0.1, 0.2, 0.3], IDENTITY_ROT6D)),
            "gripper_l": 0.4,
            "ee_pose_r": np.concatenate(([0.4, 0.5, 0.6], IDENTITY_ROT6D)),
            "gripper_r": 0.7,
        }
        result = action_from_state(state)
        self.assertEqual(result.shape, (20,))
        np.testing.assert_allclose(result[:3], [0.1, 0.2, 0.3])
        self.assertEqual(result[9], 0.4)
        self.assertEqual(result[19], 0.7)
        np.testing.assert_allclose(result[3:9], IDENTITY_ROT6D)

    def test_identity_rotation_round_trip(self):
        quat = rot6d_to_rotation(IDENTITY_ROT6D).as_quat()
        np.testing.assert_allclose(quat, [0.0, 0.0, 0.0, 1.0])


class RobotClientGripperControllerTests(unittest.TestCase):
    def test_open_and_close_follow_robot_client_ema_and_hysteresis(self):
        controller = RobotClientGripperController()
        closed_target = action(gripper=1.0)
        open_target = action(gripper=0.0)

        for _ in range(100):
            result = controller.step(closed_target)
            if controller.filtered["left"] >= GRIPPER_BINARY_CLOSE_THRESHOLD:
                self.assertEqual(result[9], 1.0)
                self.assertEqual(result[19], 1.0)
                break
            self.assertEqual(result[9], 0.0)
        else:
            self.fail("gripper did not reach the close threshold")

        for _ in range(100):
            result = controller.step(open_target)
            if controller.filtered["left"] <= GRIPPER_BINARY_OPEN_THRESHOLD:
                self.assertEqual(result[9], 0.0)
                self.assertEqual(result[19], 0.0)
                break
            self.assertEqual(result[9], 1.0)
        else:
            self.fail("gripper did not reach the open threshold")

    def test_left_and_right_grippers_keep_independent_state(self):
        controller = RobotClientGripperController()
        target = action(gripper=0.0)
        target[9] = 1.0

        for _ in range(100):
            result = controller.step(target)

        self.assertEqual(result[9], 1.0)
        self.assertEqual(result[19], 0.0)

    def test_reset_clears_robot_client_filter_state(self):
        controller = RobotClientGripperController()
        for _ in range(100):
            controller.step(action(gripper=1.0))

        controller.reset()

        self.assertEqual(controller.filtered, {"left": 0.0, "right": 0.0})
        self.assertEqual(controller.command, {"left": 0.0, "right": 0.0})


class ModelGripperIntegrationTests(unittest.TestCase):
    def test_policy_actions_use_robot_client_gripper_controller(self):
        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.runtime.begin_episode(0.0)
        node.runtime.mark_policy_observation_sent(0.1)
        node.model_gripper = RobotClientGripperController()
        node.frozen_left_pose = None
        node.policy_actions = deque(
            {"epoch": 1, "action": action(gripper=1.0)} for _ in range(100)
        )

        outputs = [node._policy_action_for_tick(0.2 + index) for index in range(100)]

        self.assertEqual(outputs[0][9], 0.0)
        self.assertEqual(outputs[0][19], 0.0)
        self.assertEqual(outputs[-1][9], 1.0)
        self.assertEqual(outputs[-1][19], 1.0)


class ActionSourceColumnTests(unittest.TestCase):
    def test_source_is_added_after_observation_preprocessing(self):
        class Feature:
            shape = (2,)

        class Dataset:
            frame = None

            def add_frame(self, frame):
                self.frame = frame

        dataset = Dataset()
        recorder = object.__new__(LeRobotDatasetRecorder)
        recorder.include_action_source = True
        recorder.episode_start = True
        recorder.raw_features = {"observation.state": Feature()}
        recorder.sensor_preprocessor = lambda frame: frame
        recorder.task_id = "task"
        recorder.current_skill_id = "policy_collection"
        recorder.human_interference_mode = False
        recorder.episode_frame_count = 0
        recorder.dataset = dataset

        recorder.add_frame_with_source(
            {"observation.state": np.array([1.0, 2.0], dtype=np.float32)},
            action_source=1,
        )

        self.assertEqual(dataset.frame["action_source"].dtype, np.uint8)
        self.assertEqual(dataset.frame["action_source"].tolist(), [1])
        self.assertNotIn("action_source", recorder.raw_features)


class RecordedSourceFilterTests(unittest.TestCase):
    def make_node(self):
        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.runtime.episode_active = True
        node.runtime.policy_epoch = 1
        node.runtime.source = ActionSource.MODEL
        node.runtime.reason = "model_action"
        node.last_state = state_for_action(action())
        node.applied_action = action()
        node.images = {
            key: np.zeros(1, dtype=np.uint8)
            for key in (
                "observation_images_head",
                "observation_images_left_wrist",
                "observation_images_right_wrist",
            )
        }
        node._record_observation = lambda state, applied, images: {}
        node.recorder = mock.Mock()
        node.segments = SegmentTracker()
        node._human_action_requested = True
        return node

    def test_only_model_and_active_human_frames_are_recorded(self):
        node = self.make_node()
        sources = []
        node.recorder.add_frame_with_source.side_effect = lambda obs, source: (
            sources.append(source)
        )

        node._record_current_frame()

        node.runtime.source = ActionSource.HOLD
        node.runtime.reason = "pause"
        node._record_current_frame()

        node.runtime.source = ActionSource.SYSTEM
        node.runtime.reason = "system"
        node._record_current_frame()

        node.runtime.source = ActionSource.HUMAN
        node.runtime.policy_epoch = None
        node.runtime.reason = "human_hold"
        node._human_action_requested = False
        node._record_current_frame()

        node.runtime.reason = "human_action"
        node._human_action_requested = True
        node._record_current_frame()

        node.runtime.source = ActionSource.MODEL
        node.runtime.policy_epoch = 2
        node.runtime.reason = "model_action"
        node._record_current_frame()

        self.assertEqual(sources, [0, 1, 0])
        segments = node.segments.snapshot()
        self.assertEqual([segment["action_source"] for segment in segments], [0, 1, 0])
        self.assertEqual(
            [(segment["start_frame"], segment["end_frame"]) for segment in segments],
            [(0, 1), (1, 2), (2, 3)],
        )


class CameraImageTests(unittest.TestCase):
    def test_flattened_dora_frame_is_restored_to_hwc(self):
        frame = np.arange(2 * 3 * 3, dtype=np.uint8)
        restored = normalize_camera_image(frame, height=2, width=3)
        self.assertEqual(restored.shape, (2, 3, 3))
        self.assertEqual(restored.dtype, np.uint8)

    def test_hwc_frame_is_preserved_and_chw_is_converted(self):
        hwc = np.zeros((2, 3, 3), dtype=np.uint8)
        self.assertIs(normalize_camera_image(hwc, 2, 3), hwc)
        chw = np.arange(3 * 2 * 3, dtype=np.uint8).reshape(3, 2, 3)
        np.testing.assert_array_equal(
            normalize_camera_image(chw, 2, 3), chw.transpose(1, 2, 0)
        )

    def test_wrong_pixel_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Camera frame has shape"):
            normalize_camera_image(np.zeros(17, dtype=np.uint8), height=2, width=3)


class TeleopRoutingTests(unittest.TestCase):
    def test_left_and_right_actions_use_human_controller_keys(self):
        class Value:
            def __init__(self, value):
                self.value = value

            def to_numpy(self):
                return self.value

        node = object.__new__(PolicyCollectionNode)
        node.teleop = {}
        node.runtime = ControlRuntime()
        node.runtime.begin_episode(0.0)
        node._handle_event(
            {
                "id": "action_l",
                "value": Value(np.arange(8)),
                "metadata": {"is_valid": "true"},
            }
        )
        node._handle_event(
            {
                "id": "action_r",
                "value": Value(np.arange(8)),
                "metadata": {"is_valid": "false"},
            }
        )
        self.assertIn("left", node.teleop)
        self.assertIn("right", node.teleop)
        self.assertTrue(node.teleop["left"][1])
        self.assertFalse(node.teleop["right"][1])


class ButtonEdgeTests(unittest.TestCase):
    class ButtonValue:
        def __init__(self, pressed: bool):
            self.pressed = pressed

        def __getitem__(self, index):
            if index != 0:
                raise IndexError(index)
            return self

        def as_py(self):
            return self.pressed

    def button_event(self, pressed: bool = True) -> dict:
        return {"value": [self.ButtonValue(pressed)]}

    def test_resume_can_be_used_repeatedly_without_release_events(self):
        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.human_gripper_session = False
        node.waiting_for_settle = False
        node.settle_since = None
        node.settled_ticks = 0
        node.settle_previous_action = None
        node.pending_finalize = None
        node.should_exit = False
        node._send_policy_command = lambda command: None
        node.runtime.begin_episode(0.0)
        node.runtime.mark_policy_observation_sent(0.1)
        node.runtime.accept_policy_action(1, 0.2)

        node._on_button("pause", self.button_event())
        node._on_button("resume", self.button_event())
        self.assertEqual(node.runtime.mode, ControlMode.WAITING_POLICY)
        self.assertEqual(node.runtime.active_policy_epoch, 2)

        node.runtime.mark_policy_observation_sent(0.3)
        node.runtime.accept_policy_action(2, 0.4)
        node._on_button("pause", self.button_event())
        node._on_button("resume", self.button_event())

        self.assertEqual(node.runtime.mode, ControlMode.WAITING_POLICY)
        self.assertEqual(node.runtime.active_policy_epoch, 3)

    def test_right_stick_status_can_finalize_consecutive_episodes(self):
        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.pending_finalize = None
        node.should_exit = False
        node.runtime.begin_episode(0.0)

        node._on_button("status_smooth", self.button_event())
        self.assertEqual(node.pending_finalize, ("success", "status_smooth", False))

        node.pending_finalize = None
        node.runtime.finish_finalize()
        node.runtime.begin_episode(1.0)
        node._on_button("status_smooth", self.button_event())

        self.assertEqual(node.pending_finalize, ("success", "status_smooth", False))

    def test_first_status_in_pending_cycle_wins(self):
        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.pending_finalize = None
        node.should_exit = False
        node.runtime.begin_episode(0.0)

        node._on_button("status_corrected", self.button_event())
        node._on_button("status_fail", self.button_event())

        self.assertEqual(node.pending_finalize, ("success", "status_corrected", False))


class ResumeSettleTests(unittest.TestCase):
    def test_stationary_robot_resumes_even_when_old_target_is_far_away(self):
        node = object.__new__(PolicyCollectionNode)
        node.frozen_left_pose = None
        node.waiting_for_settle = True
        node.settle_since = 0.0
        node.settled_ticks = 0
        node.settle_previous_action = None
        node.settle_ticks_required = 2
        node.settle_position_tolerance = 0.001
        node.settle_rotation_tolerance = 0.001
        node.settle_timeout = 5.0
        node.safety_limits = SafetyLimits()
        measured = action(position=0.1)
        node.last_state = state_for_action(measured)
        node.applied_action = action(position=1.0)

        self.assertFalse(node._update_settle(0.1))
        self.assertFalse(node._update_settle(0.2))
        self.assertTrue(node._update_settle(0.3))
        self.assertFalse(node.waiting_for_settle)
        np.testing.assert_allclose(node.applied_action, measured)
        np.testing.assert_allclose(node.limiter.current, measured)


class InitialSkillResolutionTests(unittest.TestCase):
    def test_resolves_first_skill_from_old_collection_config(self):
        config_path = PROJECT_DIR / "config" / "tiangong2pro" / "tiangong2pro_test.yaml"
        skill_library = (
            PROJECT_DIR.parent
            / "robot_planning"
            / "skill"
            / "skill_library"
            / "tiangong2pro"
        )
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        skill_id, instruction = _resolve_initial_skill(
            config["skill_ids"], skill_library
        )

        self.assertEqual(skill_id, "tiangong2pro.teleop_test")
        self.assertEqual(
            instruction,
            "Sort all test tubes by color, move all red test tubes from "
            "the dark-blue rack to the orange rack first, then move all "
            "purple test tubes to the light-blue rack. Continue until all "
            "test tubes are sorted.",
        )

    def test_empty_skill_list_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one skill"):
            _resolve_initial_skill([], "unused")


class EpisodeRestartTests(unittest.TestCase):
    def test_start_episode_rearms_initial_skill_after_previous_save(self):
        class Recorder:
            def __init__(self):
                self.episode_start = False
                self.pending_save_episode = False
                self.skill_sequence = []

            def set_current_skill(self, skill_id, skill_instruction):
                if not self.pending_save_episode:
                    self.skill_sequence = [skill_id]

            def toggle_recording(self):
                if self.pending_save_episode or len(self.skill_sequence) != 1:
                    return False
                self.episode_start = not self.episode_start
                return self.episode_start

        node = object.__new__(PolicyCollectionNode)
        node.initial_skill_id = "tiangong2pro.teleop_test"
        node.initial_skill_instruction = "test instruction"
        node.recorder = Recorder()
        node.last_state = state_for_action(action())
        node.runtime = ControlRuntime()
        node.segments = SegmentTracker()
        node.pending_start = True
        node.waiting_for_settle = False
        node.rebase_human_origin = False
        node.human_gripper_session = False
        node._send_policy_command = lambda command: None

        node._start_episode(0.0)

        self.assertTrue(node.recorder.episode_start)
        self.assertTrue(node.runtime.episode_active)
        self.assertEqual(node.recorder.skill_sequence, ["tiangong2pro.teleop_test"])


class ResetButtonTests(unittest.TestCase):
    class Robot:
        def __init__(self):
            self.reset_calls = 0
            self.fail = False

        def reset(self):
            self.reset_calls += 1
            if self.fail:
                raise RuntimeError("reset failed")

    class Recorder:
        def __init__(self):
            self.episode_start = False
            self.pending_save_episode = False
            self.skill_calls = []

        def set_current_skill(self, skill_id, skill_instruction):
            self.skill_calls.append((skill_id, skill_instruction))

    def make_node(self):
        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.robot = self.Robot()
        node.recorder = self.Recorder()
        node.initial_skill_id = "tiangong2pro.teleop_test"
        node.initial_skill_instruction = "test instruction"
        node.reset_button_down = False
        node.reset_button_pressed_at = None
        node.reference_publish_paused = False
        node.last_reference_publish_at = 0.0
        node.pending_start = False
        node.pending_finalize = None
        node.segments = SegmentTracker()
        node.segments.add(ActionSource.HOLD, None, "before reset")
        node.policy_actions = deque([{"stale": True}])
        node.policy_faults = deque(["stale fault"])
        node.policy_acks = deque([1])
        node.teleop = {"left": (np.zeros(8), False, 0.0)}
        node.limiter = object()
        node.model_gripper = RobotClientGripperController()
        node.model_gripper.filtered["left"] = 0.5
        node.model_gripper.command["left"] = 1.0
        node.applied_action = action()
        node.frozen_left_pose = np.ones(9)
        node.last_state = state_for_action(node.applied_action)
        node.rebase_human_origin = True
        node.human_gripper_session = True
        node.human_gripper = {"left": {"armed": True, "command": 1.0}}
        node.waiting_for_settle = True
        node.settle_since = 1.0
        node.settled_ticks = 2
        node.settle_previous_action = action()
        return node

    def test_short_press_does_not_reset(self):
        node = self.make_node()

        node._handle_reset_button(True, 10.0)
        self.assertTrue(node.reference_publish_paused)
        node._handle_reset_button(False, 10.99)

        self.assertEqual(node.robot.reset_calls, 0)
        self.assertEqual(node.recorder.skill_calls, [])
        self.assertIsNotNone(node.limiter)
        self.assertFalse(node.reset_button_down)
        self.assertFalse(node.reference_publish_paused)

    def test_long_press_resets_robot_caches_and_skill(self):
        node = self.make_node()

        node._handle_reset_button(True, 10.0)
        self.assertTrue(node.reference_publish_paused)
        node._handle_reset_button(True, 10.5)
        node._handle_reset_button(False, 11.0)

        self.assertEqual(node.robot.reset_calls, 1)
        self.assertEqual(
            node.recorder.skill_calls,
            [("tiangong2pro.teleop_test", "test instruction")],
        )
        self.assertIsNone(node.limiter)
        self.assertIsNone(node.frozen_left_pose)
        self.assertEqual(node.model_gripper.filtered, {"left": 0.0, "right": 0.0})
        self.assertEqual(node.model_gripper.command, {"left": 0.0, "right": 0.0})
        self.assertIsNone(node.applied_action)
        self.assertIsNone(node.last_state)
        self.assertEqual(node.segments.frame_count, 0)
        self.assertEqual(len(node.policy_actions), 0)
        self.assertEqual(len(node.policy_faults), 0)
        self.assertEqual(len(node.policy_acks), 0)
        self.assertEqual(node.teleop, {})
        self.assertFalse(node.rebase_human_origin)
        self.assertFalse(node.human_gripper_session)
        self.assertEqual(node.human_gripper, {})
        self.assertFalse(node.waiting_for_settle)
        self.assertIsNone(node.settle_since)
        self.assertEqual(node.settled_ticks, 0)
        self.assertIsNone(node.settle_previous_action)
        self.assertFalse(node.reference_publish_paused)

    def test_long_press_is_ignored_when_not_idle(self):
        cases = (
            "active_episode",
            "episode_start",
            "pending_save",
            "pending_start",
        )
        for case in cases:
            with self.subTest(case=case):
                node = self.make_node()
                if case == "active_episode":
                    node.runtime.begin_episode(0.0)
                elif case == "episode_start":
                    node.recorder.episode_start = True
                elif case == "pending_save":
                    node.recorder.pending_save_episode = True
                else:
                    node.pending_start = True

                node._handle_reset_button(True, 10.0)
                self.assertFalse(node.reference_publish_paused)
                node._handle_reset_button(False, 12.0)

                self.assertEqual(node.robot.reset_calls, 0)
                self.assertEqual(node.recorder.skill_calls, [])
                self.assertIsNotNone(node.limiter)
                self.assertIsNotNone(node.applied_action)
                self.assertEqual(node.frozen_left_pose.tolist(), np.ones(9).tolist())

    def test_reset_failure_keeps_control_caches(self):
        node = self.make_node()
        node.robot.fail = True

        node._handle_reset_button(True, 10.0)
        node._handle_reset_button(False, 12.0)

        self.assertEqual(node.robot.reset_calls, 1)
        self.assertEqual(node.recorder.skill_calls, [])
        self.assertIsNotNone(node.limiter)
        self.assertIsNotNone(node.applied_action)
        self.assertEqual(node.frozen_left_pose.tolist(), np.ones(9).tolist())
        self.assertEqual(node.model_gripper.filtered["left"], 0.5)
        self.assertFalse(node.reference_publish_paused)

    def test_paused_reference_skips_pose_but_keeps_publishing_grippers(self):
        class Publisher:
            def __init__(self):
                self.messages = []

            def publish(self, message):
                self.messages.append(message)

        node = self.make_node()
        action_pub = Publisher()
        left_pub = Publisher()
        right_pub = Publisher()
        node.robot.pub_dict = {
            "action": action_pub,
            "left_gripper": left_pub,
            "right_gripper": right_pub,
        }
        node.reference_publish_paused = False
        node.last_reference_publish_at = None

        with mock.patch(
            "robot_data_collection.node.policy_collection.policy_collection_node.time.monotonic",
            return_value=123.0,
        ):
            node._publish_action(action(gripper=0.5))

        self.assertEqual(len(action_pub.messages), 1)
        self.assertEqual(node.last_reference_publish_at, 123.0)
        self.assertEqual(len(left_pub.messages), 1)
        self.assertEqual(len(right_pub.messages), 1)

        node.reference_publish_paused = True
        node._publish_action(action(gripper=0.5))

        self.assertEqual(len(action_pub.messages), 1)
        self.assertEqual(len(left_pub.messages), 2)
        self.assertEqual(len(right_pub.messages), 2)
        self.assertAlmostEqual(left_pub.messages[-1].data, 0.5)

        node.reference_publish_paused = False
        node._publish_action(action(gripper=0.5), publish_reference=False)

        self.assertEqual(len(action_pub.messages), 1)
        self.assertEqual(len(left_pub.messages), 3)
        self.assertEqual(len(right_pub.messages), 3)

    def test_wait_uses_remaining_mpc_reference_timeout(self):
        node = self.make_node()
        node.last_reference_publish_at = 10.0

        with (
            mock.patch(
                "robot_data_collection.node.policy_collection.policy_collection_node.time.monotonic",
                return_value=10.5,
            ),
            mock.patch(
                "robot_data_collection.node.policy_collection.policy_collection_node.time.sleep"
            ) as sleep,
        ):
            node._wait_for_mpc_reference_timeout()

        sleep.assert_called_once()
        self.assertAlmostEqual(sleep.call_args.args[0], 1.7)

    def test_reset_waits_before_calling_robot_reset(self):
        node = self.make_node()
        events = []
        node._wait_for_mpc_reference_timeout = lambda: events.append("wait")
        node.robot.reset = lambda: events.append("robot_reset")

        node._handle_reset_button(True, 10.0)
        node._handle_reset_button(False, 11.0)

        self.assertEqual(events, ["wait", "robot_reset"])


class IdleTeleopTests(unittest.TestCase):
    class Robot:
        def __init__(self):
            self.gripper_state = {side: {"cmd": 0.0} for side in ("left", "right")}
            self.current_position = np.zeros(3)
            self.origins = {side: np.zeros(3) for side in ("left", "right")}

        def get_state(self):
            return state_for_action(action(position=float(self.current_position[0])))

        def set_new_origin(self, side):
            self.origins[side] = self.current_position.copy()

        def abs_quat_to_rot6d(self, raw, side, **kwargs):
            return {
                "raw_vr_data": np.concatenate(
                    (
                        self.origins[side] + raw[:3],
                        IDENTITY_ROT6D,
                        [self.gripper_state[side]["cmd"]],
                    )
                )
            }

    def test_idle_tick_publishes_teleop_without_recording(self):
        class Recorder:
            episode_start = False

            def __init__(self):
                self.frames = 0

            def add_frame_with_source(self, *args, **kwargs):
                self.frames += 1

        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.robot = self.Robot()
        node.recorder = Recorder()
        node.safety_limits = SafetyLimits()
        node.limiter = None
        node.applied_action = None
        node.frozen_left_pose = None
        node.last_state = None
        node.pending_start = False
        node.pending_finalize = None
        node.policy_actions = deque()
        node.policy_faults = deque()
        node.policy_acks = deque()
        raw = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        node.teleop = {"left": (raw, True, time.monotonic())}
        node.rebase_human_origin = False
        node.human_gripper_session = False
        node.human_gripper = {}
        node.waiting_for_settle = False
        node.settle_since = None
        node.settled_ticks = 0
        node.settle_previous_action = None
        published = []
        node._publish_action = lambda value, publish_reference=True: published.append(
            (value, publish_reference)
        )

        node._tick(time.monotonic())

        self.assertEqual(len(published), 1)
        self.assertTrue(published[0][1])
        self.assertAlmostEqual(published[0][0][0], 0.05)
        self.assertEqual(node.recorder.frames, 0)
        self.assertEqual(node.runtime.mode, ControlMode.IDLE)
        self.assertFalse(node.runtime.episode_active)

    def test_idle_release_stops_reference_publication(self):
        class Recorder:
            episode_start = False

        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.robot = self.Robot()
        node.robot.current_position = np.array([0.08, 0.0, 0.0])
        node.recorder = Recorder()
        node.safety_limits = SafetyLimits()
        old_target = action(position=0.5)
        node.limiter = ActionSafetyLimiter(old_target, node.safety_limits)
        node.applied_action = old_target.copy()
        node.frozen_left_pose = None
        node.last_state = None
        node.pending_start = False
        node.pending_finalize = None
        node.policy_actions = deque()
        node.policy_faults = deque()
        node.policy_acks = deque()
        node.teleop = {
            "left": (np.zeros(8), False, time.monotonic()),
        }
        node.rebase_human_origin = False
        node.human_gripper_session = False
        node.human_gripper = {}
        node.waiting_for_settle = False
        node.settle_since = None
        node.settled_ticks = 0
        node.settle_previous_action = None
        published = []
        node._publish_action = lambda value, publish_reference=True: published.append(
            (value, publish_reference)
        )

        node._tick(time.monotonic())

        self.assertEqual(len(published), 1)
        self.assertFalse(published[0][1])
        np.testing.assert_allclose(published[0][0][:3], [0.08, 0.0, 0.0])
        self.assertFalse(node._human_action_requested)

    def test_policy_waiting_still_publishes_without_human_trigger(self):
        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.runtime.begin_episode(0.0)
        node.robot = self.Robot()
        node.recorder = mock.Mock(episode_start=True)
        node.safety_limits = SafetyLimits()
        node.limiter = ActionSafetyLimiter(action(), node.safety_limits)
        node.applied_action = action()
        node.frozen_left_pose = None
        node.last_state = None
        node.pending_start = False
        node.pending_finalize = None
        node.policy_actions = deque()
        node.policy_faults = deque()
        node.policy_acks = deque()
        node.teleop = {}
        node.waiting_for_settle = False
        node.settle_since = None
        node.settled_ticks = 0
        node.settle_previous_action = None
        node._human_pose_active = False
        node._images_fresh = lambda now: True
        node._record_current_frame = lambda: None
        node._model_observation = lambda state: {}
        node._send_pickled = lambda *args: None
        published = []
        node._publish_action = lambda value, publish_reference=True: published.append(
            (value, publish_reference)
        )

        node._tick(time.monotonic())

        self.assertEqual(len(published), 1)
        self.assertTrue(published[0][1])


class HumanGripperTests(unittest.TestCase):
    class Robot:
        def __init__(self):
            self.gripper_state = {side: {"cmd": 0.0} for side in ("left", "right")}
            self.arm_conversions = 0
            self.current_position = np.zeros(3)
            self.origins = {side: np.zeros(3) for side in ("left", "right")}

        def set_new_origin(self, side):
            self.origins[side] = self.current_position.copy()

        def abs_quat_to_rot6d(self, raw, side, **kwargs):
            self.arm_conversions += 1
            return {
                "raw_vr_data": np.concatenate(
                    (
                        self.origins[side] + raw[:3],
                        IDENTITY_ROT6D,
                        [self.gripper_state[side]["cmd"]],
                    )
                )
            }

    def make_node(self, gripper: float = 0.0):
        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.runtime.begin_episode(0.0)
        node.runtime.mark_policy_observation_sent(0.1)
        node.runtime.request_pause()
        node.applied_action = action(gripper=gripper)
        node.frozen_left_pose = None
        node.last_state = state_for_action(node.applied_action)
        node.limiter = ActionSafetyLimiter(node.applied_action, SafetyLimits())
        node.rebase_human_origin = False
        node.robot = self.Robot()
        node.teleop = {}
        node.human_gripper_session = False
        node.human_gripper = {}
        return node

    def send_trigger(self, node, side: str, value: float, valid: bool = False):
        raw = np.array([0.0] * 7 + [value], dtype=np.float64)
        node._handle_event(
            {
                "id": "action_l" if side == "left" else "action_r",
                "value": _TeleopValue(raw),
                "metadata": {"is_valid": valid},
            }
        )

    def test_full_trigger_gesture_toggles_and_holds_without_hand_trigger(self):
        node = self.make_node(0.0)

        self.send_trigger(node, "left", 0.95)
        self.assertEqual(node._human_target()[9], 0.0)
        self.assertFalse(node._human_action_requested)

        self.send_trigger(node, "left", 0.05)
        target = node._human_target()
        self.assertIsNotNone(target)
        self.assertEqual(target[9], 1.0)
        self.assertTrue(node._human_action_requested)
        np.testing.assert_allclose(target[:9], node.applied_action[:9])
        self.assertEqual(node.robot.arm_conversions, 0)

        self.send_trigger(node, "left", 0.5)
        self.assertEqual(node._human_target()[9], 1.0)
        node.applied_action = action(gripper=1.0)
        self.assertEqual(node._human_target()[9], 1.0)
        self.assertFalse(node._human_action_requested)

    def test_partial_trigger_motion_does_not_toggle(self):
        node = self.make_node(0.0)

        self.send_trigger(node, "left", 0.5)
        self.send_trigger(node, "left", 0.05)
        self.assertEqual(node._human_target()[9], 0.0)
        self.assertFalse(node._human_action_requested)

        self.send_trigger(node, "left", 0.95)
        self.send_trigger(node, "left", 0.2)
        self.assertEqual(node._human_target()[9], 0.0)
        self.assertFalse(node._human_action_requested)

        self.send_trigger(node, "left", 0.05)
        self.assertEqual(node._human_target()[9], 1.0)

    def test_repeated_hold_and_release_toggle_only_once(self):
        node = self.make_node(0.0)
        for trigger in (0.95, 0.99, 0.97):
            self.send_trigger(node, "left", trigger)
        self.send_trigger(node, "left", 0.05)
        self.assertEqual(node._human_target()[9], 1.0)

        node.applied_action = action(gripper=1.0)
        self.send_trigger(node, "left", 0.05)
        self.assertEqual(node._human_target()[9], 1.0)
        self.assertFalse(node._human_action_requested)

        self.send_trigger(node, "left", 0.95)
        self.send_trigger(node, "left", 0.05)
        self.assertEqual(node._human_target()[9], 0.0)

    def test_first_toggle_starts_from_current_applied_state(self):
        for current, expected in ((0.2, 1.0), (0.8, 0.0)):
            with self.subTest(current=current):
                node = self.make_node(current)
                self.send_trigger(node, "left", 0.95)
                self.send_trigger(node, "left", 0.05)
                self.assertEqual(node._human_target()[9], expected)

    def test_left_and_right_grippers_toggle_independently(self):
        node = self.make_node(0.0)

        self.send_trigger(node, "left", 0.95)
        self.send_trigger(node, "left", 0.05)
        target = node._human_target()
        self.assertEqual(target[9], 1.0)
        self.assertEqual(target[19], 0.0)

        self.send_trigger(node, "right", 0.95)
        self.send_trigger(node, "right", 0.05)
        target = node._human_target()
        self.assertEqual(target[9], 1.0)
        self.assertEqual(target[19], 1.0)

    def test_latched_gripper_keeps_ramping_after_teleop_becomes_stale(self):
        node = self.make_node(0.0)
        self.send_trigger(node, "left", 0.95)
        self.send_trigger(node, "left", 0.05)
        raw, _, _ = node.teleop["left"]
        node.teleop["left"] = (raw, False, time.monotonic() - 1.0)
        node.applied_action = action(gripper=0.25)

        target = node._human_target()

        self.assertIsNotNone(target)
        self.assertEqual(target[9], 1.0)
        np.testing.assert_allclose(target[:9], node.applied_action[:9])

    def test_valid_arm_packet_preserves_latched_gripper(self):
        node = self.make_node(0.0)
        self.send_trigger(node, "left", 0.95)
        self.send_trigger(node, "left", 0.05)
        self.send_trigger(node, "left", 0.05, valid=True)

        target = node._human_target()

        self.assertIsNotNone(target)
        self.assertEqual(target[9], 1.0)
        self.assertEqual(node.robot.arm_conversions, 1)

    def test_release_holds_measured_pose_and_rebases_limiter(self):
        node = self.make_node(0.0)
        measured = action(position=0.08)
        stale_target = action(position=0.5)
        node.applied_action = stale_target.copy()
        node.last_state = state_for_action(measured)
        node.limiter = ActionSafetyLimiter(stale_target, SafetyLimits())
        node.teleop["left"] = (np.zeros(8), False, time.monotonic())

        target = node._human_target()

        np.testing.assert_allclose(target[:9], measured[:9])
        np.testing.assert_allclose(node.limiter.current[:9], measured[:9])
        self.assertFalse(node._human_action_requested)

    def test_stale_teleop_holds_measured_pose(self):
        node = self.make_node(0.0)
        measured = action(position=0.08)
        stale_target = action(position=0.5)
        node.applied_action = stale_target.copy()
        node.last_state = state_for_action(measured)
        node.limiter = ActionSafetyLimiter(stale_target, SafetyLimits())
        node.teleop["left"] = (np.zeros(8), True, time.monotonic() - 1.0)

        target = node._human_target()

        np.testing.assert_allclose(target[:9], measured[:9])
        np.testing.assert_allclose(node.limiter.current[:9], measured[:9])
        self.assertFalse(node._human_action_requested)

    def test_release_stops_only_released_arm_while_other_arm_remains_valid(self):
        node = self.make_node(0.0)
        measured = action(position=0.08)
        measured[10:19] = np.concatenate(([0.03, 0.0, 0.0], IDENTITY_ROT6D))
        stale_target = action(position=0.5)
        stale_target[10:19] = np.concatenate(([0.4, 0.0, 0.0], IDENTITY_ROT6D))
        node.applied_action = stale_target.copy()
        node.last_state = state_for_action(measured)
        node.limiter = ActionSafetyLimiter(stale_target, SafetyLimits())
        node.teleop = {
            "left": (np.zeros(8), False, time.monotonic()),
            "right": (np.array([0.1, 0, 0, 0, 0, 0, 0, 0.0]), True, time.monotonic()),
        }

        target = node._human_target()

        np.testing.assert_allclose(target[:9], measured[:9])
        np.testing.assert_allclose(target[10:13], [0.1, 0.0, 0.0])
        np.testing.assert_allclose(node.limiter.current[:9], measured[:9])
        np.testing.assert_allclose(node.limiter.current[10:13], [0.4, 0.0, 0.0])
        self.assertTrue(node._human_action_requested)

    def test_release_reanchors_origin_before_next_hand_trigger(self):
        node = self.make_node(0.0)
        raw = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])

        node.teleop["left"] = (raw, True, time.monotonic())
        target = node._human_target()
        np.testing.assert_allclose(target[:3], [0.1, 0.0, 0.0])

        node.robot.current_position = np.array([0.1, 0.0, 0.0])
        node.last_state = state_for_action(action(position=0.1))
        released = raw.copy()
        released[:3] = 0.0
        node.teleop["left"] = (released, False, time.monotonic())
        target = node._human_target()
        np.testing.assert_allclose(target[:3], [0.1, 0.0, 0.0])
        np.testing.assert_allclose(node.robot.origins["left"], [0.1, 0.0, 0.0])

        node.teleop["left"] = (released, True, time.monotonic())
        target = node._human_target()
        np.testing.assert_allclose(target[:3], [0.1, 0.0, 0.0])


class LeftArmFreezeTests(unittest.TestCase):
    @staticmethod
    def measured_action(left_x: float = 0.12, right_x: float = 0.3):
        result = action()
        result[:3] = [left_x, 0.0, 0.0]
        result[10:13] = [right_x, 0.0, 0.0]
        return result

    def test_model_action_keeps_left_arm_frozen(self):
        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.runtime.begin_episode(0.0)
        node.runtime.mark_policy_observation_sent(0.1)
        node.model_gripper = RobotClientGripperController()
        measured = self.measured_action(left_x=0.12)
        node.frozen_left_pose = measured[:9].copy()
        model_target = action(position=0.5)
        model_target[10:13] = [0.4, 0.1, 0.2]
        node.policy_actions = deque([{"epoch": 1, "action": model_target}])

        output = node._policy_action_for_tick(0.2)

        np.testing.assert_allclose(output[:9], measured[:9])
        np.testing.assert_allclose(output[10:13], [0.4, 0.1, 0.2])

    def test_human_left_trigger_is_ignored_while_left_arm_is_frozen(self):
        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.runtime.begin_episode(0.0)
        node.runtime.mark_policy_observation_sent(0.1)
        node.runtime.request_pause()
        measured = self.measured_action(left_x=0.12, right_x=0.3)
        node.frozen_left_pose = measured[:9].copy()
        node.applied_action = measured.copy()
        node.last_state = state_for_action(measured)
        node.limiter = ActionSafetyLimiter(measured, SafetyLimits())
        node.robot = HumanGripperTests.Robot()
        node.teleop = {
            "left": (
                np.array([0.2, 0, 0, 0, 0, 0, 0, 0.0]),
                True,
                time.monotonic(),
            ),
        }
        node.rebase_human_origin = False
        node.human_gripper_session = False
        node.human_gripper = {}

        target = node._human_target()

        np.testing.assert_allclose(target[:9], measured[:9])
        self.assertEqual(node.robot.arm_conversions, 0)
        self.assertFalse(node._human_action_requested)

        node.teleop["right"] = (
            np.array([0.1, 0, 0, 0, 0, 0, 0, 0.0]),
            True,
            time.monotonic(),
        )
        target = node._human_target()

        np.testing.assert_allclose(target[:9], measured[:9])
        np.testing.assert_allclose(target[10:13], [0.1, 0.0, 0.0])
        self.assertEqual(node.robot.arm_conversions, 1)
        self.assertTrue(node._human_action_requested)

    def test_resume_settle_uses_frozen_left_pose(self):
        node = object.__new__(PolicyCollectionNode)
        node.frozen_left_pose = self.measured_action(left_x=0.2)[:9].copy()
        node.waiting_for_settle = True
        node.settle_since = 0.0
        node.settled_ticks = 0
        node.settle_previous_action = None
        node.settle_ticks_required = 2
        node.settle_position_tolerance = 0.001
        node.settle_rotation_tolerance = 0.001
        node.settle_timeout = 5.0
        node.safety_limits = SafetyLimits()
        measured = self.measured_action(left_x=0.1, right_x=0.3)
        node.last_state = state_for_action(measured)
        node.applied_action = measured.copy()

        self.assertFalse(node._update_settle(0.1))
        self.assertFalse(node._update_settle(0.2))
        self.assertTrue(node._update_settle(0.3))

        np.testing.assert_allclose(node.applied_action[:3], [0.15, 0.0, 0.0])
        np.testing.assert_allclose(node.limiter.current[:3], [0.15, 0.0, 0.0])
        np.testing.assert_allclose(node.applied_action[10:13], [0.3, 0.0, 0.0])

    def test_episode_lifecycle_captures_and_clears_left_freeze(self):
        class Recorder:
            episode_start = False
            pending_save_episode = False

            def __init__(self):
                self.saved = 0
                self.skill_calls = []

            def set_current_skill(self, skill_id, instruction):
                self.skill_calls.append((skill_id, instruction))

            def toggle_recording(self):
                self.episode_start = not self.episode_start
                return self.episode_start

            def save_episode(self, quality, add_meta=None):
                self.saved += 1

        node = object.__new__(PolicyCollectionNode)
        node.runtime = ControlRuntime()
        node.segments = SegmentTracker()
        node.last_state = state_for_action(self.measured_action(left_x=0.12))
        node.recorder = Recorder()
        node.initial_skill_id = "tiangong2pro.teleop_test"
        node.initial_skill_instruction = "test instruction"
        node.pending_start = True
        node.waiting_for_settle = False
        node.rebase_human_origin = False
        node.human_gripper_session = False
        node._send_policy_command = lambda command: None

        node._start_episode(0.0)

        np.testing.assert_allclose(
            node.frozen_left_pose,
            [0.12, 0.0, 0.0, *IDENTITY_ROT6D],
        )

        node.pending_finalize = ("success", "status_smooth", False)
        node.task = "task"
        node.limiter = object()
        node.applied_action = action()
        node.rebase_human_origin = True
        node._begin_finalize()

        self.assertIsNone(node.frozen_left_pose)
        self.assertEqual(node.recorder.saved, 1)


if __name__ == "__main__":
    unittest.main()

"""
dora wrapper around the Tiangong 2 Pro teleop controller.

Ported from dora_nodes/astrabot/robot_control_node_odom.py. Differences:

- no chassis outputs (the Tiangong 2 Pro has a fixed base),
- gripper command topics come from env (see the controller),
- output ids follow the tiangong2pro feature schema.

The action cadence is unchanged: joint deltas are accumulated over a 67 ms
window so each recorded action covers exactly one 15 Hz collection frame.
"""

import os
import sys
import time
import dora
import rclpy
import pyarrow as pa
import numpy as np
from typing import Dict, Callable, Optional, Any, Literal
from dataclasses import dataclass

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from robot_control_tiangong2pro import Tiangong2ProRobotController


@dataclass
class NodeConfig:
    """Node configuration parameters"""
    teleop_mode: bool = True
    robot_type: str = "tiangong2pro"
    output_raw_vr: bool = True
    output_filter_vr: bool = True
    enable_vr_filter: bool = True

    @classmethod
    def from_env(cls) -> 'NodeConfig':
        """Create configuration from environment variables"""
        return cls(
            teleop_mode=bool(int(os.getenv("TELEOP_MODE", 1))),
            robot_type=os.getenv("ROBOT_TYPE", "tiangong2pro"),
            output_raw_vr=bool(int(os.getenv("OUTPUT_RAW_VR", 1))),
            output_filter_vr=bool(int(os.getenv("OUTPUT_FILTERED_VR", 1))),
            enable_vr_filter=bool(int(os.getenv("ENABLE_VR_FILTER", 1)))
        )


class Tiangong2ProRobotNode:
    """
    Tiangong 2 Pro robot node,
    responsible for handling robot control,
    state management and teleoperation
    """

    def __init__(self, config: Optional[NodeConfig] = None):
        rclpy.init()

        # Configuration
        self.config = config or NodeConfig.from_env()
        self._validate_config()

        # Components
        self.robot: Optional[Tiangong2ProRobotController] = None
        self.node: Optional[dora.Node] = None

        # State
        self.arm_step_flags = {'left': False, 'right': False}
        self.reset_count = 0
        self.reset_count_flag = False
        self.renew_ee_pose_flag = False
        self.renew_ee_pose_count = 0

        # Track previous joint positions for computing joint angle deltas
        self.prev_joint_positions = {'left': None, 'right': None}
        # Time-based accumulation: collect joint deltas over exactly 67 ms
        # to match the data_buffer recording cadence (15 Hz).
        self.accumulated_joint_delta = {'left': None, 'right': None}
        self.last_action_publish_time = time.perf_counter()
        self.ACTION_PUBLISH_INTERVAL = 0.067  # 67 ms = 15 Hz

        # Event handlers
        self.input_handlers: Dict[str, Callable] = {
            "action_l": lambda event: self._handle_teleop_action(event, 'left'),
            "action_r": lambda event: self._handle_teleop_action(event, 'right'),
            "state_tick": self._handle_state_tick,
            "pub_tick": self._handle_step_tick,
            "time_tick": self._handle_time_tick,
            "stop": self._handle_stop,
            "reset": self._handle_reset,
        }

    def _validate_config(self):
        """Validate and adjust configuration"""
        if not self.config.output_raw_vr and not self.config.output_filter_vr:
            print("[tiangong2pro_robot_node]: Warning: Both outputs disabled. Enabling filtered output.")
            self.config.output_filter_vr = True

        if not self.config.enable_vr_filter and self.config.output_filter_vr:
            print("[tiangong2pro_robot_node]: Info: Filtering disabled. 'Filtered' output will be raw data.")

    def setup(self) -> None:
        """Initialize robot controller and node"""
        try:
            self.robot = Tiangong2ProRobotController(robot_type=self.config.robot_type,
                                                     enable_filter=self.config.enable_vr_filter)
            self.robot.setup()
            print("[tiangong2pro_robot_node]: Robot was initialized ...")

            self.node = dora.Node()
            print("[tiangong2pro_robot_node]: Node was initialized ...")
        except Exception as e:
            print(f"[tiangong2pro_robot_node]: Setup failed: {e} ...")
            raise

    def _handle_teleop_action(self, event: Any, side: Literal['left', 'right']) -> None:
        """Handle teleop action for one arm"""
        try:
            metadata = event["metadata"]
            is_action_valid = metadata.get("is_valid", True)
            action = event["value"].to_numpy()

            self.robot.step_gripper(action, side)

            if is_action_valid:
                if self.config.teleop_mode:
                    # Compute target EE pose for robot control (used by step_teleop).
                    # The raw pose is no longer sent as action_{side} — joint deltas
                    # are computed and sent from _handle_state_tick instead.
                    abs_vr_data = self.robot.abs_quat_to_rot6d(
                        action, side,
                        return_raw=False,  # raw pose not needed for output
                        return_filtered=self.config.output_filter_vr,
                    )

                    # Only send filtered VR data (if enabled) for debugging/monitoring.
                    # The actual recorded action (joint delta) is published from _handle_state_tick.
                    if self.config.output_filter_vr and 'filter_vr_data' in abs_vr_data:
                        self.node.send_output(f"action_{side}_filter", pa.array(abs_vr_data['filter_vr_data']))

                    self.reset_count = 0
                self.arm_step_flags[side] = True
            else:
                if self.config.teleop_mode:
                    self.robot.set_new_origin(side)
                self.arm_step_flags[side] = False
        except Exception as e:
            print(f"[tiangong2pro_robot_node]: Error handling teleop {side} action: {e} ...")

    def _handle_state_tick(self, event: Any = None) -> None:
        """Handle state update and publish joint-angle-delta actions.

        Joint deltas are accumulated over a precise 67 ms window using
        perf_counter, so each published action represents the full joint
        motion over one data-collection frame (15 Hz), not just a single
        10 ms state-tick slice.
        """
        try:
            states = self.robot.get_state()
            if states is None:
                return

            # Publish observation states (ee_pose, joint_angle, gripper, head)
            for key, value in states.items():
                if isinstance(value, (int, float)):
                    self.node.send_output(key, pa.array([value]))
                else:
                    self.node.send_output(key, pa.array(value))

            # Accumulate joint angle deltas each state tick (~10 ms).
            for side in ['left', 'right']:
                current_joints = np.array(self.robot.joint_positions[side], dtype=np.float32)
                if self.prev_joint_positions[side] is not None:
                    tick_delta = current_joints - self.prev_joint_positions[side]
                    if self.accumulated_joint_delta[side] is None:
                        self.accumulated_joint_delta[side] = tick_delta.copy()
                    else:
                        self.accumulated_joint_delta[side] += tick_delta
                self.prev_joint_positions[side] = current_joints.copy()

            # Publish accumulated deltas exactly every 67 ms.
            now = time.perf_counter()
            if now - self.last_action_publish_time >= self.ACTION_PUBLISH_INTERVAL:
                self.last_action_publish_time = now
                for side in ['left', 'right']:
                    if self.accumulated_joint_delta[side] is not None:
                        # Action = [Δj1, ..., Δj7, gripper_cmd]
                        action_data = np.concatenate([
                            self.accumulated_joint_delta[side],
                            [self.robot.gripper_state[side]['cmd']]
                        ]).astype(np.float32)
                        self.node.send_output(f"action_{side}", pa.array(action_data))
                # Reset accumulators after publish.
                self.accumulated_joint_delta = {'left': None, 'right': None}

        except Exception as e:
            print(f"[tiangong2pro_robot_node]: Error handling state tick: {e} ...")

    def _handle_time_tick(self, event: Any = None) -> None:
        """Handle time count update"""
        if self.renew_ee_pose_flag:
            self.renew_ee_pose_count += 1
            if self.renew_ee_pose_count > 10:
                self.renew_ee_pose_flag = False
                self.renew_ee_pose_count = 0
                self.robot.renew_ee_pose()

        if self.reset_count_flag:
            self.reset_count += 1
        else:
            self.reset_count = 0

    def _handle_step_tick(self, event: Any = None) -> None:
        """Handle step control"""
        if any(self.arm_step_flags.values()):
            self.robot.step_teleop()

    def _handle_stop(self, event: Any = None) -> bool:
        """Handle stop signal"""
        print("[tiangong2pro_robot_node]: stop signal was received ...")
        try:
            print("[tiangong2pro_robot_node]: reset robot before stopping ...")
        except Exception as e:
            print(f"[tiangong2pro_robot_node]: reset error: {e} ...")
        return True

    def _handle_reset(self, event: Any) -> None:
        """Handle reset signal"""
        try:
            pressed = event["value"][0].as_py()

            if pressed:
                self.reset_count_flag = True
                self.reset_count = 0
            else:
                if self.reset_count > 10:
                    print("[tiangong2pro_robot_node]: Resetting robot ...")
                    self.robot.reset()
                    self.renew_ee_pose_flag = True
                self.reset_count_flag = False
                self.reset_count = 0

        except Exception as e:
            print(f"[tiangong2pro_robot_node]: Error handling reset: {e} ...")

    def _process_input_event(self, event: Dict) -> bool:
        """Process input event"""

        dora_id = event["id"]

        if dora_id not in self.input_handlers:
            print(f"[tiangong2pro_robot_node]: Unknown input ID: {dora_id} ...")
            return False

        handler = self.input_handlers[dora_id]

        try:
            if dora_id == "stop":
                return handler(event)
            else:
                handler(event)
                return False
        except Exception as e:
            print(f"[tiangong2pro_robot_node]: Error processing {dora_id}: {e} ...")
            return False

    def cleanup(self) -> None:
        try:
            print("[tiangong2pro_robot_node]: closing robot connection ...")
            # Shut the context down first (that is what unblocks the spin
            # threads), then join them. Leaving a joinable thread behind at
            # interpreter exit aborts the process with SIGABRT.
            rclpy.shutdown()
            if self.robot is not None:
                self.robot.stop_spin_thread()
            print("[tiangong2pro_robot_node]: robot connection closed ...")
        except Exception as e:
            print(f"[tiangong2pro_robot_node]: closing error: {e} ...")

    def run(self) -> None:
        if self.node is None:
            raise RuntimeError("Node not initialized. Call setup() first.")

        try:
            for event in self.node:
                if event["type"] == "INPUT":
                    should_exit = self._process_input_event(event)
                    if should_exit:
                        break
        except KeyboardInterrupt:
            print("[tiangong2pro_robot_node]: Received keyboard interrupt ...")
        except Exception as e:
            print(f"[tiangong2pro_robot_node]: Unexpected error in main loop: {e} ...")
        finally:
            self.cleanup()
            print("[tiangong2pro_robot_node]: node was exited ...")


def main():
    robot_node = Tiangong2ProRobotNode()
    robot_node.setup()
    robot_node.run()


if __name__ == "__main__":
    main()

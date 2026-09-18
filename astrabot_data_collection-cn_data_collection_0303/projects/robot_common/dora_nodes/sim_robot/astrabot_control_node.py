import os
import rclpy
import dora
import pyarrow as pa
from typing import Dict, Callable, Optional, Any, Literal
from dataclasses import dataclass

from robot_common.robot_setups.astrabot.astrabot_control import AstrabotControl



@dataclass
class NodeConfig:
    """
    Node configuration parameters
    """
    teleop_mode: bool = True
    robot_type: Literal['evt1b', 'evt11'] = "evt1b"
    output_raw_vr: bool = True
    output_filter_vr: bool = True
    enable_vr_filter: bool = True

    @classmethod
    def from_env(cls) -> 'NodeConfig':
        """
        Create configuration from environment variables
        """
        return cls(
            teleop_mode=bool(int(os.getenv("TELEOP_MODE", 1))),
            robot_type=os.getenv("ROBOT_TYPE", "evt1b"),
            output_raw_vr=bool(int(os.getenv("OUTPUT_RAW_VR", 1))),
            output_filter_vr=bool(int(os.getenv("OUTPUT_FILTERED_VR", 1))),
            enable_vr_filter=bool(int(os.getenv("ENABLE_VR_FILTER", 1)))
        )



class AstrabotControlNode:
    """
    Astrabot robot node, 
    responsible for handling robot control, 
    state management and teleoperation
    """

    def __init__(self, config: Optional[NodeConfig] = None):
        rclpy.init()

        # Configuration
        self.config = config or NodeConfig.from_env()
        self._validate_config()

        # Components
        self.robot: Optional[AstrabotControl] = None
        self.node: Optional[dora.Node] = None

        # State
        self.arm_step_flags = {'left': False, 'right': False}
        self.reset_count = 0
        self.reset_count_flag = False
        self.renew_ee_pose_flag = False
        self.renew_ee_pose_count = 0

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
        """
        Validate and adjust configuration
        """
        if not self.config.output_raw_vr and not self.config.output_filter_vr:
            print("[AstrabotRobotNode]: Warning: Both outputs disabled. Enabling filtered output.")
            self.config.output_filter_vr = True
            
        if not self.config.enable_vr_filter and self.config.output_filter_vr:
            print("[AstrabotRobotNode]: Info: Filtering disabled. 'Filtered' output will be raw data.")


    def setup(self) -> None:
        """
        Initialize robot controller and node
        """
        try:
            self.robot = AstrabotControl(robot_type=self.config.robot_type, 
                                        enable_filter = self.config.enable_vr_filter)
            self.robot.setup()
            self.node = dora.Node()
            print("[astrabot_robot_node]: Robot was initialized ...")
        except Exception as e:
            print(f"[astrabot_robot_node]: Setup failed: {e} ...")
            raise


    def _handle_teleop_action(self, event: Any, side: Literal['left', 'right']) -> None:
        """
        Handle teleop action for left arm
        """
        try:
            metadata = event["metadata"]
            is_action_valid = metadata.get("is_valid", True)
            action = event["value"].to_numpy()

            self.robot.step_gripper(action, side)

            if is_action_valid:
                if self.config.teleop_mode:
                    # Get VR data with configurable output options
                    abs_vr_data = self.robot.abs_quat_to_rot6d(
                        action, side, 
                        return_raw=self.config.output_raw_vr, 
                        return_filtered=self.config.output_filter_vr,
                    )
                    # Send outputs based on configuration
                    if self.config.output_raw_vr and 'raw_vr_data' in abs_vr_data:
                        self.node.send_output(f"action_{side}", pa.array(abs_vr_data["raw_vr_data"]))
                    if self.config.output_filter_vr and 'filter_vr_data' in abs_vr_data:
                        self.node.send_output(f"action_{side}_filter", pa.array(abs_vr_data['filter_vr_data']))

                    self.reset_count = 0
                self.arm_step_flags[side] = True
            else:
                if self.config.teleop_mode:
                    self.robot.set_new_origin(side)
                self.arm_step_flags[side] = False
        except Exception as e:
            print(f"[astrabot_robot_node]: Error handling teleop {side} action: {e} ...")


    def _handle_state_tick(self, event: Any = None) -> None:
        """
        Handle state update
        """
        try:
            states = self.robot.get_state()
            if states is None:
                return

            for key, value in states.items():
                if isinstance(value, (int, float)):
                    self.node.send_output(key, pa.array([value]))
                else:
                    self.node.send_output(key, pa.array(value))
        except Exception as e:
            print(f"[astrabot_robot_node]: Error handling state tick: {e} ...")


    def _handle_time_tick(self, event: Any = None) -> None:
        """
        Handle time count update
        """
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
        """
        Handle step control
        """
        if any(self.arm_step_flags.values()):
            self.robot.step_teleop()


    def _handle_stop(self, event: Any = None) -> bool:
        """
        Handle stop signal
        """
        print("[astrabot_robot_node]: stop signal was received ...")
        try:
            print("[astrabot_robot_node]: reset robot before stopping ...")
        except Exception as e:
            print(f"[astrabot_robot_node]: reset error: {e} ...")
        return True


    def _handle_reset(self, event: Any) -> None:
        """
        Handle reset signal
        """
        try:
            pressed = event["value"][0].as_py()

            if pressed:
                self.reset_count_flag = True
                self.reset_count = 0
            else:
                if self.reset_count > 10:
                    print("[astrabot_robot_node]: Resetting robot ...")
                    self.robot.reset()
                    self.renew_ee_pose_flag = True
                self.reset_count_flag = False
                self.reset_count = 0

        except Exception as e:
            print(f"[astrabot_robot_node]: Error handling reset: {e} ...")


    def _process_input_event(self, event: Dict) -> bool:
        """
        Process input event
        """

        dora_id = event["id"]

        if dora_id not in self.input_handlers:
            print(f"[astrabot_robot_node]: Unknown input ID: {dora_id} ...")
            return False

        handler = self.input_handlers[dora_id]

        try:
            if dora_id == "stop":
                return handler(event)
            else:
                handler(event)
                return False
        except Exception as e:
            print(f"[astrabot_robot_node]: Error processing {dora_id}: {e} ...")
            return False


    def cleanup(self) -> None:
        try:
            print("[astrabot_robot_node]: closing robot connection ...")
            rclpy.shutdown()
        except Exception as e:
            print(f"[astrabot_robot_node]: closing error: {e} ...")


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
            print("[astrabot_robot_node]: Received keyboard interrupt ...")
        except Exception as e:
            print(f"[astrabot_robot_node]: Unexpected error in main loop: {e} ...")
        finally:
            self.cleanup()
            print("[astrabot_robot_node]: node was exited ...")



def main():
    robot_node = AstrabotControlNode()
    robot_node.setup()
    robot_node.run()


if __name__ == "__main__":
    main()
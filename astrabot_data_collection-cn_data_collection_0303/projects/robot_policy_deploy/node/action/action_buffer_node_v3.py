'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-06 12:17:34
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-08 19:46:19
FilePath: /rndcode/projects/robot_policy_deploy/node/action/action_buffer_node_v3.py
Description: Action buffer node v3 rewritten to use the new DoraNode base with
decorator-registered input handlers.

Node inputs:
- rollout_toggle: Boolean
- action_popping_tick: Boolean
- action_pred: Action prediction from the policy node.
- reset: Boolean
- stop: Boolean (handled by base class to cooperatively terminate run loop)

Node outputs:
- action_*: Multiple action outputs.
- replan_trigger: Boolean
- deploy_stats: Deployment latency stats.
'''

import pyarrow as pa
from typing import Any, Dict
from robot_common.robot_setups import RobotConfig
from robot_policy_deploy.common.action.action_buffers_v3 import (
    ActionBufferMode,
    MultiActionBuffer,
    DeployLatencyStats,
)
from robot_common.dora_nodes.base_node import DoraNode, register_callback


class ActionBufferNode_V3(DoraNode):
    def __init__(self) -> None:
        super().__init__(name="ActionBufferNode_v3")

        # ENV variables
        control_fps = self.get_env(
            "CONTROL_FPS", cast=float, default=200.0
        )
        buffer_update_mode = self.get_env(
            "BUFFER_UPDATE_MODE", cast=ActionBufferMode, default=ActionBufferMode.REPLACE
        )
        replan_threshold = self.get_env(
            "REPLAN_THRESHOLD", cast=int, default=-1
        )
        inference_delay_time_preset = self.get_env(
            "INFERENCE_DELAY_TIME_PRESET", cast=float, default=0.0
        )
        robot_type = self.get_env(
            "ROBOT_TYPE", cast=str, required=True
        )
        # replan_timeout = self.get_env("REPLAN_TIMEOUT", cast=float, default=5.0)

        # Get action meta from the registered robot config.
        robot_config = RobotConfig.get_config_from_name(robot_type)
        self.action_buffer = MultiActionBuffer(
            action_keys=list(robot_config.actions.keys()),
            update_mode=ActionBufferMode(buffer_update_mode),
            deployment_latency_preset=DeployLatencyStats(
                _inference_interval_in_steps=0,
                _inference_delay_in_steps=int(control_fps * inference_delay_time_preset),
            ),
            replan_threshold=replan_threshold,
            compute_stats=True,
        )

        # Rollout status control.
        self.rollout_status: bool = False

    @register_callback("rollout_toggle")
    def on_rollout_toggle(self, _) -> None:
        self.rollout_status = not self.rollout_status

    @register_callback("action_popping_tick")
    def on_action_popping_tick(self, _) -> None:
        if not self.rollout_status:
            return
        # Pop action from the action buffer.
        action, send_replan_trigger = self.action_buffer.pop()
        # Check if replanning is needed.
        if send_replan_trigger:
            deploy_stats = self.action_buffer.get_deployment_latency_stats()
            self.send_output(
                "deploy_stats",
                pa.array([deploy_stats.as_dict()]),
            )
            self.send_output("replan_trigger", pa.array([True]))
            print(f"[ActionBufferNode] Sending replan trigger, stats: {deploy_stats}")
        for action_name, action_value in action.items():
            self.send_output(
                f"{action_name}",
                pa.array(action_value),
                metadata={"is_valid": True},
            )

    @register_callback("action_pred")
    def on_action_pred(self, event: Dict[str, Any]) -> None:
        # Update action buffer with the new action prediction.
        action_pred_dict = event["value"].to_numpy(zero_copy_only=False)[0]
        # Update action buffer and update the deployment latency stats.
        self.action_buffer.update_action(action_pred_dict)
        # assert not self.action_buffer.replanning_needed, (
        #     "Replanning is not properly implemented."
        # )

    @register_callback("reset")
    def on_reset(self, _) -> None:
        # Reset everything.
        self.rollout_status = False
        self.action_buffer.reset()

    @register_callback("stop")
    def on_stop(self, _) -> None:
        # Ensure we reset before stopping the main loop
        self.rollout_status = False
        self.action_buffer.reset()
        self.terminate_main_loop()


def main() -> None:
    node = ActionBufferNodeV3()
    node.run()


if __name__ == "__main__":
    main()

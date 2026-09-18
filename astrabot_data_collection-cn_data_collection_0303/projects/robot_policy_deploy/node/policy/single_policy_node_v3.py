'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-08 11:35:13
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-08 12:15:38
FilePath: /rndcode/projects/robot_common/dora_nodes/example.py
Description: Example Dora node rewritten to the new base_node convention.

This implements a policy node (v3) using the decorator-based input
callback registration provided by `DoraNode`.
'''

import json
import pyarrow as pa
from typing import Any, Dict
from robot_policy_deploy.common.policy.deploy_policy_wrapper_v3 import (
    SinglePolicyDeployWrapper,
)
from robot_common.dora_nodes.base_node import DoraNode, register_callback
from robot_policy_deploy.deploy_configs_v3 import SinglePolicyDeployConfig


class SinglePolicyNodeV3(DoraNode):
    def __init__(self) -> None:
        super().__init__(name="SinglePolicyNodeV3")

        # Read deployment configuration from environment
        pretrained_policy_path = self.get_env("CKPT_PATH", cast=str, required=True)
        control_fps = self.get_env("CONTROL_FPS", cast=float, required=True)
        device = self.get_env("DEVICE", cast=str, default="cuda")
        n_action_steps = self.get_env("N_ACTION_STEPS", cast=int, default=None)
        interpolation_redundancy = self.get_env(
            "INTERPOLATION_REDUNDANCY", cast=int, default=0
        )
        use_rtc = self.get_env("USE_RTC", cast=bool, default=False)
        prompt = self.get_env(
            "DEFAULT_PROMPT", cast=str, default="Perform the default action."
        )
        norm_images = self.get_env("NORM_IMAGES", cast=bool, default=True)
        torch_compile = self.get_env("TORCH_COMPILE", cast=bool, default=True)

        action_relative_to_pose = self.get_env(
            "ACTION_RELATIVE_TO_POSE", cast=str, default=None
        )
        robot_type = self.get_env("ROBOT_TYPE", cast=str, default=None)
        load_setup_from_policy = self.get_env("LOAD_SETUP_FROM_POLICY", cast=bool, default=True)

        if action_relative_to_pose is not None:
            action_relative_to_pose = json.loads(action_relative_to_pose)
            print(
                f"[Policy Node] Action relativity override: {action_relative_to_pose}"
            )

        cfg = SinglePolicyDeployConfig(
            pretrained_policy_path=pretrained_policy_path,
            control_fps=control_fps,
            device=device,
            n_action_steps=n_action_steps,
            interpolation_redundancy=interpolation_redundancy,
            use_rtc=use_rtc,
            prompt=prompt,
            norm_images=norm_images,
            torch_compile=torch_compile,
            action_relative_to_pose=action_relative_to_pose,
            robot_type=robot_type,
            load_setup_from_policy=load_setup_from_policy,
        )

        self.deploy_policy = SinglePolicyDeployWrapper(cfg)

    @register_callback("obs_dict")
    def on_obs_dict(self, event: Dict[str, Any]) -> None:
        obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
        print("[Policy Node] Triggered by obs_dict.")
        action_pred = self.deploy_policy.predict_action(obs_dict)
        for key in action_pred.keys():
            num_action_steps = action_pred[key].shape[0]
            action_pred[key] = list(action_pred[key])
        metadata = {"action_steps": num_action_steps}

        self.send_output(
            "action_pred",
            pa.array([action_pred]),
            metadata=metadata,
        )

    @register_callback("deploy_stats")
    def on_deploy_stats(self, event: Dict[str, Any]) -> None:
        deploy_stats = event["value"].to_numpy(zero_copy_only=False)[0]
        print(f"[Policy Node] Deploy stats {deploy_stats}, {type(deploy_stats)}")
        self.deploy_policy.update_deployment_latency_stats(deploy_stats)

    @register_callback("update_prompt")
    def on_update_prompt(self, event: Dict[str, Any]) -> None:
        prompt = event["value"].to_numpy(zero_copy_only=False)[0]
        print(f"[Policy Node] Updating prompt to: {prompt}")
        self.deploy_policy.update_prompt(prompt)


def main() -> None:
    node = SinglePolicyNodeV3()
    node.run()


if __name__ == "__main__":
    main()

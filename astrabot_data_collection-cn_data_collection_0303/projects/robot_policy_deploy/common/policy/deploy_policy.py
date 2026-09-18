"""
TODO: Deprecate this. Left for reference.
"""

import time
import torch
import logging

# import threading
import numpy as np
from typing import Dict
from robot_common.data_types import FeatureType
from robot_common.constants import PROMPT_PREFIX
from robot_common.utils.pytorch_util import dict_apply
from policy_learning.policy.factory import make_policy
from robot_common.utils.transform_util import Transform
from robot_policy_deploy.deploy_configs import (
    DeployPipelineConfig,
    # DeployMultiPolicyPipelineConfig,
)
# from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
# from robot_policy_deploy.common.policy.multi_policy_manager import SequentialSkillPolicyManager


# class SequencialSkillPolicyWrapper:
#     def __init__(
#         self,
#         cfg: DeployMultiPolicyPipelineConfig,
#     ):
#         self.cfg = cfg
#         self.policy_manager = SequentialSkillPolicyManager(
#             skill_policy_config_mapping=cfg.skill_policy_config_mapping,
#             gpu_device=cfg.device
#         )


class DeployPolicyWrapper:
    """
    Wrapper class for a policy to be used in deployment.
    Should include sensor preprocessor and dataset postprocessor.
    """

    def __init__(
        self,
        cfg: DeployPipelineConfig,
    ):
        self.cfg = cfg

        # model
        self.policy = make_policy(
            cfg.pretrained_policy,
            device=cfg.device,
            dataset_stats=None,
            robot_setup=None,
            use_compile=cfg.torch_compile,
        )
        self.policy.eval()
        print(
            f"[DeployPolicyWrapper] Policy Param: {sum(p.numel() for p in self.policy.parameters())}"
        )
        print(
            f"[DeployPolicyWrapper] Policy VRAM usage: {torch.cuda.memory_allocated() / 1024**3} GB"
        )

        # Get the slice for action to execute.
        start_idx = cfg.pretrained_policy.n_obs_steps - 1
        end_idx = start_idx + cfg.n_action_steps
        self.action_exec_slice = slice(start_idx, end_idx)

        # Callable pipeline.
        self.sensor_preprocessor = cfg.data_transform.sensor_preprocessor
        self.dataset_postprocessor = cfg.data_transform.dataset_postprocessor
        self.model_preprocessor = cfg.data_transform.model_preprocessor

        if self.cfg.use_relative_action:
            # If using the relative action, maintain a dict recording the parent pose tf for each action.
            self.parent_pose_tf_mapping = dict(
                [(key, None) for key in self.cfg.action_relative_to_pose.keys()]
            )

        self.norm_images = cfg.norm_images

    def update_prompt(self, prompt: str):
        print(f"[DeployPolicyWrapper] Updating prompt to: {prompt}")
        self.cfg.prompt = prompt

    def _preprocess_obs(
        self, batch: Dict[str, torch.Tensor | np.ndarray]
    ) -> Dict[str, torch.Tensor]:
        """Data preprocessing of observation dictionary directly from the obs buffer.
        All the observations are flattened into a single tensor when coming from the obs buffer,
        so we need to unflatten the tensor back to the original shape.

        Args:
            obs_dict (Dict[str, torch.Tensor]): Observation dictionary.
        """
        obs_dict = {}
        for key, tensor in batch.items():
            if key not in self.cfg.sensor_features:
                obs_dict[key] = torch.tensor(
                    tensor
                )  # TODO: This is a temporary solution for UMI.
            this_shape = self.cfg.sensor_features[key].shape
            if (
                self.cfg.sensor_features[key].dtype == FeatureType.VISUAL
                or self.cfg.sensor_features[key].dtype == FeatureType.IMAGE
                or self.cfg.sensor_features[key].dtype == FeatureType.VIDEO
            ):
                # Handle image, video, convert to channel-first format (B, T, C, H, W)
                if this_shape[0] == 3 or this_shape[0] == 1:
                    # Reshape tensor to (h, w, c)
                    this_shape = (this_shape[1], this_shape[2], this_shape[0])
                if self.norm_images:
                    obs_dict[key] = (
                        torch.tensor(tensor, dtype=torch.float32)
                        .reshape(1, self.cfg.n_obs_steps, *this_shape)
                        .permute(0, 1, 4, 2, 3)
                        / 255.0  # To channel-first format.
                    )
                else:
                    obs_dict[key] = (
                        torch.tensor(tensor, dtype=torch.uint8)
                        .reshape(1, self.cfg.n_obs_steps, *this_shape)
                        .permute(0, 1, 4, 2, 3)  # To channel-first format.
                    )
            else:
                # Handle low-dimensional state features.
                obs_dict[key] = torch.tensor(tensor).reshape(
                    1, self.cfg.n_obs_steps, *this_shape
                )

        # Preprocess the sensor data.
        obs_dict = self.sensor_preprocessor(obs_dict, eval_mode=True)
        if self.cfg.prompt is not None:
            obs_dict[PROMPT_PREFIX] = [self.cfg.prompt]
        return obs_dict

    @torch.no_grad()
    def predict_action(self, batch: dict[str, torch.Tensor]):
        # Prepare the batch for the model.
        # Resize the flattened observation tensor and preprocess the sensor data.
        batch = self._preprocess_obs(batch)
        # Here, data format is the same as inside of dataset class except that the batch dimension is added.

        pose_left_tf = Transform.from_rep(
            batch["observation_states_ee_pose_left"][0, -1, ...],
            from_rep="rotation_6d",
        )
        pose_right_tf = Transform.from_rep(
            batch["observation_states_ee_pose_right"][0, -1, ...],
            from_rep="rotation_6d",
        )

        batch = self.dataset_postprocessor(batch, eval_mode=True)
        batch = self.model_preprocessor(batch, eval_mode=True)
        batch = dict_apply(
            batch,
            lambda x: (
                x.to("cuda", non_blocking=True) if isinstance(x, torch.Tensor) else x
            ),
        )
        start_time = time.time()
        action_pred = self.policy.predict_action(batch).action
        end_time = time.time()
        print(f"Time taken to predict action: {end_time - start_time} seconds")
        action_exec = (
            action_pred[0, self.action_exec_slice, ...].detach().cpu().numpy()
        )  # (T, action_dim)

        # TODO: This is a temporary solution action prediction postprocessing.
        # The updated logic should be that:
        # - Use output processor to split the actio
        action_dim = action_pred.shape[-1]
        if action_dim == 20:
            action_pred_left = action_exec[..., :10]
            action_pred_right = action_exec[..., 10:]

            relative_pose_tf_left = Transform.from_rep(
                action_pred_left[..., :9],
                from_rep="rotation_6d",
            )
            relative_pose_tf_right = Transform.from_rep(
                action_pred_right[..., :9],
                from_rep="rotation_6d",
            )
            # Convert to absolute pose.
            target_pose_tf_left = relative_pose_tf_left.to_absolute(pose_left_tf)
            target_pose_left = target_pose_tf_left.to_rep(
                "euler", seq="ZYX", degrees=False, euler_in_rpy=True
            )
            target_pose_tf_right = relative_pose_tf_right.to_absolute(pose_right_tf)
            target_pose_right = target_pose_tf_right.to_rep(
                "euler", seq="ZYX", degrees=False, euler_in_rpy=True
            )
            action_pred_euler = np.hstack(
                [
                    target_pose_left,
                    action_pred_left[..., -1:],
                    target_pose_right,
                    action_pred_right[..., -1:],
                ]
            )
        # elif action_dim == 10:
        #     # parent_pose_tf = Transform.from_rep(
        #     #     batch["observation_states_ee_pose"][0, -1, ...],
        #     #     from_rep="rotation_6d",
        #     # )
        #     relative_pose_tf = Transform.from_rep(
        #         action_exec[..., :9],
        #         from_rep="rotation_6d",
        #     )
        #     # Convert to absolute pose.
        #     target_pose_tf = relative_pose_tf.to_absolute(parent_pose_tf)
        #     target_pose = target_pose_tf.to_rep(
        #         "euler", seq="ZYX", degrees=False, euler_in_rpy=True
        #     )
        #     action_pred_euler = np.hstack([target_pose, action_exec[..., 9:]])
        #     assert action_pred_euler.shape == (self.cfg.n_action_steps, 7)
        # else:
        #     raise ValueError(f"Action dimension {action_dim} is not supported.")
        print(f"[DeployPolicyWrapper] Action pred euler: {action_pred_euler}")
        return action_pred_euler

    @torch.no_grad()
    def pred_test(self, batch: dict[str, torch.Tensor]):
        # Prepare the batch for the model.
        # NOTE: Sensor preprocessor is used out of this class.

        # Resize the batch.
        # batch = self._preprocess_obs(batch)

        parent_pose_tf = Transform.from_rep(
            batch["observation_states"][0, -1, 0:9],
            from_rep="rotation_6d",
        )

        # Postprocess the batch.
        # batch = self.dataset_postprocessor(batch, eval_mode=True)
        # batch = self.model_preprocessor(batch, eval_mode=True)

        # for key, tensor in batch.items():
        #     logging.info(f"Key: {key}, shape: {tensor.shape}")

        # batch = dict_apply(batch, lambda x: x.to("cuda"))
        action_pred = self.policy.predict_action(batch).action
        action_exec = action_pred[0, self.action_exec_slice, ...].detach().cpu().numpy()
        logging.info(f"Action exec: {action_exec.shape}")

        # TODO: This is a temporary solution action prediction postprocessing.
        action_dim = action_pred.shape[-1]
        if action_dim == 20:
            pose_left_tf = Transform.from_rep(
                batch["observation_states_ee_pose_left"][0, -1, ...],
                from_rep="rotation_6d",
            )
            pose_right_tf = Transform.from_rep(
                batch["observation_states_ee_pose_right"][0, -1, ...],
                from_rep="rotation_6d",
            )
            action_pred_left = action_exec[..., :10]
            action_pred_right = action_exec[..., 10:]

            relative_pose_tf_left = Transform.from_rep(
                action_pred_left[..., :9],
                from_rep="rotation_6d",
            )
            relative_pose_tf_right = Transform.from_rep(
                action_pred_right[..., :9],
                from_rep="rotation_6d",
            )
            # Convert to absolute pose.
            target_pose_tf_left = relative_pose_tf_left.to_absolute(pose_left_tf)
            target_pose_left = target_pose_tf_left.to_rep(
                "euler", seq="ZYX", degrees=False, euler_in_rpy=True
            )
            target_pose_tf_right = relative_pose_tf_right.to_absolute(pose_right_tf)
            target_pose_right = target_pose_tf_right.to_rep(
                "euler", seq="ZYX", degrees=False, euler_in_rpy=True
            )
            action_pred_euler = np.hstack(
                [
                    target_pose_left,
                    action_pred_left[..., -1:],
                    target_pose_right,
                    action_pred_right[..., -1:],
                ]
            )
        elif action_dim == 10:
            # parent_pose_tf = Transform.from_rep(
            #     batch["observation_states_ee_pose"][0, -1, ...],
            #     from_rep="rotation_6d",
            # )
            relative_pose_tf = Transform.from_rep(
                action_exec[..., :9],
                from_rep="rotation_6d",
            )
            # Convert to absolute pose.
            target_pose_tf = relative_pose_tf.to_absolute(parent_pose_tf)
            target_pose = target_pose_tf.to_rep(
                "euler", seq="ZYX", degrees=False, euler_in_rpy=True
            )
            action_pred_euler = np.hstack([target_pose, action_exec[..., 9:]])
            # assert action_pred_euler.shape == (self.cfg.n_action_steps, 7)
        # else:
        #     raise ValueError(f"Action dimension {action_dim} is not supported.")
        return action_pred_euler

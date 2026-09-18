'''
Author: Zhexin Shen
Date: 2025-02-05 17:24:15
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-11 13:18:57
FilePath: /code/policy_learning_pipline/robot_learning/robot/realman/realman_inference_wrapper.py
Description: 
'''

import torch
from typing import Dict
import torchvision.transforms.v2 as v2
import dill
import hydra
import numpy as np
from omegaconf import OmegaConf
from policy_learning.base_policy import BasePolicy
from robot_learning.workspace.base_workspace import BaseWorkspace
from robot_common.utils.transform_util import Transform
from robot_common.robot_setups.base_inference_wrapper import BaseInferenceWrapper
# from policy_learning.common.pytorch_util import dict_apply
# import matplotlib.pyplot as plt
import time


class RealmanInferenceWrapper(BaseInferenceWrapper):
    def __init__(self, ckpt_path: str, sensor_shape_meta, device: str):
        # super().__init__(ckpt_path, device)
        """Policy wrapper for deployment and testing.

        Args:
            ckpt_path (str): Path to the checkpoint.
            device (torch.device, optional): Device to run inference on. Defaults to 'cuda:0'.
            mode (str, optional): Mode to run inference in. Defaults to "deploy".
        """
        # self.ckpt_base_name = ckpt_path.split("/")[-1].split(".")[0]
        # self.mode: str = mode
        self.cfg: OmegaConf = None
        self.obs_shape_meta = None
        # self.shape_meta = None
        self.n_obs_steps = None
        self.n_action_steps = None
        self.action_relative_to_pose = None
        self.abs_action = None
        self.policy: BasePolicy = None
        self.sensor_shape_meta = sensor_shape_meta
        # self.workspace: TrainDiffusionUnetHybridWorkspace = None
        self.device = torch.device(device)
        self._load_policy(ckpt_path)
        # TODO(siyuan): Load from cfg.
        self.image_preprocessor = v2.Compose(
            [
                v2.CenterCrop(size=(456, 456)),  # Ratio 0.95 from 480x640
                v2.Resize(
                    size=(224, 224),
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=True
                )
            ]
        )
        print("RealmanInferenceWrapper initialized.")
        print("Abs action: ", self.abs_action)

    def _load_policy(
        self,
        ckpt_path: str,
        output_dir="./"
    ):
        """
        Loads the policy from the checkpoint.
        """
        print(f"Loading policy from {ckpt_path}...")

        payload = torch.load(open(ckpt_path, 'rb'), pickle_module=dill)
        cfg = payload['cfg']
        cls = hydra.utils.get_class(cfg._target_)
        shape_meta = cfg.shape_meta
        obs_shape_meta = {key: attr for key, attr in shape_meta.items() if key.startswith("observation")}
        workspace: BaseWorkspace = cls(cfg, output_dir=output_dir)
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        
        # get policy from workspace
        policy: BasePolicy = workspace.model
        if cfg.training.use_ema:
            policy = workspace.ema_model
        
        # device = torch.device(self.device)
        policy.to(self.device)
        print("Policy device: ", policy.device)
        policy.eval()
        self.policy = policy
        self.cfg = cfg
        self.obs_shape_meta = obs_shape_meta
        # self.shape_meta = shape_meta
        self.n_obs_steps = self.cfg.n_obs_steps
        self.n_action_steps = self.cfg.n_action_steps
        self.action_relative_to_pose = self.cfg.robot_setup.dataset.action_relative_to_pose
        self.abs_action = self.action_relative_to_pose is None

    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Handles action in shape of (T, 9) or (T, 10).
        Takes in raw observation dict like: 
        {
            'observation_states_joint_angle': (To, 7), 
            'observation_states_ee_pose': (To, 6), 
            'observation_images_d455': (To, 480, 640, 3), unnormalized [0, 255]
            'observation_images_left_wrist': (To, 480, 640, 3), unnormalized [0, 255]
        }
        

        Args:
            obs_dict (Dict[str, np.ndarray]): Dictionary of raw observations.

        Returns:
            Dict[str, np.ndarray]: Dictionary of predicted actions.
        """
        # start_time = time.time()
        if not self.abs_action:
            # Get the parent pose.
            # print(obs_dict[self.action_relative_to_pose].shape)
            this_parent_pose_tf = Transform.from_rep(
                obs_dict[self.action_relative_to_pose][-9:],
                from_rep="rotation_6d",
            )
        obs_dict = self._preprocess_obs(obs_dict)
        # obs_dict = dict_apply(obs_dict, 
        #     lambda x: x.unsqueeze(0).to(self.device)
        # )
        # end_preprocess_time = time.time()
        result = self.policy.predict_action(obs_dict)  # Unnormalized predicted action.
        # ===========Postprocess===========
        start = self.n_obs_steps - 1
        end = self.n_obs_steps - 1 + self.n_action_steps
        action_pred = result["action_pred"][0, start:end].detach().to('cpu')  # (Ta, 9) or (Ta, 10)
        action_dim = action_pred.shape[-1]
        if action_dim == 10:
            if self.abs_action:
                target_pose = Transform.convert(
                    action_pred[..., :9],
                    from_rep="rotation_6d",
                    to_rep="euler",
                    seq="ZYX",
                    degrees=False,
                    euler_in_rpy=True
                )
            else:
                # Get the relative pose.
                relative_pose_tf = Transform.from_rep(
                    action_pred[..., :9],
                    from_rep="rotation_6d",
                )
                # Convert to absolute pose.
                target_pose_tf = relative_pose_tf.to_absolute(this_parent_pose_tf)
                target_pose = target_pose_tf.to_rep(
                    "euler", seq="ZYX", degrees=False, euler_in_rpy=True
                )
            action_pred_euler = np.hstack([target_pose, action_pred[..., 9:]])
            assert action_pred_euler.shape == (self.n_action_steps, 7)
        # end_postprocess_time = time.time()
        # print(f"Total time taken: {end_postprocess_time - start_time}")
        # print(f"Preprocess time: {end_preprocess_time - start_time}")
        # print(f"Postprocess time: {end_postprocess_time - end_preprocess_time}")
        return action_pred_euler

    
    def _preprocess_obs(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Data preprocessing for observation dictionary directlt from the obs buffer,
        which means that all the observations are flattened into a single tensor.

        Args:
            obs_dict (Dict[str, torch.Tensor]): Observation dictionary.

        Returns:
            Dict[str, torch.Tensor]: Preprocessed observation dictionary.
        """
        #TODO: implement this.
        processed_obs_dict = {}
        for key, attr in self.obs_shape_meta.items():
            dtype = attr.get('dtype')
            this_sensor_shape = self.sensor_shape_meta[key]["shape"]
            this_data_np = obs_dict[key].reshape(self.n_obs_steps, *this_sensor_shape)
            if dtype == 'video':
                # sample_image = this_data[0]
                # plt.imshow(sample_image)
                # plt.show()
                this_data_tensor = torch.tensor(
                    this_data_np
                ).permute(0, 3, 1, 2).contiguous().to(torch.float32) / 255.  # [T, C, H, W]
                this_data_tensor = self.image_preprocessor(this_data_tensor)
            elif 'pose' in key:
                # TODO(siyuan): Deter
                # this_data_np = Transform.convert(
                #     this_data_np,
                #     from_rep="euler",
                #     to_rep="rotation_6d",
                #     seq="ZYX",
                #     degrees=False,
                #     euler_in_rpy=True
                # )
                this_data_tensor = torch.tensor(this_data_np).to(torch.float32)
                # print(f"{key}: {this_data_tensor.shape}")
            else:
                this_data_tensor = torch.tensor(this_data_np).to(torch.float32)
            processed_obs_dict[key] = this_data_tensor.unsqueeze(0).to(self.device)
        return processed_obs_dict


if __name__ == "__main__":
    ckpt_path = "/home/hsy/test_model/2025.01.27/11.25_unet_timm_attn_abs_xarm_coffee/checkpoints/latest.ckpt"
    sensor_shape_meta = {
        'observation_states_joint_angle': {'shape': (7,), 'dtype': 'float32'},
        'observation_states_ee_pose': {'shape': (6,), 'dtype': 'float32'},
        'observation_images_d455': {'shape': (480, 640, 3), 'dtype': 'video'},
        'observation_images_left_wrist': {'shape': (480, 640, 3), 'dtype': 'video'},
    }
    
    
    wrapper = RealmanInferenceWrapper(ckpt_path, sensor_shape_meta, "cuda:0")
    
    
    
    for i in range(10):
        obs_dict = {
            'observation_states_joint_angle': np.random.randn(2, 7).ravel(),
            'observation_states_ee_pose': np.random.randn(2, 6).ravel(),
            'observation_images_d455': np.random.randint(0, 255, (2, 480, 640, 3)).ravel(),
            'observation_images_left_wrist': np.random.randint(0, 255, (2, 480, 640, 3)).ravel(),
            # 'observation_states_gripper_position': np.random.randn(2, 1).ravel(),
        }
        start_time = time.time()
        action_pred = wrapper.predict_action(obs_dict)
        end_time = time.time()
        print(f"Time taken: {end_time - start_time}")
    print(action_pred.shape)

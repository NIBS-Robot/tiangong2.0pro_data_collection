"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 15:57:35
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-20 16:09:19
FilePath: /code/policy_learning_pipline/robot_learning/deployment/deploy_configs.py
Description:
"""
import os
import torch
import logging
import draccus
import json
from typing import Dict
from dataclasses import dataclass, field
from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig
from policy_learning.policy import PreTrainedConfig
from policy_learning.training.train_configs import TRAIN_CONFIG_NAME
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.utils.utils_fn import (
    auto_select_torch_device,
    is_torch_device_available,
)
from robot_common.data_transform_fn import DataTransformConfig


@dataclass
class DeployMultiPolicyPipelineConfig:
    """
    Config for the policy deployment pipeline.

    This config assumes the policy shares the same data transform config.
    """
    # Need to be provided.
    skill_policy_path_mapping: Dict[str, str]
    max_model_parallel_size: int = 2  # maximum number of policies to keep in memory.
    device: str | torch.device | None = None  # Device to load the ongoing policy to.
    action_interpolation: int | None = None
    data_retrieval_latency: float = 0

    # Set by post init.
    skill_policy_config_mapping: Dict[str, PreTrainedConfig] = field(default_factory=dict)
    n_obs_steps: int | None = None
    n_action_steps: int | None = None
    chunk_size: int | None = None
    use_relative_action: bool | None = None
    action_relative_to_pose: Dict[str, str] | None = None
    norm_images: bool = True  # Pre normalize the images to [0, 1]
    data_transform: DataTransformConfig | None = None
    # policy_features: Dict[str, PolicyFeatureMeta] | None = None
    sensor_features: Dict[str, PolicyFeatureMeta] | None = None

    prompt: str | None = None

    def __post_init__(self):
        # init policy config

        for skill_id, ckpt_path in self.skill_policy_path_mapping.items():
            ckpt_path = os.path.expanduser(ckpt_path)
            self.skill_policy_config_mapping[skill_id] = PreTrainedConfig.from_pretrained(
                pretrained_name_or_path=ckpt_path
            )
            self.skill_policy_config_mapping[skill_id].pretrained_path = ckpt_path

        first_skill_policy_config = list(self.skill_policy_config_mapping.values())[0]

        train_config_path = os.path.join(
            first_skill_policy_config.pretrained_path, TRAIN_CONFIG_NAME
        )
        train_config_json = json.load(open(train_config_path, "r", encoding="utf-8"))
        # TODO: for backward compatibility, we still use the task config.
        try:
            robot_setup_config_json = train_config_json["robot_setup"]
        except KeyError:
            logging.warning("Using the task config for backward compatibility.")
            robot_setup_config_json = train_config_json["task"]

        robot_setup_config = draccus.decode(RobotSetupConfig, robot_setup_config_json)
        self.data_transform = robot_setup_config.data_transform

        # init device
        self.device = first_skill_policy_config.device if not self.device else self.device
        if not self.device or not is_torch_device_available(self.device):
            auto_device = auto_select_torch_device()
            logging.warning(
                f"Device '{self.device}' is not available. Switching to '{auto_device}'."
            )
            self.device = auto_device.type

        # init n_action_steps
        # We can override the n_action_steps in the pretrained policy.
        # If not provided, use the n_action_steps in the pretrained policy.
        if self.n_action_steps is None:
            self.n_action_steps = first_skill_policy_config.n_action_steps

        # init n_obs_steps
        if self.n_obs_steps is None:
            self.n_obs_steps = first_skill_policy_config.n_obs_steps

        # init chunk_size
        if self.chunk_size is None:
            self.chunk_size = first_skill_policy_config.chunk_size

        # init use_relative_action
        self.use_relative_action = first_skill_policy_config.use_relative_action
        self.action_relative_to_pose = robot_setup_config.robot.action_relative_to_pose

        # init policy features
        self.sensor_features = robot_setup_config.sensor_features
        # self.dataset_features = train_cfg.task.dataset_features

        logging.info("====================================================")
        logging.info("Deploy Brief:")
        logging.info(f"Skill policy path mapping: {self.skill_policy_path_mapping}")
        logging.info(f"Device: {self.device}")
        logging.info(f"n_action_steps: {self.n_action_steps}")
        logging.info(f"n_obs_steps: {self.n_obs_steps}")
        logging.info(f"chunk_size: {self.chunk_size}")
        logging.info(f"Use relative action: {self.use_relative_action}")
        logging.info(f"Action relative to pose: {self.action_relative_to_pose}")
        logging.info("====================================================")


@dataclass
class DeployPipelineConfig:
    """
    Config for the policy deployment pipeline.
    """
    pretrained_policy_path: str
    pretrained_policy: PreTrainedConfig | None = None
    device: str | torch.device | None = None
    # Number of action steps to execute.\
    n_obs_steps: int | None = None
    n_action_steps: int | None = None
    chunk_size: int | None = None
    action_interpolation: int | None = None
    use_relative_action: bool | None = None
    action_relative_to_pose: Dict[str, str] | None = None
    norm_images: bool = True  # Pre normalize the images to [0, 1]

    data_transform: DataTransformConfig | None = None

    # Data retrieval latency in seconds.
    data_retrieval_latency: float = 0

    # policy_features: Dict[str, PolicyFeatureMeta] | None = None
    sensor_features: Dict[str, PolicyFeatureMeta] | None = None

    prompt: str | None = None

    def __post_init__(self):
        # check pretrained policy path, cuz we are initializing from pretrained policy path.
        assert (
            self.pretrained_policy_path is not None
        ), "pretrained_policy_path must be provided"

        # init policy config
        self.pretrained_policy_path = os.path.expanduser(self.pretrained_policy_path)
        self.pretrained_policy = PreTrainedConfig.from_pretrained(
            pretrained_name_or_path=self.pretrained_policy_path
        )
        self.pretrained_policy.pretrained_path = self.pretrained_policy_path

        # init task config
        train_config_path = os.path.join(self.pretrained_policy_path, TRAIN_CONFIG_NAME)
        # train_cfg = draccus.parse(TrainPipelineConfig, train_config_path)
        # self.data_transform = train_cfg.task.data_transform
        train_config_json = json.load(open(train_config_path, "r", encoding="utf-8"))
        # TODO: for backward compatibility, we still use the task config.
        try:
            robot_setup_config_json = train_config_json["robot_setup"]
        except KeyError:
            logging.warning("Using the task config for backward compatibility.")
            robot_setup_config_json = train_config_json["task"]

        robot_setup_config = draccus.decode(RobotSetupConfig, robot_setup_config_json)
        self.data_transform = robot_setup_config.data_transform

        # init device
        self.device = self.pretrained_policy.device if not self.device else self.device
        if not self.device or not is_torch_device_available(self.device):
            auto_device = auto_select_torch_device()
            logging.warning(
                f"Device '{self.device}' is not available. Switching to '{auto_device}'."
            )
            self.device = auto_device.type

        # init n_action_steps
        # We can override the n_action_steps in the pretrained policy.
        # If not provided, use the n_action_steps in the pretrained policy.
        if self.n_action_steps is None:
            self.n_action_steps = self.pretrained_policy.n_action_steps

        # init n_obs_steps
        if self.n_obs_steps is None:
            self.n_obs_steps = self.pretrained_policy.n_obs_steps

        # init chunk_size
        if self.chunk_size is None:
            self.chunk_size = self.pretrained_policy.chunk_size

        # init use_relative_action
        self.use_relative_action = self.pretrained_policy.use_relative_action
        self.action_relative_to_pose = robot_setup_config.robot.action_relative_to_pose

        # init policy features
        self.sensor_features = robot_setup_config.sensor_features
        # self.dataset_features = train_cfg.task.dataset_features

        logging.info("====================================================")
        logging.info("Deploy config:")
        # logging.info(f"Robot setup: {RobotSetupConfig.get_choice_name(robot_setup_config)}")
        logging.info(f"Pretrained policy path: {self.pretrained_policy_path}")
        logging.info(f"Device: {self.device}")
        logging.info(f"n_action_steps: {self.n_action_steps}")
        logging.info(f"n_obs_steps: {self.n_obs_steps}")
        logging.info(f"chunk_size: {self.chunk_size}")
        logging.info(f"Use relative action: {self.use_relative_action}")
        logging.info(f"Action relative to pose: {self.action_relative_to_pose}")
        logging.info("====================================================")


if __name__ == "__main__":
    cfg = DeployPipelineConfig(
        pretrained_policy_path="/home/qtus/test_model/080000/pretrained_model/"
    )
    print(cfg)

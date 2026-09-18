"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 15:57:35
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-20 16:09:19
FilePath: /code/policy_learning_pipline/robot_learning/deployment/deploy_configs.py
Description:
"""

import os
import json
import time
import torch
import logging
import draccus
from typing import Dict
from dataclasses import dataclass, field
from robot_common.utils.utils_fn import (
    auto_select_torch_device,
    is_torch_device_available,
)
from policy_learning.policy import PreTrainedConfig
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_transform_fn import DataTransformConfig
from policy_learning.training.train_configs import TRAIN_CONFIG_NAME
from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig


@dataclass
class SinglePolicyDeployConfig:
    """
    Deploy config for a single policy.
    Args:
        pretrained_policy_path: Path to the pretrained policy.
        device: Device to load the policy to.
        n_action_steps: Number of action steps to execute.
        prompt: Prompt to use for the policy.
        norm_images: Whether to normalize the images to [0, 1].
        torch_compile: Whether to use torch compile when loading the model.
        action_relative_to_pose: Provides a way to override the action relative to pose, TODO: for now used in UMI deployment.
    """
    # Specify these by user.
    pretrained_policy_path: str
    control_fps: float  # TODO: should we get this from robot config?
    device: str | torch.device = "cuda"
    # Number of action steps to execute.
    # If not provided, use the n_action_steps in the pretrained policy.
    n_action_steps: int | None = None
    # Interpolation settings:
    interpolation_redundancy: int = 0

    use_rtc: bool = False  # Whether to use RTC.

    prompt: str = "Perform the default action."
    norm_images: bool = True  # Pre normalize the images to [0, 1] before sending to normalizer.
    torch_compile: bool = True  # Whether to use torch compile when loading the model.

    robot_type: str | None = None
    load_setup_from_policy: bool = True

    # Provides a way to override the action relative to pose
    # TODO: for now used in UMI deployment.
    action_relative_to_pose: Dict[str, str] | None = None

    def __post_init__(self):
        # check pretrained policy path, cuz we are initializing from pretrained policy path.
        start_time = time.time()
        assert (
            self.pretrained_policy_path is not None
        ), "pretrained_policy_path must be provided"
        # init device
        if not self.device or not is_torch_device_available(self.device):
            auto_device = auto_select_torch_device()
            print(
                f"[DeployPipelineConfig] Device '{self.device}' is not available. Switching to '{auto_device}'."
            )
            self.device = auto_device.type

        # init policy config
        self.pretrained_policy_path = os.path.expanduser(self.pretrained_policy_path)
        self.pretrained_policy = PreTrainedConfig.from_pretrained(
            pretrained_name_or_path=self.pretrained_policy_path
        )
        self.pretrained_policy.pretrained_path = self.pretrained_policy_path
        if self.n_action_steps is None:
            self.n_action_steps = self.pretrained_policy.chunk_size - self.pretrained_policy.n_obs_steps + 1
        # init n_obs_steps
        self.n_obs_steps = self.pretrained_policy.n_obs_steps
        # init chunk_size
        self.chunk_size = self.pretrained_policy.chunk_size
        self.use_relative_action = self.pretrained_policy.use_relative_action

        # init the frequency of the policy:
        self.policy_fps = self.pretrained_policy.freq

        # init task config
        train_config_path = os.path.join(self.pretrained_policy_path, TRAIN_CONFIG_NAME)
        # train_cfg = draccus.parse(TrainPipelineConfig, train_config_path)
        # self.data_transform = train_cfg.task.data_transform
        train_config_json = json.load(open(train_config_path, "r", encoding="utf-8"))
        if self.load_setup_from_policy:
            # TODO: for backward compatibility, we still use the task config.
            try:
                robot_setup_config_json = train_config_json["robot_setup"]
            except KeyError:
                logging.warning("Using the task config for backward compatibility.")
                robot_setup_config_json = train_config_json["task"]
            robot_setup_config = draccus.decode(RobotSetupConfig, robot_setup_config_json)
        else:
            assert self.robot_type is not None, \
                "robot_type must be provided if load_setup_from_policy is False"
            robot_setup_config = RobotSetupConfig.get_task_config(self.robot_type)
            if self.pretrained_policy.data_transform_override is not None:
                robot_setup_config.data_transform.update(self.pretrained_policy.data_transform_override)
                logging.info(f"data transform overriden by policy: {self.pretrained_policy.data_transform_override}")
            ignore_feature_keys = train_config_json["robot_setup"].get("ignore_feature_keys", None)
            if ignore_feature_keys is not None:
                robot_setup_config.set_ignore_feature_keys(ignore_feature_keys)

        self.data_transform = robot_setup_config.data_transform
        if self.action_relative_to_pose is None:
            self.action_relative_to_pose = robot_setup_config.robot.action_relative_to_pose
        self.action_meta = robot_setup_config.robot.actions  # For action relativity conversion.
        # init policy features
        self.sensor_features = robot_setup_config.sensor_features
        end_time = time.time()
        logging.info(f"Time taken to initialize the policy config: {end_time - start_time} seconds")

@dataclass
class SkillSequentialPolicyDeployConfig:
    """
    TODO(deploy): Implementí this. Suppoort multiple policies; a mixture of jax and torch policies.í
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

        logging.info("--------------------------------")
        logging.info("Deploy Brief:")
        logging.info(f"Skill policy path mapping: {self.skill_policy_path_mapping}")
        logging.info(f"Device: {self.device}")
        logging.info(f"n_action_steps: {self.n_action_steps}")
        logging.info(f"n_obs_steps: {self.n_obs_steps}")
        logging.info(f"chunk_size: {self.chunk_size}")
        logging.info(f"Use relative action: {self.use_relative_action}")
        logging.info(f"Action relative to pose: {self.action_relative_to_pose}")
        logging.info("--------------------------------")

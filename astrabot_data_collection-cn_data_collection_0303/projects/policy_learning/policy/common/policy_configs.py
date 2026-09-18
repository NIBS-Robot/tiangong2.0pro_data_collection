"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-07 12:12:48
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-25 15:45:49
FilePath: /code/policy_learning_pipline/robot_learning/policy/policy_configs.py
Description:

"""

import os
import abc
import logging
import json
import draccus
from pathlib import Path
from typing import Type, TypeVar, Dict
from dataclasses import dataclass, field
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import CONFIG_NAME
from huggingface_hub.errors import HfHubHTTPError
from robot_common.constants import (
    OBS_IMAGE_PREFIX,
    OBS_STATE_PREFIX,
    ACTION_PREFIX,
    ACTION,
    PROMPT_PREFIX,
)
from policy_learning.training.optim import OptimizerConfig
from policy_learning.training.optim.schedulers import LRSchedulerConfig
from policy_learning.policy.common.hub import HubMixin
from robot_common.data_transform_fn import DataTransformConfig
from robot_common.data_types import FeatureType, NormalizationMode
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.utils.utils_fn import (
    auto_select_torch_device,
    is_torch_device_available,
    is_amp_available,
)
from policy_learning.config import policy_argparsing
# from robot_common.data_types import FeatureType

# Generic variable that is either PreTrainedConfig or a subclass thereof
T = TypeVar("T", bound="PreTrainedConfig")


@dataclass
class PreTrainedConfig(draccus.ChoiceRegistry, HubMixin, abc.ABC):
    """
    Base configuration class for policy models.

    Args:
        n_obs_steps: Number of environment steps worth of observations to pass to the policy (takes the
            current step and additional steps going back).
        input_shapes: A dictionary defining the shapes of the input data for the policy.
        output_shapes: A dictionary defining the shapes of the output data for the policy.
        input_normalization_modes: A dictionary with key representing the modality and the value specifies the
            normalization mode to apply.
        output_normalization_modes: Similar dictionary as `input_normalization_modes`, but to unnormalize to
            the original scale.
    """

    # Sampling parameters.
    chunk_size: int = 1  # Full action horizon.
    n_action_steps: int = 1  # Action steps to execute per model invocation.
    n_obs_steps: int = 1  # Observation steps from now into the past.
    freq: float = 15  # Action chunk frequency in Hz.

    # Action related parameters.
    use_relative_action: bool = True  # If using relative action or not.
    use_relative_pose: bool = False  # If using relative pose or not.

    # TODO: Normalization parameters.
    normalization_mapping: Dict[str, NormalizationMode] = field(default_factory=dict)

    # This is initialized in `policy.factory`, generated from the robot_setup_configs.
    # To control input and output features explicitly, use ignore_input_features in the robot_setup_configs.
    input_features: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)
    output_features: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)

    device: str = "cuda"  # cuda | cpu
    # `use_amp` determines whether to use Automatic Mixed Precision (AMP) for training and evaluation. With AMP,
    # automatic gradient scaling is used.
    use_amp: bool = False
    mixed_precision: str | None = None

    # Override the data transforms set in robot_setup_configs,
    # if you are not happy with the default ones.
    data_transform_override: DataTransformConfig | None = None

    def __post_init__(self):
        self.pretrained_path: str | None = None  # initialized by draccus.
        if not self.device or not is_torch_device_available(self.device):
            auto_device = auto_select_torch_device()
            logging.warning(
                f"Device '{self.device}' is not available. Switching to '{auto_device}'."
            )
            self.device = auto_device.type

        # Automatically deactivate AMP if necessary
        if self.use_amp:
            if not is_amp_available(self.device):
                logging.warning(
                    f"Automatic Mixed Precision (amp) is not available on device '{self.device}'. Deactivating AMP."
                )
                self.use_amp = False
            else:
                logging.info(f"Using AMP with mixed precision '{self.mixed_precision}'.")

        # Standardize the input and output features.
        # TODO: This is ugly, we should not need to do this.
        for k, v in self.input_features.items():
            if isinstance(v, dict):
                self.input_features[k] = PolicyFeatureMeta(**v)
        for k, v in self.output_features.items():
            if isinstance(v, dict):
                self.output_features[k] = PolicyFeatureMeta(**v)

    @property
    def type(self) -> str:
        """
        Returns the name of the registered policy class.
        """
        return self.get_choice_name(self.__class__)

    @property
    @abc.abstractmethod
    def observation_delta_indices(self) -> list | None:
        """
        Delta indices for sampling the observation from the dataset.
        """
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def action_delta_indices(self) -> list | None:
        """
        Delta indices for sampling the action from the dataset.
        """
        raise NotImplementedError

    # @abc.abstractproperty
    # def reward_delta_indices(self) -> list | None:
    #     raise NotImplementedError

    @abc.abstractmethod
    def get_optimizer_preset(self) -> OptimizerConfig:
        """
        Get the optimizer preset from policy config.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_scheduler_preset(self) -> LRSchedulerConfig | None:
        """
        Get the scheduler preset from policy config.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def validate_features(self) -> None:
        """
        Sanity check for the features in the policy config.
        """
        raise NotImplementedError

    def get_modality_meta(self, feature_type: FeatureType) -> PolicyFeatureMeta | tuple[int, ...]:
        """
        Get the feature meta for a given feature type.
        """
        match feature_type:
            case FeatureType.VISUAL:
                return self.visual_features
            case FeatureType.PROMPT:
                return self.language_features
            case FeatureType.STATE:
                return self.state_features
            case FeatureType.ACTION:
                return self.action_feature
            case FeatureType.VISUAL_LANGUAGE:
                return self.visual_features
            case _:
                raise ValueError(f"Feature type {feature_type} not supported.")

    @property
    def language_features(self) -> Dict[str, PolicyFeatureMeta | tuple[int, ...]]:
        """
        Includes all the language features for training.
        """
        return {PROMPT_PREFIX: ()}

    @property
    def state_features(self) -> Dict[str, PolicyFeatureMeta | tuple[int, ...]]:
        """
        Includes all the state features for training.
        """
        return {
            k: v
            for k, v in self.input_features.items()
            if v.dtype == FeatureType.STATE or k.startswith(OBS_STATE_PREFIX)
        }

    @property
    def visual_features(self) -> Dict[str, PolicyFeatureMeta | tuple[int, ...]]:
        """
        Includes all the image/video features for training.
        """
        return {
            k: v
            for k, v in self.input_features.items()
            if (
                v.dtype == FeatureType.VISUAL
                or k.startswith(OBS_IMAGE_PREFIX)
                or v.dtype == FeatureType.IMAGE
                or v.dtype == FeatureType.VIDEO
            )
        }

    @property
    def action_feature(self) -> Dict[str, PolicyFeatureMeta | tuple[int, ...]]:
        """
        NOTE: In fact we only have one action feature
        for the policy with key `constants.ACTION`.

        This is different from the action feature in the dataset,
        which may have multiple separated actions.
        """
        return {
            k: v
            for k, v in self.output_features.items()
            if v.dtype == FeatureType.ACTION or k.startswith(ACTION_PREFIX)
        }
    
    @property
    def action_dim(self) -> int:
        """
        The dimension of the action.
        """
        return self.action_feature[ACTION].shape[-1]

    # @property
    # def env_state_feature(self) -> PolicyFeatureMeta | None:
    #     """
    #     NOTE: This is not used yet; reserved for simulation.
    #     """
    #     for _, ft in self.input_features.items():
    #         if ft.type is FeatureType.ENV:
    #             return ft
    #     return None

    def _save_pretrained(self, save_directory: Path) -> None:
        """
        Dump the current config to a json file.
        """
        # logging.info(self)
        with open(save_directory / CONFIG_NAME, "w") as f, draccus.config_type("json"):
            draccus.dump(self, f, indent=4)

    @classmethod
    def from_pretrained(
        cls: Type[T],
        pretrained_name_or_path: str | Path,
        *,
        force_download: bool = False,
        resume_download: bool = None,
        proxies: Dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        **policy_kwargs,
    ) -> T:
        """
        Load a config file from a pretrained policy.
        """
        model_id = str(pretrained_name_or_path)
        config_file: str | None = None
        if Path(model_id).is_dir():
            if CONFIG_NAME in os.listdir(model_id):
                config_file = os.path.join(model_id, CONFIG_NAME)
                logging.info(
                    f"Model config loaded from Pretrained path: {config_file}."
                )
            else:
                logging.warning(
                    f"{CONFIG_NAME} not found in {Path(model_id).resolve()}, using default config."
                )
        else:
            try:
                config_file = hf_hub_download(
                    repo_id=model_id,
                    filename=CONFIG_NAME,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    resume_download=resume_download,
                    token=token,
                    local_files_only=local_files_only,
                )
            except HfHubHTTPError as e:
                raise FileNotFoundError(
                    f"{CONFIG_NAME} not found on the HuggingFace Hub in {model_id}"
                ) from e
        # HACK: this is very ugly,
        # ideally we'd like to be able to do that natively with draccus
        # something like --policy.path (in addition to --policy.type)
        cli_overrides = policy_kwargs.pop("cli_overrides", [])

        # Original impl cannot handle overrides when loading pretrained policy.
        # return draccus.parse(cls, config_file, args=cli_overrides)

        # HACK: This is a hack to work around the issue.
        with open(config_file, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        policy_class = cls.get_choice_class(name=config_dict["type"])
        return policy_argparsing.parse(
            policy_class, config_file, args=cli_overrides
        )

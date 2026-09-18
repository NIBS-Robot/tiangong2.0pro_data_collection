"""
Author: LeRobot
Date: 2025-02-13 16:49:27
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-11 23:55:16
FilePath: /code/policy_learning_pipline/robot_learning/policy/common/pretrained_policy.py
Description: HuggingFace compatible policy class.
"""

import abc
import logging
import os
from pathlib import Path
from typing import Type, TypeVar
import packaging
import safetensors
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from huggingface_hub.errors import HfHubHTTPError
from safetensors.torch import load_model as load_model_as_safetensor
from safetensors.torch import save_model as save_model_as_safetensor
from torch import Tensor, nn
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.common.hub import HubMixin
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from policy_learning.policy.modules.normalize.factory import make_normalizer
import torch


T = TypeVar("T", bound="PreTrainedPolicy")


class PreTrainedPolicy(nn.Module, HubMixin, abc.ABC):
    """
    Base class for policy models.
    """

    config_class: None
    name: None

    def __init__(self, config: PreTrainedConfig, *inputs, **kwargs):
        super().__init__()
        if not isinstance(config, PreTrainedConfig):
            raise ValueError(
                f"Parameter config in `{self.__class__.__name__}(config)` should be an instance of class "
                "`PreTrainedConfig`. To create a model from a pretrained model use "
                f"`model = {self.__class__.__name__}.from_pretrained(PRETRAINED_MODEL_NAME)`"
            )
        self.config = config
        self.normalizer: LinearNormalizer = None
        self.model: nn.Module = None  # The main model of the policy.

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "config_class", None):
            raise TypeError(f"Class {cls.__name__} must define 'config_class'")
        if not getattr(cls, "name", None):
            raise TypeError(f"Class {cls.__name__} must define 'name'")

    def _save_pretrained(self, save_directory: Path) -> None:
        self.config._save_pretrained(save_directory)
        # model_to_save = self.module if hasattr(self, "module") else self
        save_model_as_safetensor(self, str(save_directory / SAFETENSORS_SINGLE_FILE))

    def init_weights(self):
        """
        If the policy is freshly created while some of the components need to be initialized from pretrained weights,
        this function should be defined in the subclass. By default, it does nothing.
        """
        pass

    @classmethod
    def from_pretrained(
        cls: Type[T],
        pretrained_name_or_path: str | Path,
        *,
        config: PreTrainedConfig | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        map_location: str = "cpu",
        strict: bool = False,
        **kwargs,
    ) -> T:
        """
        The policy is set in evaluation mode by default using `policy.eval()` (dropout modules are
        deactivated). To train it, you should first set it back in training mode with `policy.train()`.
        """
        if config is None:
            # The config loaded here is the trained_model/config.json
            # Which is only the config of the policy, not the whole training pipeline.
            config = PreTrainedConfig.from_pretrained(
                pretrained_name_or_path=pretrained_name_or_path,
                force_download=force_download,
                resume_download=resume_download,
                proxies=proxies,
                token=token,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                revision=revision,
                **kwargs,
            )
        # Load the model parameters
        model_id = str(pretrained_name_or_path)
        instance = cls(config, **kwargs)
        if os.path.isdir(model_id):
            model_file = os.path.join(model_id, SAFETENSORS_SINGLE_FILE)
            # logging.info(f"Loading weights from local directory: {model_file}")
            policy = cls._load_as_safetensor(instance, model_file, map_location, strict)
        else:
            try:
                model_file = hf_hub_download(
                    repo_id=model_id,
                    filename=SAFETENSORS_SINGLE_FILE,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    resume_download=resume_download,
                    token=token,
                    local_files_only=local_files_only,
                )
                policy = cls._load_as_safetensor(
                    instance, model_file, map_location, strict
                )
            except HfHubHTTPError as e:
                raise FileNotFoundError(
                    f"{SAFETENSORS_SINGLE_FILE} not found on the HuggingFace Hub in {model_id}"
                ) from e
        policy.to(map_location)
        policy.eval()  # NOTE: By default, the model is set in evaluation mode.
        return policy

    @classmethod
    def _load_as_safetensor(
        cls, model: T, model_file: str, map_location: str, strict: bool
    ) -> T:
        if packaging.version.parse(safetensors.__version__) < packaging.version.parse(
            "0.4.3"
        ):
            load_model_as_safetensor(model, model_file, strict=strict)
            if map_location != "cpu":
                logging.warning(
                    "Loading model weights on other devices than 'cpu' is not supported natively in your version of safetensors."
                    " This means that the model is loaded on 'cpu' first and then copied to the device."
                    " This leads to a slower loading time."
                    " Please update safetensors to version 0.4.3 or above for improved performance."
                )
                model.to(map_location)
        elif packaging.version.parse(
            safetensors.__version__
        ) >= packaging.version.parse("0.6.0"):
            # TODO: resolve the issue of loading the normalizer with safetensors version 0.6.0
            raise NotImplementedError("Safetensors version 0.6.0 is not supported yet.")
        else:
            safetensors.torch.load_model(
                model, model_file, strict=strict, device=map_location
            )
        return model

    def set_normalizer(self, normalizer: LinearNormalizer):
        """
        Set the normalizer for the policy.
        """
        self.normalizer.load_state_dict(normalizer.state_dict())

    def get_normalizer(
        self, dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None
    ):
        return make_normalizer(
            self.config.input_features,
            self.config.output_features,
            dataset_stats,
            self.config.use_relative_action,
            self.config.normalization_mapping,
        )

    @abc.abstractmethod
    def get_optim_params(self) -> dict:
        """
        Returns the policy-specific parameters dict to be passed on to the optimizer.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        """_summary_

        Args:
            batch (dict[str, Tensor]): _description_

        Returns:
            tuple[Tensor, dict | None]: The loss and potentially other information. Apart from the loss which
                is a Tensor, all other items should be logging-friendly, native Python types.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def predict_action(self, obs_dict: dict[str, Tensor]) -> ActionPredictionOutput:
        """
        Predict the action from the observation.
        """
        raise NotImplementedError

    @property
    def device(self) -> torch.device:
        """
        The device of the policy.
        """
        return next(self.parameters()).device

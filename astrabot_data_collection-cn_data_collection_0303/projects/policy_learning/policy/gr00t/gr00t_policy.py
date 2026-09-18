'''
Author: Si-Yuan Huang
Date: 2025-03-31 09:39:29
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-05 14:38:59
FilePath: /rndcode/projects/policy_learning/policy/gr00t/gr00t_policy.py
Description: Bridging Isaac-GR00T model to our policy structure.
'''

from dataclasses import asdict
from typing import Tuple, Dict

# import numpy as np
import torch
import torch.nn as nn
# import tree
import logging
# from huggingface_hub import snapshot_download
# from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError
from policy_learning.policy.gr00t.model.gr00t_transforms import vlm_processor
from policy_learning.policy.gr00t.model.action_head import (
    FlowmatchingActionHead,
)
from policy_learning.policy.modules.vlm.eagle.eagle_backbone import EagleBackbone
from policy_learning.policy.gr00t.gr00t_config import GR00TN1Config
from robot_common.constants import ACTION
from robot_common.data_structs import ActionPredictionOutput
from transformers.feature_extraction_utils import BatchFeature
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
try:
    # For transformers 4.51.x
    from transformers.trainer import (
        ALL_LAYERNORM_LAYERS,
        get_parameter_names,
    )
except ImportError:
    # For transformers >= 4.52.x
    from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
    from transformers.trainer_pt_utils import get_parameter_names
from robot_common.utils.pytorch_util import dict_apply
from policy_learning.policy.common.utils import get_device_from_parameters
from robot_common.constants import OBS_STATE_PREFIX


def map_dtype(dtype: str) -> torch.dtype:
    if dtype == "bfloat16":
        return torch.bfloat16
    elif dtype == "float16":
        return torch.float16
    elif dtype == "float32":
        return torch.float32
    else:
        raise ValueError(f"Invalid dtype: {dtype}")


# real model
class GR00TN1Model(nn.Module):
    # supports_gradient_checkpointing = True
    # config_class = GR00TN1Config
    """
    we expect the backbone output to have a key 'backbone_features' with shape (batch_size, n, hidden_size)
    here n is variable and can be e.g. time, 1 or user specified
    we expect the action head output to have a key 'action_pred' with shape (batch_size, time, action_dim) during inference time
    we expect these to have type BatchFeature, and they can of course have many other user specified keys too
    """

    def __init__(
        self,
        config: GR00TN1Config,
        # local_model_path: str = "",
    ):
        # assert isinstance(config.backbone_cfg, dict)
        # assert isinstance(config.action_head_cfg, dict)

        super().__init__()
        self.backbone = EagleBackbone(
            **asdict(config.backbone_cfg)
        )  # TODO: make it a dataclass
        self.action_head = FlowmatchingActionHead(
            max_action_dim=config.action_head_cfg.max_action_dim,
            action_horizon=config.chunk_size,
            input_embedding_dim=config.hidden_size,
            compute_dtype=config.action_head_cfg.compute_dtype,
            flow_macthing_cfg=config.action_head_cfg.flow_macthing_cfg,
            diffusion_model_cfg=config.action_head_cfg.diffusion_model_cfg,
            hidden_size=config.action_head_cfg.hidden_size,
            add_pos_embed=config.action_head_cfg.add_pos_embed,
            input_perturb=config.action_head_cfg.input_perturb,
            num_timestep_buckets=config.action_head_cfg.num_timestep_buckets,
            max_num_embodiments=config.action_head_cfg.max_num_embodiments,
            max_state_dim=config.action_head_cfg.max_state_dim,
            max_seq_len=config.action_head_cfg.max_seq_len,
            tune_projector=config.action_head_cfg.tune_projector,
            tune_diffusion_model=config.action_head_cfg.tune_diffusion_model,
        )

        self.action_horizon = config.chunk_size

        # self.action_dim = config.output_features[ACTION].shape[0]
        # self.compute_dtype = config.compute_dtype

        self.project_to_dtype(
            backbone_type=config.backbone_cfg.compute_dtype,
            action_head_type=config.action_head_cfg.compute_dtype
        )
        # Print the dtype of the two models
        logging.info(f"Backbone dtype: {self.backbone.model.dtype}")
        logging.info(f"Action head dtype: {self.action_head.dtype}")

    def project_to_dtype(self, backbone_type: torch.dtype, action_head_type: torch.dtype):
        backbone_type = map_dtype(backbone_type)
        for param in self.backbone.parameters():
            param.data = param.data.to(backbone_type)

        action_head_type = map_dtype(action_head_type)
        for param in self.action_head.parameters():
            param.data = param.data.to(action_head_type)

    def prepare_input(
        self, inputs: Dict[str, torch.Tensor]
    ) -> Tuple[BatchFeature, BatchFeature]:
        # TODO: duplicated? both are simply doing BatchFeature(data=input)
        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)
        # def to_device_with_maybe_dtype(x):
        #     # Only cast to self.compute_dtype if the tensor is floating
        #     if torch.is_floating_point(x):
        #         return x.to(self.device, dtype=self.action_head.dtype)
        #     else:
        #         # Keep original dtype
        #         return x.to(self.device)

        # backbone_inputs = tree.map_structure(to_device_with_maybe_dtype, backbone_inputs)
        # action_inputs = tree.map_structure(to_device_with_maybe_dtype, action_inputs)
        return backbone_inputs, action_inputs

    def compute_loss(
        self,
        inputs: Dict[str, torch.Tensor],
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)

        if backbone_outputs.backbone_features.dtype != map_dtype(self.action_head.compute_dtype):
            backbone_outputs.backbone_features = \
                backbone_outputs.backbone_features.to(map_dtype(self.action_head.compute_dtype))

        # Project the backbone outputs to the action head dtype
        action_head_outputs = self.action_head(backbone_outputs, action_inputs)
        return action_head_outputs

    def predict_action(
        self,
        inputs: Dict[str, torch.Tensor],
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        # Because the behavior of backbones remains the same for training and inference, we can use `forward` for backbones.
        backbone_outputs = self.backbone(backbone_inputs)
        if backbone_outputs.backbone_features.dtype != map_dtype(self.action_head.compute_dtype):
            backbone_outputs.backbone_features = \
                backbone_outputs.backbone_features.to(map_dtype(self.action_head.compute_dtype))
        action_head_outputs = self.action_head.predict_action(backbone_outputs, action_inputs)
        # self.validate_data(action_head_outputs, backbone_outputs, is_training=False)
        return action_head_outputs

    # @classmethod
    # def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
    #     tune_visual = kwargs.pop("tune_visual", True)
    #     tune_llm = kwargs.pop("tune_llm", False)
    #     tune_projector = kwargs.pop("tune_projector", True)
    #     tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)

    #     logging.info(f"Loading pretrained dual brain from {pretrained_model_name_or_path}")
    #     logging.info(f"Tune backbone vision tower: {tune_visual}")
    #     logging.info(f"Tune backbone LLM: {tune_llm}")
    #     logging.info(f"Tune action head projector: {tune_projector}")
    #     logging.info(f"Tune action head DiT: {tune_diffusion_model}")

    #     # get the current model path being downloaded
    #     try:
    #         # NOTE(YL) This downloads the model to the local cache and returns the local path to the model
    #         # saved in ~/.cache/huggingface/hub/
    #         local_model_path = snapshot_download(pretrained_model_name_or_path, repo_type="model")
    #         # HFValidationError, RepositoryNotFoundError
    #     except (HFValidationError, RepositoryNotFoundError):
    #         print(
    #             f"Model not found or avail in the huggingface hub. Loading from local path: {pretrained_model_name_or_path}"
    #         )
    #         local_model_path = pretrained_model_name_or_path

    #     pretrained_model = super().from_pretrained(
    #         local_model_path, local_model_path=local_model_path, **kwargs
    #     )

    #     pretrained_model.backbone.set_trainable_parameters(
    #         tune_visual=tune_visual, tune_llm=tune_llm
    #     )
    #     pretrained_model.action_head.set_trainable_parameters(
    #         tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
    #     )
    #     return pretrained_model


class GR00TN1Policy(PreTrainedPolicy):
    config_class = GR00TN1Config
    name = "gr00t_n1"

    def __init__(
        self,
        config: GR00TN1Config,
        dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.gr00t_model = GR00TN1Model(config)

        # Initialize the normalizer.
        self.normalizer = LinearNormalizer()

        logging.info(
            "Input features to policy: {}".format(
                ", ".join(config.input_features.keys())
            )
        )
        logging.info(
            "Output features from policy: {}".format(
                ", ".join(config.output_features.keys())
            )
        )
        obs_encoder_params = sum(p.numel() for p in self.gr00t_model.backbone.parameters())
        action_head_params = sum(p.numel() for p in self.gr00t_model.action_head.parameters())
        logging.info(f"Total parameters: {obs_encoder_params + action_head_params}")
        logging.info(f"Obs encoder parameters: {obs_encoder_params}")
        logging.info(f"Action head parameters: {action_head_params}")

    def get_optim_params(self):
        # TODO
        decay_parameters = get_parameter_names(
            self.gr00t_model,
            forbidden_layer_types=ALL_LAYERNORM_LAYERS
        )
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        if self.config.optimizer_vlm_lr is None:
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in self.gr00t_model.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.config.optimizer_weight_decay,
                },
                {
                    "params": [
                        p for n, p in self.gr00t_model.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]
        else:
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in self.gr00t_model.backbone.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.config.optimizer_vlm_weight_decay,
                    "lr": self.config.optimizer_vlm_lr,
                },
                {
                    "params": [
                        p for n, p in self.gr00t_model.backbone.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                    "lr": self.config.optimizer_vlm_lr,
                },
                {
                    "params": [
                        p for n, p in self.gr00t_model.action_head.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.config.optimizer_weight_decay,
                    "lr": self.config.optimizer_lr,
                },
                {
                    "params": [
                        p for n, p in self.gr00t_model.action_head.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                    "lr": self.config.optimizer_lr,
                },
            ]
        return optimizer_grouped_parameters

    def prepare_action(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Prepare action pad to max length and prepare the masks.
        action_dim = batch[ACTION].shape[-1]
        assert action_dim <= self.config.action_head_cfg.max_action_dim, \
            f"Action dimension {action_dim} is greater than max action dimension {self.config.action_head_cfg.max_action_dim}"
        batch[ACTION] = torch.nn.functional.pad(
            batch[ACTION],
            pad=(0, self.config.action_head_cfg.max_action_dim - action_dim),
            value=0.0
        )
        action_mask = torch.zeros(
            batch[ACTION].shape, dtype=torch.int64, device=self.device
        )
        action_mask[:, :, :action_dim] = 1
        batch["action_mask"] = action_mask
        batch_size = batch[ACTION].shape[0]
        batch["segmentation_target"] = torch.zeros(
            (batch_size, 2), dtype=torch.int64, device=self.device
        )
        batch["segmentation_target_mask"] = torch.zeros(
            (batch_size, 1), dtype=torch.int64, device=self.device
        )
        batch["has_real_action"] = torch.ones(
            (batch_size,), dtype=torch.bool, device=self.device
        )
        return batch

    def prepare_state(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Pad the state to max length
        state_dim = batch[OBS_STATE_PREFIX].shape[-1]
        assert state_dim <= self.config.action_head_cfg.max_state_dim, \
            f"State dimension {state_dim} is greater than max state dimension {self.config.action_head_cfg.max_state_dim}"
        state = batch.pop(OBS_STATE_PREFIX)
        batch["state"] = torch.nn.functional.pad(
            state,  # (B, T, D) -> (B, T, max_state_dim)
            pad=(0, self.config.action_head_cfg.max_state_dim - state_dim),
            value=0.0
        )
        state_mask = torch.zeros_like(
            batch["state"], dtype=torch.int64, device=self.device
        )
        state_mask[:, :, :state_dim] = 1
        batch["state_mask"] = state_mask
        return batch

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, None]:
        """
        Run the batch through the model and compute the loss for training.
        """
        # logging.info(f"Batch before processing:")
        # for key, value in batch.items():
        #     try:
        #         logging.info(f"Key: {key}, Value: {value.shape}, min: {value.min()}, max: {value.max()}")
        #     except:
        #         logging.info(f"Key: {key}, Value: {value}")
        batch = self.normalizer.normalize(batch)

        vlm_inputs_collated = vlm_processor.collate_batch(batch)
        vlm_inputs_collated = dict_apply(
            vlm_inputs_collated,
            lambda x: x.to(self.device)
        )
        batch = {**batch, **vlm_inputs_collated}
        batch = self.prepare_state(batch)
        batch = self.prepare_action(batch)
        loss = self.gr00t_model.compute_loss(batch)
        # no output_dict so returning None
        return loss, None

    @torch.no_grad
    def predict_action(
        self, batch: dict[str, torch.Tensor]
    ) -> ActionPredictionOutput:
        """
        For inference - prediction action from observation.
        """
        # print(f"Predict action batch before normalization: {batch[ACTION]}")
        batch = self.normalizer.normalize(batch)

        vlm_inputs_collated = vlm_processor.collate_batch(batch)
        vlm_inputs_collated = dict_apply(
            vlm_inputs_collated,
            lambda x: x.to(self.device)
        )
        batch = {**batch, **vlm_inputs_collated}
        batch = self.prepare_state(batch)
        # print(f"Predict action batch after normalization: {batch[ACTION]}")
        naction = self.gr00t_model.predict_action(batch)
        # logging.info(f"Predict action naction shape: {naction.shape}")
        action = self.normalizer[ACTION].unnormalize(
            naction[..., :self.config.action_dim]  # Take only the valid dimensions.
        )
        return ActionPredictionOutput(
            action=action
        )

    @property
    def device(self):
        return get_device_from_parameters(self.gr00t_model)
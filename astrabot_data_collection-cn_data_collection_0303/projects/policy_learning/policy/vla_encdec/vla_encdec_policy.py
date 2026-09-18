"""
Author: Si-Yuan Huang
Date: 2025-04-17 04:43:49
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-21 04:40:31
FilePath: /code/projects/robot_learning/robot_learning/policy/vla_encdec/vla_encdec_policy.py
Description: VLA Encoder-Decoder Policy Implementation.

"""

# from dataclasses import asdict
# from typing import Any
import torch
import torch.nn as nn
from torch import Tensor
from robot_common.constants import (
    ACTION,
    PROMPT_PREFIX,
)
from typing import Any, Dict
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
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from policy_learning.policy.vla_encdec.vla_encdec_configs import PaliGemmaDiTConfig
from robot_common.data_types import FeatureType


def prepare_images(
    batch: dict[str, torch.Tensor], feature_meta: Dict[str, Any], **kwargs
):
    images = []
    img_masks = []
    image_keys = list(feature_meta.keys())
    for key in image_keys:
        img = batch.pop(key)
        # TODO: We need to support multiple observation steps.
        # HACK: Remove the observation step dimension if it is only 1.
        if img.ndim == 5 and img.shape[1] == 1:
            img = img[:, 0, ...]
        bsize = img.shape[0]
        device = img.device
        # TODO: update to the latest padding mask format.
        if f"padding_mask_{key}" in batch:
            mask = ~batch[f"padding_mask_{key}"].bool()
        else:
            mask = torch.ones(bsize, dtype=torch.bool, device=device)
        images.append(img)
        img_masks.append(mask)
    return {"pixel_values": images, "pixel_mask": img_masks}


def prepare_language(batch: dict[str, list[str] | Any], **kwargs):
    # TODO(pi0): Set the prompt key here; dataset should support the task key.
    tasks = batch[PROMPT_PREFIX]
    # PaliGemma prompt has to end with a new line
    # tasks = [task if task.endswith("\n") else f"{task}\n" for task in tasks]
    return {"lang_list": tasks}


def prepare_vl(batch: dict[str, torch.Tensor | list[str]], feature_meta, **kwargs):
    image_data = prepare_images(batch, feature_meta=feature_meta)
    lang_data = prepare_language(batch)
    return {
        "pixel_values": image_data["pixel_values"],
        "pixel_mask": image_data["pixel_mask"],
        "lang_list": lang_data["lang_list"],
    }


# def prepare_state(batch: dict[str, Tensor], **kwargs):
#     ...

# def prepare_action(batch: dict[str, Tensor], **kwargs):
#     ...


class VLAEncoderDecoderModel(nn.Module):
    # TODO: put this in a config.
    modality_process_mapping = {
        FeatureType.VISUAL: prepare_images,
        FeatureType.VISUAL_LANGUAGE: prepare_vl,
        FeatureType.PROMPT: prepare_language,
    }

    def __init__(self, config: PaliGemmaDiTConfig):
        super().__init__()
        self.config = config
        self.encoders, self.encoder_modalities = (
            self._make_encoders()
        )  # ENCODERS FOR ALL FEATURE MODALITIES
        self.action_head = config.action_head.build()  # ACTION HEAD

        # logging.info(
        #     f"VLAEncdorDecoderModel initialized with config type: {PreTrainedConfig.get_choice_name(config)}"
        # )

    def init_weights(self):
        # This is called when the policy is freshly created.
        # This is to avoid redundant loading of pretrained weights to some of the components
        # when the policy is loaded from a trained checkpoint.
        for encoder in self.encoders.values():
            if hasattr(encoder, "init_weights"):
                encoder.init_weights()
        if hasattr(self.action_head, "init_weights"):
            self.action_head.init_weights()

    def _make_encoders(self):
        encoders = nn.ModuleDict()
        modalities = []
        for feature_modality, encoder_config in self.config.encoders.items():
            encoders[feature_modality] = encoder_config.build()
            modalities.append(feature_modality)
        return encoders, modalities

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoders.train(mode)
        self.action_head.train(mode)

    def encode_features(self, nbatch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        embedding_list = []  # N modalities x (B, emb, dim)
        attn_mask_list = []  # N modalities x (B, emb)
        for feature_modality, encoder in self.encoders.items():
            modality_process_fn = self.modality_process_mapping[feature_modality]
            feature_data = modality_process_fn(
                nbatch,
                feature_meta=self.config.get_modality_meta(feature_modality)
            )
            feature_embs, attn_mask = encoder(feature_data)
            embedding_list.append(feature_embs)
            attn_mask_list.append(attn_mask)
        embedding_list = torch.cat(embedding_list, dim=1)  # (B, N*emb, dim)
        attn_mask_list = torch.cat(attn_mask_list, dim=1)  # (B, N*emb)
        return embedding_list, attn_mask_list

    def forward(
        self, nbatch: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor] | None]:
        embedding_list, attn_mask_list = self.encode_features(nbatch)
        loss, meta_dict = self.action_head(
            nbatch,
            encoder_hidden_states=embedding_list,
            encoder_attention_mask=attn_mask_list,
        )
        return loss, meta_dict

    def predict_action(
        self,
        nbatch: dict[str, Tensor],
    ) -> torch.Tensor:
        embedding_list, _ = self.encode_features(nbatch)
        nactions = self.action_head.predict_action(
            nbatch,
            encoder_hidden_states=embedding_list,
            encoder_attention_mask=None,
            chunk_size=self.config.chunk_size,
            action_dim=self.config.action_dim,
        )
        return nactions


class VLAEncoderDecoderPolicy(PreTrainedPolicy):
    """
    Wrapper class around VLAEncoderDecoderModel to train and run inference within LeRobotDataset.
    """

    config_class = PaliGemmaDiTConfig
    name = "vla_encdec"

    def __init__(
        self,
        config: PaliGemmaDiTConfig,
        dataset_stats: dict[str, dict[str, Tensor]] | None = None,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                    the configuration class is used.
            dataset_stats: Dataset statistics to be used for normalization. If not passed here, it is expected
                that they will be passed with a call to `load_state_dict` before the policy is used.
        """
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.normalizer = LinearNormalizer()
        self.model = VLAEncoderDecoderModel(config)

    def init_weights(self):
        self.model.init_weights()

    def get_optim_params(self) -> dict:
        # return self.model.parameters()
        # TODO
        decay_parameters = get_parameter_names(self.model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        if self.config.optimizer_vlm_lr is None:
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p
                        for n, p in self.model.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.config.optimizer_weight_decay,
                },
                {
                    "params": [
                        p
                        for n, p in self.model.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]
        else:
            raise NotImplementedError("Not implemented.")
        # else:
        #     if FeatureType.VISUAL_LANGUAGE in self.config.encoders:
        #         optimizer_grouped_parameters = [
        #             # PaliGemma parameters.
        #             {
        #                 "params": [
        #                     p
        #                     for n, p in self.model.encoders[
        #                         FeatureType.VISUAL_LANGUAGE
        #                     ].named_parameters()
        #                     if (n in decay_parameters and p.requires_grad)
        #                 ],
        #                 "weight_decay": self.config.optimizer_vlm_weight_decay,
        #                 "lr": self.config.optimizer_vlm_lr,
        #             },
        #             {
        #                 "params": [
        #                     p
        #                     for n, p in self.model.encoders[
        #                         FeatureType.VISUAL_LANGUAGE
        #                     ].named_parameters()
        #                     if (n not in decay_parameters and p.requires_grad)
        #                 ],
        #                 "weight_decay": 0.0,
        #                 "lr": self.config.optimizer_vlm_lr,
        #             },
        #             # Action head / state action encoder-decoder parameters.
        #             {
        #                 "params": [
        #                     p
        #                     for n, p in self.model.named_parameters()
        #                     if FeatureType.VISUAL_LANGUAGE.value not in n and n in decay_parameters and p.requires_grad
        #                 ],
        #                 "weight_decay": self.config.optimizer_weight_decay,
        #             },
        #             {
        #                 "params": [
        #                     p
        #                     for n, p in self.model.named_parameters()
        #                     if FeatureType.VISUAL_LANGUAGE.value not in n and n not in decay_parameters and p.requires_grad
        #                 ],
        #                 "weight_decay": 0.0,
        #             },
        #         ]
        #     else:
        #         raise ValueError(
        #             f"Feature modality {FeatureType.VISUAL_LANGUAGE} not found in config."
        #         )
        return optimizer_grouped_parameters

    @torch.no_grad
    def predict_action(
        self,
        batch: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """
        nbatch = self.normalizer(batch)
        nactions = self.model.predict_action(nbatch)
        # nactions = nactions[:, :, :self.config.action_dim]  # exclude the padding dims
        actions = self.normalizer[ACTION].unnormalize(nactions)
        return ActionPredictionOutput(action=actions)

    def forward(
        self,
        batch: dict[str, Tensor],
    ) -> tuple[Tensor, dict[str, Tensor]]:
        self.model.train()
        nbatch = self.normalizer.normalize(batch)
        losses, _ = self.model.forward(nbatch)
        return losses, None

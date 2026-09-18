"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-11 11:59:14
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-04-09 12:40:00
FilePath: /code/policy_learning_pipline/robot_learning/policy/gemma_dit/gemma_dit_policy.py
Description: PaliGemma-DiT Policy Implementation.

"""
from dataclasses import asdict
# from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from robot_common.constants import (
    ACTION,
    OBS_STATE_PREFIX,
    PROMPT_PREFIX,
)
from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import ActionDiT
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.gemma_dit.gemma_dit_config import GemmaDiTConfig
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from policy_learning.policy.modules.observation_encoders.state_action_encoders import (
    ActionEncoder,
    SingleEmbodimentMLP,
)
from policy_learning.policy.modules.vlm.paligemma.paligemma_backbone import PaliGemmaBackbone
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
import logging


class GemmaDiTModel(nn.Module):
    def __init__(self, config: GemmaDiTConfig):
        super().__init__()
        config.validate_features()
        self.config = config

        # Initialize the VLM backbone.
        self.paligemma_model = PaliGemmaBackbone(config.vlm_model)

        # Initialize action state encoder-decoder and action head.
        if config.max_state_dim is not None:
            self.max_state_dim = config.max_state_dim
        else:
            assert OBS_STATE_PREFIX in config.input_features, \
                f"Only takes one {OBS_STATE_PREFIX=} input. Pack your state in the data config."
            self.max_state_dim = config.input_features[OBS_STATE_PREFIX]["shape"][-1]

        if config.max_action_dim is not None:
            self.max_action_dim = config.max_action_dim
        else:
            self.max_action_dim = config.action_dim

        vlm_embedding_dim = config.vlm_model.paligemma_config["hidden_size"]
        self.input_embedding_dim = config.input_embedding_dim

        self.vlm_embd_proj = None
        if vlm_embedding_dim != self.input_embedding_dim:
            self.vlm_embd_proj = nn.Linear(
                vlm_embedding_dim, self.input_embedding_dim,
            )

        self.state_action_hidden_size = config.state_action_hidden_size
        self.max_action_dim = (
            config.max_action_dim
            if config.max_action_dim is not None
            else config.action_dim
        )
        # State Encoder
        self.state_encoder = SingleEmbodimentMLP(
            input_dim=self.max_state_dim,
            hidden_dim=self.state_action_hidden_size,
            output_dim=self.input_embedding_dim
        )
        # Action Encoder - Decoder
        self.action_encoder = ActionEncoder(
            action_dim=self.max_action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = SingleEmbodimentMLP(
            input_dim=self.state_action_hidden_size,
            hidden_dim=self.state_action_hidden_size,
            output_dim=self.max_action_dim
        )
        self.action_feature_pos_emb = nn.Embedding(self.config.chunk_size, self.input_embedding_dim)
        nn.init.normal_(self.action_feature_pos_emb.weight, mean=0.0, std=0.02)
        self.action_head = ActionDiT(
            **asdict(config.action_head)
        )
        self.flow_matching_scheduler = config.noise_scheduler.build()
        logging.info(f"Paligemma params: {sum(p.numel() for p in self.paligemma_model.parameters())}.")

    def train(self, mode: bool = True):
        super().train(mode)
        self.paligemma_model.train(mode)

    def prepare_paligemma_inputs(
        self,
        batch: dict[str, Tensor],
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Prepare all the images in the batch.

        Returns:
            images: list of images [[B, C, H, W] * n_views]
            img_masks: list of masks indicating if the image is valid. [B, n_views]
        """
        images = []
        img_masks = []

        present_img_keys = [
            key
            for key in self.config.visual_features
            if key in batch
        ]
        missing_img_keys = [
            key
            for key in self.config.visual_features
            if key not in batch
        ]

        assert len(present_img_keys) > 0, \
            f"All image features are missing from the batch.\
                At least one expected. (batch: {batch.keys()}) (image_features:{self.config.visual_features})"
        assert len(missing_img_keys) == 0, \
            f"There should be no missing image features.\
                Missing: {missing_img_keys} (image_features:{self.config.visual_features})"

        # Preprocess image features present in the batch
        for key in present_img_keys:
            img = batch.pop(key)
            # HACK: Remove the observation step dimension if it is only 1.
            if img.ndim == 5 and img.shape[1] == 1:  # [B, n_obs_steps, C, H, W]
                img = img[:, 0, ...]
            # TODO: Do not need to do this here, already done in data config.
            # if self.config.resize_imgs_with_padding is not None:
            #     img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)
            # Normalize from range [0,1] to [-1,1] as expacted by siglip
            # TODO: Already done in self.normalizer.
            # img = img * 2.0 - 1.0
            bsize = img.shape[0]
            device = img.device
            mask = torch.ones(bsize, dtype=torch.bool, device=device)
            images.append(img)
            img_masks.append(mask)
        # Create image features not present in the batch
        # as fully 0 padded images.
        # for _ in range(len(missing_img_keys)):
        #     # if num_empty_cameras >= self.config.empty_cameras:
        #     #     break
        #     img = torch.ones_like(img) * -1
        #     mask = torch.zeros_like(mask)
        #     images.append(img)
        #     img_masks.append(mask)

        # Prepare language features
        task_list = batch.pop(PROMPT_PREFIX)
        task_list = [task if task.endswith("\n") else f"{task}\n" for task in task_list]
        return images, img_masks, task_list

    def prepare_action(
        self,
        batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepare action pad to max length and prepare the masks.

        Args:
            batch: dict[str, torch.Tensor]
                The normalized batch dictionary containing the action.

        Returns:
            action: torch.Tensor: The action tensor padded to the max action dimension.
            action_mask: torch.Tensor: The mask tensor denoting the valid action dimensions.
            has_real_action: TODO: duplicated to action_is_pad.
        """
        # Prepare action pad to max length and prepare the masks.
        action_dim = self.config.action_dim  # The actual action dimension.
        action = batch.pop(ACTION)
        batch_size = action.shape[0]
        assert action_dim <= self.max_action_dim, \
            f"Action dimension {action_dim} is greater than max action dimension {self.max_action_dim}"
        if action_dim < self.max_action_dim:
            action = torch.nn.functional.pad(
                action,
                pad=(0, self.config.max_action_dim - action_dim),
                value=0.0
            )
        action_mask = torch.zeros(
            action.shape, dtype=torch.int64, device=self.device
        )
        action_mask[:, :, :action_dim] = 1  # denote valid action dimensions.
        
        # segmentation_target = torch.zeros(
        #     (batch_size, 2), dtype=torch.int64, device=self.device
        # )
        # segmentation_target_mask = torch.zeros(
        #     (batch_size, 1), dtype=torch.int64, device=self.device
        # )
        has_real_action = torch.ones(
            (batch_size,), dtype=torch.bool, device=self.device
        )  # TODO: replace with is_action_pad
        return action, action_mask, has_real_action

    def prepare_state(
        self,
        batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Prepare state
        state_dim = batch[OBS_STATE_PREFIX].shape[-1]
        # assert state_dim <= self.max_state_dim, \
        #     f"State dimension {state_dim} is greater than max state dimension {self.max_state_dim}"
        state = batch.pop(OBS_STATE_PREFIX)
        if state_dim < self.max_state_dim:
            state = torch.nn.functional.pad(
                state,  # (B, T, D) -> (B, T, max_state_dim)
                pad=(0, self.config.max_state_dim - state_dim),
                value=0.0
            )
        state_mask = torch.zeros_like(
            state, dtype=torch.int64, device=self.device
        )
        state_mask[:, :, :state_dim] = 1
        return state, state_mask

    def forward(
        self,
        batch: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor] | None]:
        images, img_masks, task_list = self.prepare_paligemma_inputs(batch)
        state, _ = self.prepare_state(batch)
        
        action, action_mask, _ = self.prepare_action(batch)

        # print(f"state: {state.shape}, dtype: {state.dtype}")  # [B, T, D]
        # print(f"action: {action.shape}, dtype: {action.dtype}")  # [B, T, D]
        B = action.shape[0]

        vlm_embeds, _ = self.paligemma_model.forward(
            images, img_masks, task_list, fill_kv_cache=False
        )
        if vlm_embeds.dtype != self.action_head.dtype:
            vlm_embeds = vlm_embeds.to(self.action_head.dtype)
        if self.vlm_embd_proj is not None:
            # Project to the input embedding dim.
            # print(f"vlm_embeds: {vlm_embeds.shape}")  # [B, L, 2048]
            vlm_embeds = self.vlm_embd_proj(vlm_embeds)
        x_1 = action
        noise = torch.randn(x_1.shape, device=x_1.device, dtype=x_1.dtype)

        if self.config.input_perturb > 0:
            noise_perturbed = noise + self.config.input_perturb * torch.randn(
                x_1.shape, device=x_1.device
            )
        else:
            noise_perturbed = noise
        timesteps = self.flow_matching_scheduler.sample_timesteps(
            bsz=B, device=x_1.device, dtype=x_1.dtype
        )

        x_t = self.flow_matching_scheduler.add_noise(
            original_samples=x_1,
            noise=noise_perturbed,  # Use perturbed noise for training.
            timesteps=timesteps
        )
        u_t = self.flow_matching_scheduler.get_target(
            original_samples=x_1,
            noise=noise,  # The target is the unperturbed noise.
        )
        # Convert (continuous) t -> discrete if needed
        t_discretized = (timesteps * self.config.num_timestep_buckets).long()

        action_features = self.action_encoder(x_t, t_discretized)

        # TODO: why only added to action features?
        pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=x_1.device)
        pos_embs = self.action_feature_pos_emb(pos_ids).unsqueeze(0)  # [1, T, D]
        action_features = action_features + pos_embs


        # print(self.state_encoder)
        state_features = self.state_encoder(state)
        # print(f"state_features: {state_features.shape}, dtype: {state_features.dtype}")  # [B, T, D]
        sa_embs = torch.cat((state_features, action_features), dim=1)

        model_output = self.action_head(
            hidden_states=sa_embs,
            encoder_hidden_states=vlm_embeds,
            encoder_attention_mask=None,  # TODO: what should we put here?
            timestep=t_discretized,
        )
        model_pred = self.action_decoder(model_output)
        v_t = model_pred[:, -action.shape[1]:]  # [B, T, max_action_dim]

        loss = F.mse_loss(v_t, u_t, reduction="none") * action_mask  # Exclude the padded action dimensions.
        loss = loss.sum() / action_mask.sum()
        return loss, None

    def predict_action(
        self,
        batch: dict[str, Tensor],
    ) -> torch.Tensor:
        images, img_masks, task_list = self.prepare_paligemma_inputs(batch)
        state, _ = self.prepare_state(batch)
        vlm_embeds, _ = self.paligemma_model.forward(
            images, img_masks, task_list, fill_kv_cache=False
        )
        if vlm_embeds.dtype != self.action_head.dtype:
            vlm_embeds = vlm_embeds.to(self.action_head.dtype)
        if self.vlm_embd_proj is not None:
            # Project to the input embedding dim.
            vlm_embeds = self.vlm_embd_proj(vlm_embeds)

        state_features = self.state_encoder(state)

        B = state.shape[0]
        device = state.device
        noise = torch.randn(
            size=(B, self.config.chunk_size, self.max_action_dim),
            dtype=state.dtype,
            device=device,
        )
        x_t = noise
        num_steps = self.flow_matching_scheduler.num_inference_steps
        for step in range(num_steps):
            t_cont = step / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.config.num_timestep_buckets)
            timesteps_tensor = torch.full(
                size=(B,), fill_value=t_discretized, device=device
            ).long()
            action_features = self.action_encoder(x_t, timesteps_tensor)

            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.action_feature_pos_emb(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs
            sa_embs = torch.cat((state_features, action_features), dim=1)
            model_output = self.action_head(
                hidden_states=sa_embs,
                encoder_hidden_states=vlm_embeds,
                encoder_attention_mask=None,  # TODO: what should we put here?
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output)
            v_t = pred[:, -self.config.chunk_size:]
            x_t = self.flow_matching_scheduler.step(
                model_output=v_t,
                timestep=t_cont,  # useless
                sample=x_t,
            ).prev_sample
        return x_t[:, :, :self.config.action_dim]  # exclude the padding dims

    @property
    def device(self):
        return self.action_head.device


class GemmaDiTPolicy(PreTrainedPolicy):
    """
    Wrapper class around PI0FlowMatching model to train and run inference within LeRobotDataset.
    """

    config_class = GemmaDiTConfig
    name = "gemma_dit"

    def __init__(
        self,
        config: GemmaDiTConfig,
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
        self.model = GemmaDiTModel(config)

    def get_optim_params(self) -> dict:
        # TODO
        decay_parameters = get_parameter_names(self.model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        if self.config.optimizer_vlm_lr is None:
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.config.optimizer_weight_decay,
                },
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]
        else:
            optimizer_grouped_parameters = [
                # PaliGemma parameters.
                {
                    "params": [
                        p for n, p in self.model.paligemma_model.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.config.optimizer_vlm_weight_decay,
                    "lr": self.config.optimizer_vlm_lr,
                },
                {
                    "params": [
                        p for n, p in self.model.paligemma_model.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                    "lr": self.config.optimizer_vlm_lr,
                },
                # Action head / state action encoder-decoder parameters.
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if ("paligemma_model" not in n and n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.config.optimizer_weight_decay,
                },
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if ("paligemma_model" not in n and n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]
        return optimizer_grouped_parameters

    @torch.no_grad
    def predict_action(
        self, batch: dict[str, Tensor], noise: Tensor | None = None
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
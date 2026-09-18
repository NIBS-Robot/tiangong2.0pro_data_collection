"""
Author: Si-Yuan Huang WLS
Date: 2025-08-20 11:05:27
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-08-20 11:05:27
FilePath: robot_packages/projects/policy_learning/policy/diffpo/vit_dit_flag_policy.py
Description:
1. add task state progress judge. based on the diffpolicy vitdit model.
"""

import torch
import logging
import torch.nn as nn
from typing import Dict, Any
from dataclasses import asdict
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
from robot_common.constants import ACTION
from torch.nn import functional as F
from robot_common.constants import OBS_STATE_PREFIX
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.diffpo.dit_policy_config import DiffPoDiTFlagConfig
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder import TimmObsEncoder
from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import ActionDiT
from policy_learning.policy.modules.observation_encoders.state_action_encoders import (
    ActionEncoder,
    SingleEmbodimentMLP,
)
from policy_learning.policy.modules.observation_encoders.observation_mlp import (
    ImageFeatureEncoderMlp,
    StateEncoderMlp,
)


class DiffPoDiTFlagModel(nn.Module):
    def __init__(
        self,
        shape_meta: Dict[str, Any],
        config: DiffPoDiTFlagConfig
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size  # hidden size of the linear encoders.
        self.input_embedding_dim = config.input_embedding_dim  # Must be attention_head_dim * num_attention_heads.
        self.action_horizon = config.chunk_size
        self.num_timestep_buckets = config.num_timestep_buckets
        self.action_dim = config.action_dim
        self.task_state_loss_threshold = config.task_state_loss_threshold

        self.use_state_encoder = len(config.state_features) > 0
        if config.max_state_dim is not None:
            self.max_state_dim = config.max_state_dim
        else:
            if self.use_state_encoder:
                assert OBS_STATE_PREFIX in config.input_features, \
                    "Only takes one `observation_state` input."
                self.max_state_dim = config.input_features[OBS_STATE_PREFIX]["shape"][-1]
            else:
                self.max_state_dim = 0

        # State Encoder
        # If there is not state key in the input features, downgrade to visual-only model.
        if self.use_state_encoder:
            self.state_encoder = SingleEmbodimentMLP(
                input_dim=self.max_state_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.input_embedding_dim
            )

        # Action Encoder - Decoder
        self.action_encoder = ActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = SingleEmbodimentMLP(
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim
        )

        # Ensures the output emb dim match the model's needs.
        self.config.obs_encoder.n_emb = self.input_embedding_dim
        self.config.obs_encoder.frozen = not config.tune_vision_encoder
        self.obs_encoder = TimmObsEncoder(
            shape_meta=shape_meta,
            n_obs_steps=config.n_obs_steps,
            **asdict(self.config.obs_encoder)
        )
        self.action_head = ActionDiT(
            **asdict(config.action_head)
        )

        self.flow_matching_scheduler = config.noise_scheduler.build()
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)    
            
        # task state progress judge
        image_state_encoder_dim = int(self.hidden_size/4)
        self.progress_image_encoder_mlp = ImageFeatureEncoderMlp(
            input_dim=self.input_embedding_dim,
            hidden_dim1=self.hidden_size,
            hidden_dim2=int(image_state_encoder_dim*2),
            output_dim=image_state_encoder_dim
        )
        self.progress_state_encoder_mlp = StateEncoderMlp(
            input_dim=self.max_state_dim,
            hidden_dim=int(image_state_encoder_dim/2),
            output_dim=image_state_encoder_dim
        )
        self.progress_concat_encoder_mlp = ImageFeatureEncoderMlp(
            input_dim=int(image_state_encoder_dim*3),
            hidden_dim1=self.hidden_size,
            hidden_dim2=image_state_encoder_dim,
            output_dim=1
        )
            
        self.set_trainable_parameters(
            tune_projector=config.tune_projector,
            tune_diffusion_model=config.tune_diffusion_model,
            tune_vision_encoder=config.tune_vision_encoder,
        )

    def set_trainable_parameters(
        self,
        tune_projector: bool,
        tune_diffusion_model: bool,
        tune_vision_encoder: bool,
    ):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        self.tune_vision_encoder = tune_vision_encoder
        for p in self.parameters():
            # if name.startswith("obs_encoder"):
            #     # Obs encoder is handled in the TimmObsEncoder.
            #     # logging.info(f"Obs encoder trainable parameter: {name}")
            #     continue
            p.requires_grad = True
        if not tune_projector:
            if self.use_state_encoder:
                self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
            logging.info("State action encoder and decoder are frozen.")
        if not tune_diffusion_model:
            self.action_head.requires_grad_(False)
            logging.info("Diffusion action head is frozen.")

        if not tune_vision_encoder:
            # Disable only the gradient of the pretrained part of the vision encoder.
            self.obs_encoder.key_model_map.requires_grad_(False)
            logging.info("Vision encoder is frozen.")

        if not any(p.requires_grad for p in self.parameters()):
            logging.warning("No action head trainable parameters found!")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                if self.use_state_encoder:
                    self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.action_head.eval()
            if not self.config.tune_vision_encoder:
                self.obs_encoder.key_model_map.eval()

    def _prepare_vision_embeds(
        self,
        nobs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        If n_obs_steps is 1, the vision embeds from TimmObsEncoder will be [B, num_input_embeds],
        which should be converted to [B, 1, num_input_embeds].
        """
        vision_embeds = self.obs_encoder(nobs)  # [B, seq_len, num_input_embeds] or [B, num_input_embeds]
        if len(vision_embeds.shape) == 2:
            vision_embeds = vision_embeds.unsqueeze(1)  # convert to (B, 1, num_input_embeds)
        return vision_embeds

    def compute_loss(
        self,
        nbatch: dict[str, torch.Tensor]  # TODO: Use BatchFeature
    ) -> torch.Tensor:
        """

        Input:
            nbatch: dict[str, torch.Tensor]: Normalized batch with action key.
        Output:
            loss: torch.Tensor
            None
        """
        self.set_frozen_modules_to_eval_mode()
        device = nbatch[next(iter(nbatch))].device
        nactions = nbatch.pop(ACTION)
        nobs = nbatch

        B = nactions.shape[0]
        vision_embeds = self._prepare_vision_embeds(nobs)

        x_1 = nactions
        noise = torch.randn(x_1.shape, device=x_1.device, dtype=x_1.dtype)

        if self.config.input_perturb > 0:
            noise_perturbed = noise + self.config.input_perturb * torch.randn(
                x_1.shape, device=x_1.device
            )
        else:
            noise_perturbed = noise

        timesteps = self.flow_matching_scheduler.sample_timesteps(
            bsz=B, device=device, dtype=nactions.dtype
        )  # (B, )
        # timesteps_expanded = timesteps[:, None, None]  # (B, 1, 1)

        x_t = self.flow_matching_scheduler.add_noise(
            original_samples=x_1,
            noise=noise_perturbed,  # Use perturbed noise for training.
            timesteps=timesteps
        )
        u_t = self.flow_matching_scheduler.get_target(
            original_samples=x_1,
            noise=noise,  # The target is the unperturbed noise.
        )

        t_discretized = (timesteps * self.num_timestep_buckets).long()
        action_features = self.action_encoder(x_t, t_discretized)

        if self.config.add_pos_embed:
            # TODO: why only added to action features?
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        if self.use_state_encoder:
            state_features = self.state_encoder(nobs[OBS_STATE_PREFIX])
            sa_embs = torch.cat((state_features, action_features), dim=1)  # (B, 1 + action_horizon, num_input_embeds)
        else:
            sa_embs = action_features

        # vl_embs = vl_embeds
        # vl_attn_mask = backbone_output.backbone_attention_mask
        model_output = self.action_head(
            hidden_states=sa_embs,
            encoder_hidden_states=vision_embeds,
            encoder_attention_mask=None,  # TODO: what should we put here?
            timestep=t_discretized,
        )
        model_pred = self.action_decoder(model_output)
        v_t = model_pred[:, -nactions.shape[1]:]

        action_is_pad = nobs.get("action_is_pad", None)  # (B, action_horizon)
        if action_is_pad is not None:
            in_episode_bound = (~action_is_pad).unsqueeze(-1)  # (B, action_horizon, 1)
            loss = F.mse_loss(u_t, v_t, reduction="none") * in_episode_bound  # (B, action_horizon, action_dim)
            in_episode_bound = in_episode_bound.expand_as(loss)  # (B, action_horizon, action_dim)
            loss = loss.sum() / in_episode_bound.sum()
        else:
            loss = F.mse_loss(u_t, v_t)
            
        # compute task state progress loss
        if 'progress_label' in nbatch:
            progress_label = nbatch['progress_label']
            v_patch = vision_embeds.shape[1] 
            chest_start_index, chest_end_index = int(v_patch/8), int(v_patch/4)
            chest_image_features = vision_embeds[:, chest_start_index:chest_end_index, :]
            chest_image_features = chest_image_features.mean(dim=1)
            chest_image_features = self.progress_image_encoder_mlp(chest_image_features)
            head_start_index, head_end_index = int(v_patch/4+v_patch/8), int(v_patch/2)
            head_image_features = vision_embeds[:, head_start_index:head_end_index, :]
            head_image_features = head_image_features.mean(dim=1)
            head_image_features = self.progress_image_encoder_mlp(head_image_features)
            image_features = torch.cat([chest_image_features, head_image_features], dim=-1)
            
            obs_robot_state = nobs[OBS_STATE_PREFIX][:, -1, :]
            obs_robot_features = self.progress_state_encoder_mlp(obs_robot_state)
            concat_features = torch.cat([image_features, obs_robot_features], dim=-1)
            task_progress = self.progress_concat_encoder_mlp(concat_features)
            
            criterion = nn.BCEWithLogitsLoss()
            progress_flag_loss = criterion(task_progress, progress_label)
            loss += progress_flag_loss * self.task_state_loss_threshold
     
        return loss

    @torch.no_grad()
    def predict_task_success_flag(
        self,
        nobs: dict[str, torch.Tensor]  # TODO: Use BatchFeature
    ) -> torch.Tensor:
        vision_embeds = self._prepare_vision_embeds(nobs)
        v_patch = vision_embeds.shape[1] 
        chest_start_index, chest_end_index = int(v_patch/8), int(v_patch/4)
        chest_image_features = vision_embeds[:, chest_start_index:chest_end_index, :]
        chest_image_features = chest_image_features.mean(dim=1)
        chest_image_features = self.progress_image_encoder_mlp(chest_image_features)
        head_start_index, head_end_index = int(v_patch/4+v_patch/8), int(v_patch/2)
        head_image_features = vision_embeds[:, head_start_index:head_end_index, :]
        head_image_features = head_image_features.mean(dim=1)
        head_image_features = self.progress_image_encoder_mlp(head_image_features)
        image_features = torch.cat([chest_image_features, head_image_features], dim=-1)
        
        obs_robot_state = nobs[OBS_STATE_PREFIX][:, -1, :]
        obs_robot_features = self.progress_state_encoder_mlp(obs_robot_state)
        concat_features = torch.cat([image_features, obs_robot_features], dim=-1)
        task_progress = self.progress_concat_encoder_mlp(concat_features)
        probability = torch.sigmoid(task_progress)
        
        return probability

    @torch.no_grad()
    def predict_action(
        self,
        nobs: dict[str, torch.Tensor]  # TODO: Use BatchFeature
    ) -> torch.Tensor:
        vision_embeds = self._prepare_vision_embeds(nobs)

        if self.use_state_encoder:
            state_features = self.state_encoder(nobs[OBS_STATE_PREFIX])
        else:
            state_features = None

        B = vision_embeds.shape[0]
        device = vision_embeds.device
        noise = torch.randn(
            size=(B, self.action_horizon, self.action_dim),
            dtype=vision_embeds.dtype,
            device=device,
        )
        num_steps = self.flow_matching_scheduler.num_inference_steps

        x_t = noise
        for step in range(num_steps):
            t_cont = step / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)
            timesteps_tensor = torch.full(
                size=(B,), fill_value=t_discretized, device=device
            ).long()
            action_features = self.action_encoder(x_t, timesteps_tensor)
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs
            if self.use_state_encoder:
                sa_embs = torch.cat((state_features, action_features), dim=1)
            else:
                sa_embs = action_features
            model_output = self.action_head(
                hidden_states=sa_embs,
                encoder_hidden_states=vision_embeds,
                encoder_attention_mask=None,  # TODO: what should we put here?
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output)
            v_t = pred[:, -self.action_horizon:]
            x_t = self.flow_matching_scheduler.step(
                model_output=v_t,
                timestep=t_cont,  # useless
                sample=x_t,
            ).prev_sample
        return x_t


class DiffPoDiTFlagPolicy(PreTrainedPolicy):
    """
    Diffusion Policy using a U-Net model and flow matching modeling.
    Observation encoders created with timm.
    """

    config_class = DiffPoDiTFlagConfig
    name = "diffpo_dit_flag"

    def __init__(
        self,
        config: DiffPoDiTFlagConfig,
        dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        # logging.info(f"DiffPoUnetPolicy shape_meta: {shape_meta}")
        self.diffpo_model = DiffPoDiTFlagModel(
            shape_meta={**config.input_features, **config.output_features},
            config=config,
        )

        # Initialize the normalizer.
        self.normalizer = LinearNormalizer()

        # logging.info(
        #     "Input features to policy: {}".format(
        #         ", ".join(config.input_features.keys())
        #     )
        # )
        # logging.info(
        #     "Output features from policy: {}".format(
        #         ", ".join(config.output_features.keys())
        #     )
        # )
        obs_encoder_params = sum(p.numel() for p in self.diffpo_model.obs_encoder.parameters())
        dit_params = sum(p.numel() for p in self.diffpo_model.action_head.parameters())
        logging.info(f"Total parameters: {obs_encoder_params + dit_params}")
        logging.info(f"Obs encoder parameters: {obs_encoder_params}")
        logging.info(f"ActionDiT action head parameters: {dit_params}")

    def get_optim_params(self):
        """
        This long code is just for excluding the bias and layernorm parameters.
        and also for optionally using different learning rate for pretrained vision encoder.
        """
        decay_parameters = get_parameter_names(
            model=self.diffpo_model,
            forbidden_layer_types=ALL_LAYERNORM_LAYERS
        )
        decay_parameters = [
            name for name in decay_parameters
            if "bias" not in name
        ]
        # # Simplest version
        # optimizer_grouped_parameters = [
        #     {
        #         "params": [
        #             p for n, p in self.diffpo_model.named_parameters()
        #             if n not in decay_parameters and p.requires_grad
        #         ],
        #         "weight_decay": 0.0,
        #     },
        #     {
        #         "params": [
        #             p for n, p in self.diffpo_model.named_parameters()
        #             if n in decay_parameters and p.requires_grad
        #         ],
        #         "weight_decay": self.config.optimizer_weight_decay,
        #     }
        # ]

        optim_no_decay_group = {
            "params": [
                p for n, p in self.diffpo_model.named_parameters()
                if "obs_encoder" not in n and n not in decay_parameters and p.requires_grad
            ],
            "weight_decay": 0.0,
        }
        optim_decay_group = {
            "params": [
                p for n, p in self.diffpo_model.named_parameters()
                if "obs_encoder" not in n and n in decay_parameters and p.requires_grad
            ],
            "weight_decay": self.config.optimizer_weight_decay,
        }

        if self.config.optimizer_vision_lr is not None:
            # Use different learning rate for pretrained part of vision tower parameters.
            vision_tower_decay_params = [
                p for n, p in self.diffpo_model.named_parameters()
                if p.requires_grad and "obs_encoder" in n and "key_model_map" in n and n in decay_parameters
            ]
            vision_tower_no_decay_params = [
                p for n, p in self.diffpo_model.named_parameters()
                if p.requires_grad and "obs_encoder" in n and "key_model_map" in n and n not in decay_parameters
            ]
            other_vision_decay_params = [
                p for n, p in self.diffpo_model.named_parameters()
                if p.requires_grad and "obs_encoder" in n and "key_model_map" not in n and n in decay_parameters
            ]
            other_vision_no_decay_params = [
                p for n, p in self.diffpo_model.named_parameters()
                if p.requires_grad and "obs_encoder" in n and "key_model_map" not in n and n not in decay_parameters
            ]

            # Additional non-pretrained vision tower parameters.
            optim_no_decay_group["params"].extend(other_vision_no_decay_params)
            optim_decay_group["params"].extend(other_vision_decay_params)

            # Pretrained vision tower parameters.
            optimizer_grouped_parameters = [
                optim_no_decay_group,
                optim_decay_group,
                {
                    "params": vision_tower_decay_params,
                    "weight_decay": self.config.optimizer_vision_weight_decay,
                    "lr": self.config.optimizer_vision_lr,
                },
                {
                    "params": vision_tower_no_decay_params,
                    "weight_decay": 0.0,
                    "lr": self.config.optimizer_vision_lr,
                },
            ]
        else:
            # Use uniform learning rate for all parameters.
            optim_no_decay_group["params"].extend([
                p for n, p in self.diffpo_model.named_parameters()
                if "obs_encoder" in n and p.requires_grad and n not in decay_parameters
            ])
            optim_decay_group["params"].extend([
                p for n, p in self.diffpo_model.named_parameters()
                if "obs_encoder" in n and p.requires_grad and n in decay_parameters
            ])
            optimizer_grouped_parameters = [
                optim_no_decay_group,
                optim_decay_group,
            ]

        return optimizer_grouped_parameters

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, None]:
        """
        Run the batch through the model and compute the loss for training.
        """
        batch = self.normalizer.normalize(batch)
        loss = self.diffpo_model.compute_loss(batch)
        # no output_dict so returning None
        return loss, None

    # We have different design from lerobot's implementation.
    # Here select action is only responsible for poping action from buffer and triggers
    # prediction if queue is emptied.
    @torch.no_grad
    def predict_action(self, batch: dict[str, torch.Tensor]) -> ActionPredictionOutput:
        """
        For inference - prediction action from observation.
        """
        # print(f"Predict action batch before normalization: {batch[ACTION]}")
        batch = self.normalizer.normalize(batch)
        # print(f"Predict action batch after normalization: {batch[ACTION]}")
        naction = self.diffpo_model.predict_action(batch)
        action = self.normalizer[ACTION].unnormalize(naction)
        return ActionPredictionOutput(
            action=action,
        )

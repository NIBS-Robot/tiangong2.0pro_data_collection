"""
Author: Si-Yuan Huang
Date: 2025-01-23 18:05:27
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2026-01-22 16:53:57
FilePath: /policy_learning/src/policy_learning/policy/diffpo_value/vit_dit_value_policy.py
Description:
1. Flow matching Diffusion policy with ActionDiT as action head.
"""

import torch
import logging
import packaging
import safetensors
import safetensors.torch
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
from robot_common.action_structs import ActionPredictionMixtureOutput
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.diffpo_value.vit_dit_value_config import DiffPoDiTValueConfig
from policy_learning.policy.diffpo_value.timm_obs_encoder import (
    TimmObsEncoder,
)
from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import (
    ActionDiT,
)
from policy_learning.policy.modules.observation_encoders.state_action_encoders import (
    ActionEncoder,
    SingleEmbodimentMLP,
)


class DiffPoDiTValueModel(nn.Module):
    def __init__(self, shape_meta: Dict[str, Any], config: DiffPoDiTValueConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size  # hidden size of the linear encoders.
        self.input_embedding_dim = (
            config.input_embedding_dim
        )  # Must be attention_head_dim * num_attention_heads.
        self.action_horizon = config.chunk_size
        self.num_timestep_buckets = config.num_timestep_buckets
        self.action_dim = config.action_dim
        # Task status adds 1 dimension to action
        self.action_with_status_dim = config.action_dim + 1

        self.use_state_encoder = len(config.state_features) > 0
        if config.max_state_dim is not None:
            self.max_state_dim = config.max_state_dim
        else:
            if self.use_state_encoder:
                assert (
                    OBS_STATE_PREFIX in config.input_features
                ), "Only takes one `observation_state` input."
                self.max_state_dim = config.input_features[OBS_STATE_PREFIX]["shape"][
                    -1
                ]
            else:
                self.max_state_dim = 0

        # State Encoder
        # If there is not state key in the input features, downgrade to visual-only model.
        if self.use_state_encoder:
            self.state_encoder = SingleEmbodimentMLP(
                input_dim=self.max_state_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.input_embedding_dim,
            )

        # Action Encoder - Decoder (includes task status dimension)
        self.action_encoder = ActionEncoder(
            action_dim=self.action_with_status_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = SingleEmbodimentMLP(
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_with_status_dim,
        )

        # Ensures the output emb dim match the model's needs.
        self.config.obs_encoder.n_emb = self.input_embedding_dim
        self.config.obs_encoder.frozen = not config.tune_vision_encoder
        self.obs_encoder = TimmObsEncoder(
            shape_meta=shape_meta,
            n_obs_steps=config.n_obs_steps,
            **asdict(self.config.obs_encoder),
        )
        self.action_head = ActionDiT(**asdict(config.action_head))

        self.flow_matching_scheduler = config.noise_scheduler.build()
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(
                config.max_seq_len, self.input_embedding_dim
            )
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        if config.add_vision_pos_embed:
            self.vision_position_embedding = nn.Embedding(
                config.max_vision_seq_len, self.input_embedding_dim
            )
            nn.init.normal_(self.vision_position_embedding.weight, mean=0.0, std=0.02)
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

    def _prepare_vision_embeds(self, nobs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        If n_obs_steps is 1, the vision embeds from TimmObsEncoder will be [B, num_input_embeds],
        which should be converted to [B, 1, num_input_embeds].
        """
        vision_embeds = self.obs_encoder(nobs)
        # [B, seq_len, num_input_embeds] or [B, num_input_embeds]
        if len(vision_embeds.shape) == 2:
            vision_embeds = vision_embeds.unsqueeze(1)
            # convert to (B, 1, num_input_embeds)
        if self.config.add_vision_pos_embed:
            pos_ids = torch.arange(
                vision_embeds.shape[1], dtype=torch.long, device=vision_embeds.device
            )  # (seq_len, )
            pos_embs = self.vision_position_embedding(pos_ids).unsqueeze(0)
            # (1, seq_len, num_input_embeds)
            vision_embeds = vision_embeds + pos_embs
        return vision_embeds

    def prepare_target_task_status(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Prepare the target task status"""
        if self.config.value_mode == "progress":
            target_task_status = batch.get("skill_progress")
            # Of shape (B, 1) or (B, chunk_size).
            if self.config.supervised_value_steps == "current":
                target_task_status = target_task_status[:, [self.config.n_obs_steps - 1]]
            elif self.config.supervised_value_steps == "all":
                raise NotImplementedError(f"Supervised value steps: {self.config.supervised_value_steps}")
            else:
                raise ValueError(f"Invalid supervised value steps: {self.config.supervised_value_steps}")
            # NOTE: Manually scale the task status to [-1, 1] for the loss.
            target_task_status = 2.0 * target_task_status - 1.0
        elif self.config.value_mode == "stage":
            raise NotImplementedError(f"Stage mode not supported yet.")
        else:
            raise ValueError(f"Invalid value mode: {self.config.value_mode}")
        return target_task_status

    def prepare_task_status_and_actions(self, actions: torch.Tensor, task_status: torch.Tensor) -> torch.Tensor:
        """
        Concatenate action and task status along the last dimension.
        
        Args:
            actions: The actions tensor (batch_size, num_steps, action_dim)
            task_status: The task status (batch_size, 1)

        Returns:
            The concatenated task_status_and_actions (batch_size, num_steps, action_dim + 1)
        """
        B, N, _ = actions.shape
        
        # Task status is a single value (B, 1), expand to sequence
        if task_status.shape[1] == 1:
            task_status_sequence = task_status.unsqueeze(-1).repeat(1, N, 1)  # (B, N, 1)
        else:
            raise NotImplementedError(f"Task status sequence shape: {task_status.shape}")
        
        task_status_and_actions = torch.cat([actions, task_status_sequence], dim=-1)  # (B, N, action_dim + 1)
        return task_status_and_actions

    def compute_loss(
        self,
        nbatch: Dict[str, torch.Tensor],  # TODO: Use BatchFeature
        ntarget_task_status: torch.Tensor,
    ) -> torch.Tensor:
        """

        Input:
            nbatch: Dict[str, torch.Tensor]: Normalized batch with action key.
            ntarget_task_status: Normalized target task status
        Output:
            loss: torch.Tensor
            None
        """
        self.set_frozen_modules_to_eval_mode()
        device = next(self.parameters()).device
        nactions = nbatch.pop(ACTION)
        nobs = nbatch

        B = nactions.shape[0]
        vision_embeds = self._prepare_vision_embeds(nobs)

        # Combine actions with task status
        x_1 = self.prepare_task_status_and_actions(nactions, ntarget_task_status)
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
            timesteps=timesteps,
        )
        u_t = self.flow_matching_scheduler.get_target(
            original_samples=x_1,
            noise=noise,  # The target is the unperturbed noise.
        )

        t_discretized = (timesteps * self.num_timestep_buckets).long()
        action_features = self.action_encoder(x_t, t_discretized)

        if self.config.add_pos_embed:
            # TODO: why only added to action features?
            pos_ids = torch.arange(
                action_features.shape[1], dtype=torch.long, device=device
            )
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        if self.use_state_encoder:
            state_features = self.state_encoder(nobs[OBS_STATE_PREFIX])
            sa_embs = torch.cat(
                (state_features, action_features), dim=1
            )  # (B, 1 + action_horizon, num_input_embeds)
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
        v_t = model_pred[:, -x_1.shape[1] :]

        action_is_pad = nobs.get("action_is_pad", None)  # (B, action_horizon)
        if action_is_pad is not None:
            in_episode_bound = (~action_is_pad).unsqueeze(-1)  # (B, action_horizon, 1)
            loss = (
                F.mse_loss(u_t, v_t, reduction="none") * in_episode_bound
            )  # (B, action_horizon, action_dim + 1)
            in_episode_bound = in_episode_bound.expand_as(
                loss
            )  # (B, action_horizon, action_dim + 1)
            loss = loss.sum() / in_episode_bound.sum()
        else:
            loss = F.mse_loss(u_t, v_t)
        return loss

    @torch.no_grad()
    def predict_action(
        self,
        nobs: Dict[str, torch.Tensor],  # TODO: Use BatchFeature
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict action and task status.
        
        Returns:
            actions: (B, action_horizon, action_dim)
            task_status: (B, 1)
        """
        vision_embeds = self._prepare_vision_embeds(nobs)

        if self.use_state_encoder:
            state_features = self.state_encoder(nobs[OBS_STATE_PREFIX])
        else:
            state_features = None

        B = vision_embeds.shape[0]
        device = vision_embeds.device
        noise = torch.randn(
            size=(B, self.action_horizon, self.action_with_status_dim),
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
                pos_ids = torch.arange(
                    action_features.shape[1], dtype=torch.long, device=device
                )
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
            v_t = pred[:, -self.action_horizon :]
            x_t = self.flow_matching_scheduler.step(
                model_output=v_t,
                timestep=t_cont,  # useless
                sample=x_t,
            ).prev_sample
        
        # Split actions and task status
        actions = x_t[..., :self.action_dim]
        task_status_normalized = x_t[:, self.config.n_obs_steps - 1, [self.action_dim]]  # (B, 1)
        
        return actions, task_status_normalized


class DiffPoDiTValuePolicy(PreTrainedPolicy):
    """
    Diffusion Policy using ActionDiT with flow matching and task progress prediction.
    Observation encoders created with timm.
    """

    config_class = DiffPoDiTValueConfig
    name = "diffpo_dit:value"

    def __init__(
        self,
        config: DiffPoDiTValueConfig,
        dataset_stats: Dict[str, Dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        # logging.info(f"DiffPoUnetPolicy shape_meta: {shape_meta}")
        self.model = DiffPoDiTValueModel(
            shape_meta={**config.input_features, **config.output_features},
            config=config,
        )  # TODO: Change this to `model` in the future.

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
        obs_encoder_params = sum(p.numel() for p in self.model.obs_encoder.parameters())
        dit_params = sum(p.numel() for p in self.model.action_head.parameters())
        logging.info(f"Total parameters: {obs_encoder_params + dit_params}")
        logging.info(f"Obs encoder parameters: {obs_encoder_params}")
        logging.info(f"ActionDiT action head parameters: {dit_params}")

    @classmethod
    def _load_as_safetensor(
        cls, model, model_file: str, map_location: str, strict: bool
    ):
        if packaging.version.parse(safetensors.__version__) >= packaging.version.parse(
            "0.6.0"
        ):
            # TODO: resolve the issue of loading the normalizer with safetensors version 0.6.0
            raise NotImplementedError("Safetensors version 0.6.0 is not supported yet.")
        state_dict = safetensors.torch.load_file(model_file)
        # model_state_dict = model.state_dict()
        # to_removes = _remove_duplicate_names(model_state_dict, preferred_names=state_dict.keys())
        state_dict_keys = list(state_dict.keys())
        for key in state_dict_keys:
            if key.startswith("diffpo_model."):
                param = state_dict.pop(key)
                remapped_key = key.replace("diffpo_model.", "model.")
                print(f"Remapped key {key} -> {remapped_key}")
                state_dict[remapped_key] = param

        model.load_state_dict(state_dict, strict=False)
        # print(f"Missing keys: {missing}")
        # print(f"Unexpected keys: {unexpected}")
        return model

    def get_optim_params(self):
        """
        This long code is just for excluding the bias and layernorm parameters.
        and also for optionally using different learning rate for pretrained vision encoder.
        """
        decay_parameters = get_parameter_names(
            model=self.model, forbidden_layer_types=ALL_LAYERNORM_LAYERS
        )
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        # # Simplest version
        # optimizer_grouped_parameters = [
        #     {
        #         "params": [
        #             p for n, p in self.model.named_parameters()
        #             if n not in decay_parameters and p.requires_grad
        #         ],
        #         "weight_decay": 0.0,
        #     },
        #     {
        #         "params": [
        #             p for n, p in self.model.named_parameters()
        #             if n in decay_parameters and p.requires_grad
        #         ],
        #         "weight_decay": self.config.optimizer_weight_decay,
        #     }
        # ]

        optim_no_decay_group = {
            "params": [
                p
                for n, p in self.model.named_parameters()
                if "obs_encoder" not in n
                and n not in decay_parameters
                and p.requires_grad
            ],
            "weight_decay": 0.0,
        }
        optim_decay_group = {
            "params": [
                p
                for n, p in self.model.named_parameters()
                if "obs_encoder" not in n and n in decay_parameters and p.requires_grad
            ],
            "weight_decay": self.config.optimizer_weight_decay,
        }

        if self.config.optimizer_vision_lr is not None:
            # Use different learning rate for pretrained part of vision tower parameters.
            vision_tower_decay_params = [
                p
                for n, p in self.model.named_parameters()
                if p.requires_grad
                and "obs_encoder" in n
                and "key_model_map" in n
                and n in decay_parameters
            ]
            vision_tower_no_decay_params = [
                p
                for n, p in self.model.named_parameters()
                if p.requires_grad
                and "obs_encoder" in n
                and "key_model_map" in n
                and n not in decay_parameters
            ]
            other_vision_decay_params = [
                p
                for n, p in self.model.named_parameters()
                if p.requires_grad
                and "obs_encoder" in n
                and "key_model_map" not in n
                and n in decay_parameters
            ]
            other_vision_no_decay_params = [
                p
                for n, p in self.model.named_parameters()
                if p.requires_grad
                and "obs_encoder" in n
                and "key_model_map" not in n
                and n not in decay_parameters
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
            optim_no_decay_group["params"].extend(
                [
                    p
                    for n, p in self.model.named_parameters()
                    if "obs_encoder" in n
                    and p.requires_grad
                    and n not in decay_parameters
                ]
            )
            optim_decay_group["params"].extend(
                [
                    p
                    for n, p in self.model.named_parameters()
                    if "obs_encoder" in n and p.requires_grad and n in decay_parameters
                ]
            )
            optimizer_grouped_parameters = [
                optim_no_decay_group,
                optim_decay_group,
            ]

        return optimizer_grouped_parameters

    def prepare_target_task_status(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Prepare the target task status"""
        if self.config.value_mode == "progress":
            target_task_status = batch.get("skill_progress")
            # Of shape (B, 1) or (B, chunk_size).
            if self.config.supervised_value_steps == "current":
                target_task_status = target_task_status[:, [self.config.n_obs_steps - 1]]
            elif self.config.supervised_value_steps == "all":
                raise NotImplementedError(f"Supervised value steps: {self.config.supervised_value_steps}")
            else:
                raise ValueError(f"Invalid supervised value steps: {self.config.supervised_value_steps}")
            # NOTE: Manually scale the task status to [-1, 1] for the loss.
            target_task_status = 2.0 * target_task_status - 1.0
        elif self.config.value_mode == "stage":
            raise NotImplementedError(f"Stage mode not supported yet.")
        else:
            raise ValueError(f"Invalid value mode: {self.config.value_mode}")
        return target_task_status

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        metadata: Dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, None]:
        """
        Run the batch through the model and compute the loss for training.
        """
        # Prepare target task status before normalization
        ntarget_task_status = self.prepare_target_task_status(batch)
        
        batch = self.normalizer.normalize(batch, metadata)
        # for key, value in batch.items():
        #     if isinstance(value, torch.Tensor):
        #         if key == ACTION:
        #             for step in range(value.shape[1]):
        #                 logging.info(f"@====>Translation at step {step}: min: {value[:, step, :3].min()}, max: {value[:, step, :3].max()}")
        #                 logging.info(f"@====>Rotation at step {step}: min: {value[:, step, 3:9].min()}, max: {value[:, step, 3:9].max()}")
        #                 logging.info(f"@====>Gripper at step {step}: min: {value[:, step, 9:10].min()}, max: {value[:, step, 9:10].max()}")
        #         else:
        #             logging.info(f"@====>{key}: min: {value.min()}, max: {value.max()}")
        loss = self.model.compute_loss(batch, ntarget_task_status)
        # no output_dict so returning None
        return loss, None

    # We have different design from lerobot's implementation.
    # Here select action is only responsible for poping action from buffer and triggers
    # prediction if queue is emptied.
    @torch.no_grad
    def predict_action(
        self,
        batch: Dict[str, torch.Tensor],
        metadata: Dict[str, torch.Tensor] | None = None,
    ) -> ActionPredictionMixtureOutput:
        """
        For inference - prediction action and task status from observation.
        """
        # print(f"Predict action batch before normalization: {batch[ACTION]}")
        batch = self.normalizer.normalize(batch)
        # print(f"Predict action batch after normalization: {batch[ACTION]}")
        naction, n_task_status = self.model.predict_action(batch)
        action = self.normalizer[ACTION].unnormalize(naction)
        
        # Convert task status from [-1, 1] to [0, 1]
        task_status = torch.clamp((n_task_status + 1.0) / 2.0, min=0.0, max=1.0)  # (B, 1)
        
        # Determine the key for task status prediction based on value_mode
        task_status_pred_key = (
            "skill_progress"
            if self.config.value_mode == "progress"
            else "skill_stage_next_chunk"
        )
        
        logging.info(f"Predicted task status: {task_status.shape}, {task_status}")
        logging.info(f"Predicted action shape: {action.shape}")
        
        return ActionPredictionMixtureOutput(
            action=action,
            rep=self.config.action_feature[ACTION].rep,
            rep_kwargs=self.config.action_feature[ACTION].rep_kwargs,
            output_mixture={
                task_status_pred_key: task_status,
            },
        )

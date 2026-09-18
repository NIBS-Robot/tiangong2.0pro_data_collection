"""
Author: Si-Yuan Huang
Date: 2025-01-23 18:05:27
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 18:18:51
FilePath: /code/policy_learning_pipline/robot_learning/policy/diffusion/diffpo_unet_policy.py
Description:
1. ViT + language tokens + DiT policy.


Train args:

CUDA_VISIBLE_DEVICES=3 python robot_learning/script/train_ema.py \
--steps 160000 \
--dataset.video_backend decord \
--ema.use_ema true \
--dataset.root policy_learning_pipline/data/xarm_dual/poursweep_1250 \
--dataset.load_additional_info true \
--dataset.load_prompt_keys true \
--dataloader.collate_fn prompts_as_list \
--policy.type diffpo_dit \
--policy.use_relative_action true \
--robot_setup.type xarm_dual \
--wandb.project vit_dit \
--job_name lang_test \
--dataloader.batch_size 32 \
--dataloader.num_workers 20
"""

import torch
import torch.nn as nn
from dataclasses import asdict
import logging
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from robot_common.constants import ACTION
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
# from policy_learning.policy.diffpo.diffpo_config import DiffPoDiTConfig
from policy_learning.policy.diffpo.dit_policy_config import VitLanguageDiTConfig
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder import TimmObsEncoder
from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import ActionDiT
from policy_learning.policy.modules.observation_encoders.state_action_encoders import (
    ActionEncoder,
    SingleEmbodimentMLP,
)
from robot_common.constants import OBS_STATE_PREFIX
from torch.nn import functional as F
from typing import Dict, Any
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


def get_1d_sincos_pos_embed_from_grid(
    embed_dim: int,
    pos: torch.Tensor,
    dtype: torch.dtype
) -> torch.Tensor:
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=dtype)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    # if not isinstance(pos, np.ndarray):
    #     pos = np.array(pos, dtype=np.float64)
    pos = pos.reshape(-1)  # (M,)
    out = torch.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = torch.sin(out)  # (M, D/2)
    emb_cos = torch.cos(out)  # (M, D/2)

    emb = torch.cat([emb_sin, emb_cos], dim=1)  # (max_length, hidden_size)
    return emb.to(dtype=dtype)


class ViTLanguageDiTModel(nn.Module):
    def __init__(
        self,
        shape_meta: Dict[str, Any],
        config: VitLanguageDiTConfig
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size  # hidden size of the linear encoders.
        self.input_embedding_dim = config.input_embedding_dim  # Must be attention_head_dim * num_attention_heads.
        self.action_horizon = config.chunk_size
        self.num_timestep_buckets = config.num_timestep_buckets
        self.action_dim = config.action_dim

        if config.max_state_dim is not None:
            self.max_state_dim = config.max_state_dim
        else:
            assert OBS_STATE_PREFIX in config.input_features, \
                "Only takes one `observation_state` input."
            self.max_state_dim = config.input_features[OBS_STATE_PREFIX]["shape"][-1]

        # State Encoder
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
        self.language_model = self.config.language_encoder.build()
        self.action_head = ActionDiT(
            **asdict(config.action_head)
        )

        self.flow_matching_scheduler = config.noise_scheduler.build()
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        if config.add_vision_lang_pos_embed:
            # self.lang_pos_embed = nn.Embedding(config.lang_pos_embed_max_length, self.input_embedding_dim)
            # nn.init.normal_(self.lang_pos_embed.weight, mean=0.0, std=0.02)
            # image_pos_embed_max_length = max(config.image_pos_embed_max_length, self.obs_encoder.feature_dim[-2])
            # logging.info(f"Image pos embed max length: {image_pos_embed_max_length}")
            # self.image_pos_embed = nn.Embedding(image_pos_embed_max_length, self.input_embedding_dim)
            # nn.init.normal_(self.image_pos_embed.weight, mean=0.0, std=0.02)
            lang_pos_embed = get_1d_sincos_pos_embed_from_grid(
                self.input_embedding_dim,
                torch.arange(config.lang_pos_embed_max_length),
                dtype=torch.float32
            ).unsqueeze(0)  # (1, max_lang_length, hidden_size)
            image_pos_embed_max_length = max(config.image_pos_embed_max_length, self.obs_encoder.feature_dim[-2])
            image_pos_embed = get_1d_sincos_pos_embed_from_grid(
                self.input_embedding_dim,
                torch.arange(image_pos_embed_max_length),
                dtype=torch.float32
            ).unsqueeze(0)  # (1, max_image_length, hidden_size)
            self.lang_pos_embed = nn.Parameter(lang_pos_embed)
            self.image_pos_embed = nn.Parameter(image_pos_embed)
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
        # for p in self.parameters():
        #     # if name.startswith("obs_encoder"):
        #     #     # Obs encoder is handled in the TimmObsEncoder.
        #     #     # logging.info(f"Obs encoder trainable parameter: {name}")
        #     #     continue
        #     p.requires_grad = True
        if not tune_projector:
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

        # TODO: delete this, just for debugging.
        logging.info("Language model trainable parameters:")
        for n, p in self.language_model.named_parameters():
            if p.requires_grad:
                logging.info(f"Language model trainable parameter: {n}")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.action_head.eval()
            if not self.config.tune_vision_encoder:
                self.obs_encoder.key_model_map.eval()
            if not self.config.tune_llm:
                self.language_model.model.eval()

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
        #  prepare attention mask
        B, seq_len, _ = vision_embeds.shape
        attention_mask = torch.ones(
            B, seq_len, device=vision_embeds.device, dtype=torch.bool
        )
        return vision_embeds, attention_mask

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
        vision_embeds, vision_attn_mask = self._prepare_vision_embeds(nobs)  # (B, seq_len, hidden_size), (B, seq_len)
        language_embeds, language_attn_mask = self.language_model(nobs)  # (B, seq_len, hidden_size), (B, seq_len)

        if self.config.add_vision_lang_pos_embed:
            vision_pos_embed = self.image_pos_embed[:, :vision_embeds.shape[1], :]
            language_pos_embed = self.lang_pos_embed[:, :language_embeds.shape[1], :]

            vision_embeds = vision_embeds + vision_pos_embed
            language_embeds = language_embeds + language_pos_embed

        if not self.config.interleave_inject_language:
            # concat vision and language embeds
            input_embeds = torch.cat((vision_embeds, language_embeds), dim=1)  # (B, seq_len + seq_len, hidden_size)
            input_attn_mask = torch.cat((vision_attn_mask, language_attn_mask), dim=1)  # (B, seq_len + seq_len)

        # print("vision_embeds.shape", vision_embeds.shape, "language_embeds.shape", language_embeds.shape)
        # print("input_attn_mask", input_attn_mask)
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

        state_features = self.state_encoder(nobs[OBS_STATE_PREFIX])
        sa_embs = torch.cat((state_features, action_features), dim=1)  # (B, action_horizon + 1, num_input_embeds)

        # vl_embs = vl_embeds
        # vl_attn_mask = backbone_output.backbone_attention_mask
        if not self.config.interleave_inject_language:
            model_output = self.action_head(
                hidden_states=sa_embs,
                encoder_hidden_states=input_embeds,
                encoder_attention_mask=input_attn_mask,  # TODO: no mask for now.
                # encoder_attention_mask=None,  # TODO: what should we put here?
                timestep=t_discretized,
            )
        else:
            model_output = self.action_head(
                hidden_states=sa_embs,
                encoder_hidden_states=vision_embeds,
                encoder_attention_mask=vision_attn_mask,  # TODO: no mask for now.
                # encoder_attention_mask=None,  # TODO: what should we put here?
                timestep=t_discretized,
                interleave_injected_hidden_states=language_embeds,
                interleave_injected_attention_mask=language_attn_mask,
            )
        model_pred = self.action_decoder(model_output)
        v_t = model_pred[:, -nactions.shape[1]:]

        action_is_pad = nobs["action_is_pad"]  # (B, action_horizon)
        in_episode_bound = (~action_is_pad).unsqueeze(-1)  # (B, action_horizon, 1)
        loss = F.mse_loss(u_t, v_t, reduction="none") * in_episode_bound  # (B, action_horizon, action_dim)
        in_episode_bound = in_episode_bound.expand_as(loss)  # (B, action_horizon, action_dim)
        loss = loss.sum() / in_episode_bound.sum()
        return loss

    @torch.no_grad()
    def predict_action(
        self,
        nobs: dict[str, torch.Tensor]  # TODO: Use BatchFeature
    ) -> torch.Tensor:
        vision_embeds, vision_attn_mask = self._prepare_vision_embeds(nobs)
        language_embeds, language_attn_mask = self.language_model(nobs)  # (B, seq_len, hidden_size), (B, seq_len)

        device = vision_embeds.device

        if self.config.add_vision_lang_pos_embed:
            vision_pos_embed = self.image_pos_embed[:, :vision_embeds.shape[1], :]
            language_pos_embed = self.lang_pos_embed[:, :language_embeds.shape[1], :]

            vision_embeds = vision_embeds + vision_pos_embed
            language_embeds = language_embeds + language_pos_embed

        if not self.config.interleave_inject_language:
            input_embeds = torch.cat((vision_embeds, language_embeds), dim=1)  # (B, seq_len + seq_len, hidden_size)
            input_attn_mask = torch.cat((vision_attn_mask, language_attn_mask), dim=1)  # (B, seq_len + seq_len)
        state_features = self.state_encoder(nobs[OBS_STATE_PREFIX])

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
            sa_embs = torch.cat((state_features, action_features), dim=1)
            if not self.config.interleave_inject_language:
                model_output = self.action_head(
                    hidden_states=sa_embs,
                    encoder_hidden_states=input_embeds,
                    encoder_attention_mask=input_attn_mask,  # TODO: no mask for now.
                    # encoder_attention_mask=None,
                    timestep=timesteps_tensor,
                )
            else:
                model_output = self.action_head(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vision_embeds,
                    encoder_attention_mask=vision_attn_mask,  # TODO: no mask for now.
                    timestep=timesteps_tensor,
                    interleave_injected_hidden_states=language_embeds,
                    interleave_injected_attention_mask=language_attn_mask,  # TODO: no mask for now.
                )
            pred = self.action_decoder(model_output)
            v_t = pred[:, -self.action_horizon:]
            x_t = self.flow_matching_scheduler.step(
                model_output=v_t,
                timestep=t_cont,  # useless
                sample=x_t,
            ).prev_sample
        return x_t


class ViTLanguageDiTPolicy(PreTrainedPolicy):
    """
    Diffusion Policy using a U-Net model and flow matching modeling.
    Observation encoders created with timm.
    """

    config_class = VitLanguageDiTConfig
    name = "vit_lang_dit"

    def __init__(
        self,
        config: VitLanguageDiTConfig,
        dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        # logging.info(f"DiffPoUnetPolicy shape_meta: {shape_meta}")
        self.diffpo_model = ViTLanguageDiTModel(
            shape_meta={**config.input_features, **config.output_features},
            config=config,
        )

        # Initialize the normalizer.
        self.normalizer = LinearNormalizer()

        obs_encoder_params = sum(p.numel() for p in self.diffpo_model.obs_encoder.parameters())
        lang_model_params = sum(p.numel() for p in self.diffpo_model.language_model.parameters())
        dit_params = sum(p.numel() for p in self.diffpo_model.action_head.parameters())
        logging.info(f"Total parameters: {obs_encoder_params + lang_model_params + dit_params}")
        logging.info(f"Obs encoder parameters: {obs_encoder_params}")
        logging.info(f"Language model parameters: {lang_model_params}")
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
    def predict_action(
        self,
        batch: dict[str, torch.Tensor]
    ) -> ActionPredictionOutput:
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

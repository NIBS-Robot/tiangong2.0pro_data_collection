# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field, asdict

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import (
    ActionDiT,
    ActionDiTConfig,
)
from policy_learning.policy.modules.action_head.diffusion.scheduler.configs import (
    SchedulerConfig,
    FmBetaSchedulerConfig,
)
import logging


def swish(x):
    return x * torch.sigmoid(x)


class SinusoidalPositionalEncoding(nn.Module):
    """
    Produces a sinusoidal encoding of shape (B, T, w)
    given timesteps of shape (B, T).
    """

    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps):
        # timesteps: shape (B, T)
        # We'll compute sin/cos frequencies across dim T
        timesteps = timesteps.float()  # ensure float

        B, T = timesteps.shape
        device = timesteps.device

        half_dim = self.embedding_dim // 2
        # typical log space frequencies for sinusoidal encoding
        exponent = -torch.arange(half_dim, dtype=torch.float, device=device) * (
            torch.log(torch.tensor(10000.0)) / half_dim
        )
        # Expand timesteps to (B, T, 1) then multiply
        freqs = timesteps.unsqueeze(-1) * exponent.exp()  # (B, T, half_dim)

        sin = torch.sin(freqs)
        cos = torch.cos(freqs)
        enc = torch.cat([sin, cos], dim=-1)  # (B, T, w)

        return enc


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


# @dataclass
# class FlowmatchingActionHeadConfig(PretrainedConfig):
#     add_pos_embed: bool = True
#     model_dtype: str = "float32"
#     noise_scheduler: SchedulerConfig = field(
#         default_factory=lambda: FmBetaSchedulerConfig(
#             alpha=1.5,
#             beta=1.0,
#             s=0.999,
#             num_inference_steps=10
#         )
#     )

#     diffusion_model_cfg: ActionDiTConfig = field(
#         default_factory=lambda: ActionDiTConfig(
#             attention_head_dim=48,
#             dropout=0.2,  # Is this too large a dropout?
#             final_dropout=True,
#             interleave_self_attention=True,
#             norm_type="ada_norm",
#             num_attention_heads=32,  # was 32
#             num_layers=16,
#             output_dim=1024,
#             positional_embeddings=None
#         )
#     )

#     input_embedding_dim: int = 1536
#     hidden_size: int = 1024
    
#     action_dim: int = field(default=None, metadata={"help": "Action dimension."})
#     action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
#     num_timestep_buckets: int = field(
#         default=1000, metadata={"help": "Number of timestep discretization buckets."}
#     )

#     max_seq_len: int = 1024
#     max_state_dim: int = field(default=64, metadata={"help": "Maximum state dimension."})
#     max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
#     tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
#     tune_diffusion_model: bool = field(
#         default=True, metadata={"help": "Whether to tune the diffusion model."}
#     )

#     def __init__(self, **kwargs):
#         super().__init__(**kwargs)
#         for key, value in kwargs.items():
#             setattr(self, key, value)
@dataclass
class ActionHeadConfig(PretrainedConfig):
    flow_macthing_cfg: SchedulerConfig = field(
        default_factory=lambda: FmBetaSchedulerConfig(
            alpha=1.5,
            beta=1.0,
            s=0.999,
            num_inference_steps=10,
        )
    )
    diffusion_model_cfg: ActionDiTConfig = field(
        default_factory=lambda: ActionDiTConfig(
            attention_head_dim=48,
            dropout=0.2,
            final_dropout=True,
            interleave_self_attention=True,
            norm_type="ada_norm",
            num_attention_heads=32,
            num_layers=16,
            output_dim=1024,
            positional_embeddings=None
        )
    )
    hidden_size: int = 1024
    add_pos_embed: bool = True
    input_perturb: float = 0.0
    num_timestep_buckets: int = 1000
    max_num_embodiments: int = 32
    max_state_dim: int = 64
    max_seq_len: int = 1024
    max_action_dim: int = 32

    tune_projector: bool = True
    tune_diffusion_model: bool = True
    compute_dtype: str = "float32"


class FlowmatchingActionHead(nn.Module):
    supports_gradient_checkpointing = True

    def __init__(
        self,
        max_action_dim: int,
        action_horizon: int,
        input_embedding_dim: int,
        hidden_size: int = 1024,
        add_pos_embed: bool = True,
        diffusion_model_cfg: ActionDiTConfig = ActionDiTConfig(),
        flow_macthing_cfg: FmBetaSchedulerConfig = FmBetaSchedulerConfig(),
        input_perturb: float = 0.0,
        num_timestep_buckets: int = 1000,
        max_num_embodiments: int = 32,
        max_state_dim: int = 64,
        max_seq_len: int = 1024,
        tune_projector: bool = True,
        tune_diffusion_model: bool = True,
        compute_dtype: str = "float32",
    ):
        super().__init__()
        assert max_action_dim is not None, "Action dimension must be provided."
        assert action_horizon is not None, "Action horizon must be provided."

        self.hidden_size = hidden_size
        self.input_embedding_dim = input_embedding_dim
        self.compute_dtype = compute_dtype

        self.model = ActionDiT(
            **asdict(diffusion_model_cfg)
        )
        self.action_dim = max_action_dim
        self.action_horizon = action_horizon

        self.state_encoder = CategorySpecificMLP(
            num_categories=max_num_embodiments,
            input_dim=max_state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=max_action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        self.add_pos_embed = add_pos_embed
        if add_pos_embed:
            self.position_embedding = nn.Embedding(max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.num_timestep_buckets = num_timestep_buckets
        self.flow_matching_scheduler = flow_macthing_cfg.build()
        self.input_perturb = input_perturb
        self.set_trainable_parameters(tune_projector, tune_diffusion_model)

    def set_trainable_parameters(self, tune_projector: bool, tune_diffusion_model: bool):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.add_pos_embed:
                self.position_embedding.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        logging.info(f"Tune action head projector: {self.tune_projector}")
        logging.info(f"Tune action head diffusion model: {self.tune_diffusion_model}")
        # Check if any parameters are still trainable. If not, logging.info a warning.
        if not tune_projector and not tune_diffusion_model:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    logging.info(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            logging.warning("Warning: No action head trainable parameters found.")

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
                if self.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

        # Get vision and language embeddings.
        vl_embeds: torch.Tensor = backbone_output.backbone_features
        device: torch.device = vl_embeds.device

        # Get embodiment ID.
        embodiment_id: int = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Embed noised action trajectory.
        nactions: torch.Tensor = action_input.action
        B = nactions.shape[0]

        x_1 = nactions
        noise = torch.randn(x_1.shape, device=x_1.device, dtype=x_1.dtype)
        if self.input_perturb > 0:
            noise_perturbed = noise + self.input_perturb * torch.randn(
                x_1.shape, device=x_1.device
            )
        else:
            noise_perturbed = noise

        timesteps = self.flow_matching_scheduler.sample_timesteps(
            bsz=B, device=device, dtype=nactions.dtype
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
        t_discretized = (timesteps * self.num_timestep_buckets).long()
        action_features: torch.Tensor = self.action_encoder(x_t, t_discretized, embodiment_id)

        # Maybe add position embedding.
        if self.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        sa_embs = torch.cat((state_features, action_features), dim=1)
        vl_embs = vl_embeds
        vl_attn_mask = backbone_output.backbone_attention_mask
        vl_attn_mask = vl_attn_mask.to(dtype=torch.bool)

        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=vl_attn_mask,
            timestep=t_discretized,
        )
        pred = self.action_decoder(model_output, embodiment_id)
        v_t = pred[:, -nactions.shape[1]:, :]

        # Slice out only the action portion of pred and target.
        action_mask: torch.Tensor = action_input.action_mask
        loss = F.mse_loss(v_t, u_t, reduction="none") * action_mask
        loss = loss.sum() / action_mask.sum()
        return loss

    @torch.no_grad()
    def predict_action(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        vl_attn_mask = backbone_output.backbone_attention_mask
        vl_attn_mask = vl_attn_mask.to(dtype=torch.bool)
        embodiment_id = action_input.embodiment_id
        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Set initial actions as the sampled noise.
        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device
        noise = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=vl_embeds.dtype,
            device=device,
        )
        num_steps = self.flow_matching_scheduler.num_inference_steps

        x_t = noise
        # Run denoising steps.
        for step in range(num_steps):
            t_cont = step / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_features = self.action_encoder(x_t, timesteps_tensor, embodiment_id)
            # Maybe add position embedding.
            if self.add_pos_embed:
                pos_ids = torch.arange(
                    action_features.shape[1],
                    dtype=torch.long,
                    device=device
                )
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs
            vl_embs = vl_embeds
            # Join vision, language, state and action embedding along sequence dimension.
            sa_embs = torch.cat((state_features, action_features), dim=1)
            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps_tensor,
                encoder_attention_mask=vl_attn_mask,
            )
            pred = self.action_decoder(model_output, embodiment_id)
            # Update actions using euler integration.
            v_t = pred[:, -self.action_horizon:, :]
            x_t = self.flow_matching_scheduler.step(
                model_output=v_t,
                timestep=t_cont,  # useless
                sample=x_t,
            ).prev_sample
        return x_t

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

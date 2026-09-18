"""
Author: Junhao Tu
Date: 2025-08-27
LastEditors: Junhao Tu junhao.tu@astrabot.com
LastEditTime: 2025-08-31 10:00:00
FilePath: /rndcode/projects/policy_learning/policy/modules/action_head/diffusion/dit/lbm_dit.py
Description: LBM Diffusion Transformer with adaLN conditioning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from policy_learning.policy.modules.module_config import ModuleConfig
from policy_learning.policy.modules.action_head.diffusion.scheduler import (
    SchedulerConfig,
    FlowMatchingBetaDistSchedulerConfig,
)
from policy_learning.policy.modules.observation_encoders.state_action_encoders import (
    SingleEmbodimentMLP,
    ActionEncoder,
)
from policy_learning.policy.modules.action_head.diffusion.dit.adaln_dit import (
    AdaLNDiT,
)
from robot_common.constants import ACTION


@ModuleConfig.register_subclass("lbm_action_head")
@dataclass
class LBMActionHeadConfig(ModuleConfig):
    """Configuration for LBM Action Head"""

    # Diffusion scheduler
    noise_scheduler: SchedulerConfig = FlowMatchingBetaDistSchedulerConfig()

    # LBM DiT configuration
    num_layers: int = 16
    hidden_size: int = 768
    num_attention_heads: int = 16
    dropout: float = 0.1
    final_dropout: bool = True
    max_timestep_buckets: int = 1000
    conditioning_dim: int | None = None  # Will be calculated from policy config

    # State and action dimensions
    max_state_dim: int = 34
    max_action_dim: int = 20
    max_chunk_size: int = 16

    def build(self, **kwargs) -> "LBMActionHead":
        if kwargs:
            self._update_config(**kwargs)

        # Ensure conditioning_dim is provided
        if self.conditioning_dim is None:
            raise ValueError(
                "conditioning_dim must be provided. This should be calculated "
                "from the policy config using calculate_conditioning_dim()."
            )

        return LBMActionHead(self)


class LBMActionHead(nn.Module):
    """LBM Action Head with state-action processing and DiT backbone"""

    def __init__(self, config: LBMActionHeadConfig):
        super().__init__()
        self.config = config

        # Action encoder-decoder
        self.action_encoder = ActionEncoder(
            action_dim=config.max_action_dim, hidden_size=config.hidden_size
        )

        self.action_decoder = SingleEmbodimentMLP(
            input_dim=config.hidden_size,
            hidden_dim=config.hidden_size,
            output_dim=config.max_action_dim,
        )

        # Position embedding for action features
        self.action_pos_emb = nn.Embedding(config.max_chunk_size, config.hidden_size)

        # LBM DiT
        self.dit = AdaLNDiT(
            conditioning_dim=config.conditioning_dim,
            num_layers=config.num_layers,
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            dropout=config.dropout,
            final_dropout=config.final_dropout,
            max_timestep_buckets=config.max_timestep_buckets,
        )

        # Flow matching scheduler
        self.flow_matching_scheduler = config.noise_scheduler.build()

        self.init_weights()

    def init_weights(self):
        """Initialize weights"""
        nn.init.normal_(self.action_pos_emb.weight, mean=0.0, std=0.02)

    def prepare_action(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare and pad actions"""
        action = batch.get(ACTION)
        # batch_size = action.shape[0]
        action_dim = action.shape[-1]

        assert action_dim <= self.config.max_action_dim, (
            f"Action dimension {action_dim} exceeds max {self.config.max_action_dim}"
        )

        # Pad action to max dimension
        if action_dim < self.config.max_action_dim:
            action = F.pad(
                action, (0, self.config.max_action_dim - action_dim), value=0.0
            )

        # Create mask for valid action dimensions
        action_mask = torch.zeros_like(action, dtype=torch.int64)
        action_mask[:, :, :action_dim] = 1

        return action, action_mask

    def forward(
        self, batch: dict[str, torch.Tensor], obs_conditioning: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """
        Forward pass for training

        Args:
            batch: Batch dictionary containing actions
            obs_conditioning: Observation conditioning of shape (B, conditioning_dim)

        Returns:
            loss: Training loss
            output_dict: Optional output dictionary
        """
        # Prepare inputs
        action, action_mask = self.prepare_action(batch)

        B = action.shape[0]

        # Flow matching setup
        x_1 = action
        noise = torch.randn_like(x_1)
        timesteps = self.flow_matching_scheduler.sample_timesteps(
            bsz=B, device=x_1.device, dtype=x_1.dtype
        )

        x_t = self.flow_matching_scheduler.add_noise(
            x_1=x_1, noise=noise, timesteps=timesteps
        )
        u_t = self.flow_matching_scheduler.get_target(x_1=x_1, noise=noise)

        # Discretize timesteps
        t_discretized = (timesteps * self.config.max_timestep_buckets).long()

        # Encode features
        action_features = self.action_encoder(
            x_t, t_discretized
        )  # (B, chunk_size, hidden_size)

        # Add positional embeddings to actions
        pos_ids = torch.arange(
            action_features.shape[1], dtype=torch.long, device=x_1.device
        )
        pos_embs = self.action_pos_emb(pos_ids).unsqueeze(0)
        action_features = action_features + pos_embs

        # Apply DiT
        output = self.dit(
            hidden_states=action_features,
            timestep=t_discretized,
            obs_conditioning=obs_conditioning,
        )

        # Decode actions
        action_output = output[:, -action.shape[1] :]  # Extract action part
        pred_actions = self.action_decoder(action_output)

        # Compute loss
        loss = F.mse_loss(pred_actions, u_t, reduction="none") * action_mask
        loss = loss.sum() / action_mask.sum()

        return loss, None

    def predict_action(
        self,
        obs_conditioning: torch.Tensor,
        chunk_size: int,
        action_dim: int,
    ) -> torch.Tensor:
        """
        Predict actions during inference

        Args:
            batch: Batch dictionary (not used, obs_conditioning contains all needed info)
            obs_conditioning: Observation conditioning of shape (B, conditioning_dim)
            chunk_size: Number of action steps to predict
            action_dim: Actual action dimension

        Returns:
            Predicted actions of shape (B, chunk_size, action_dim)
        """
        B = obs_conditioning.shape[0]
        device = obs_conditioning.device

        # Initialize noise
        noise = torch.randn(
            size=(B, chunk_size, self.config.max_action_dim),
            dtype=obs_conditioning.dtype,
            device=device,
        )
        x_t = noise

        # Denoising loop
        num_steps = self.flow_matching_scheduler.num_inference_steps
        for step in range(num_steps):
            t_cont = step / float(num_steps)
            t_discretized = int(t_cont * self.config.max_timestep_buckets)
            timesteps_tensor = torch.full(
                size=(B,), fill_value=t_discretized, device=device
            ).long()

            # Encode current noisy actions
            action_features = self.action_encoder(x_t, timesteps_tensor)

            # Add positional embeddings
            pos_ids = torch.arange(
                action_features.shape[1], dtype=torch.long, device=device
            )
            pos_embs = self.action_pos_emb(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

            # Apply DiT
            output = self.dit(
                hidden_states=action_features,
                timestep=timesteps_tensor,
                obs_conditioning=obs_conditioning,
            )

            # Decode velocity
            action_output = output
            v_t = self.action_decoder(action_output)

            # Update x_t
            x_t = self.flow_matching_scheduler.step(
                v_t=v_t, x_t=x_t, timesteps=timesteps_tensor
            ).next_sample

        return x_t[:, :, :action_dim]  # Return only valid action dimensions

'''
Author: Si-Yuan Huang
Date: 2025-04-15 22:35:52
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-18 12:02:56
FilePath: /rndcode/projects/policy_learning/policy/modules/action_head/diffusion/dit/state_action_dit.py
Description: Action head with state-action encoder and a Diffusion Transformer action head.
'''
import logging
from dataclasses import dataclass, field, asdict
import torch
from torch import nn
from policy_learning.policy.modules.module_config import ModuleConfig
from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import (
    ActionDiTConfig,
    ActionDiT,
    # ActionEncoder
)
from policy_learning.policy.modules.action_head.diffusion.scheduler import (
    SchedulerConfig,
    FlowMatchingBetaDistSchedulerConfig,
)
from policy_learning.policy.modules.observation_encoders.state_action_encoders import (
    SingleEmbodimentMLP,
    ActionEncoder
)
from robot_common.constants import ACTION, OBS_STATE_PREFIX
import torch.nn.functional as F


@ModuleConfig.register_subclass("state_action_dit")
@dataclass
class StateActionDiTConfig(ModuleConfig):
    # Diffusion scheduler.
    noise_scheduler: SchedulerConfig = field(
        default_factory=FlowMatchingBetaDistSchedulerConfig
    )

    # Diffusion Transformer backbone.
    dit: ActionDiTConfig = field(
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

    # hidden size of the input embedding to the action head.
    # This differs from action head hidden size.
    input_hidden_size: int = 1536  # If the VLM embedding dim is not equal to the input embedding dim, will project.
    state_action_hidden_size: int = 1024  # Hidden size of the state-action linear layer.
    num_timestep_buckets: int = 1000  # Number of timestep buckets for ts discretization.
    max_state_dim: int | None = None  # The maximum state dimension.
    max_action_dim: int | None = None  # The maximum action dimension.
    max_chunk_size: int = 50  # The maximum chunk size.

    def build(self, **kwargs) -> "StateActionDiT":
        if kwargs:
            self._update_config(**kwargs)
        return StateActionDiT(self)


class StateActionDiT(nn.Module):

    def __init__(
        self,
        config: StateActionDiTConfig,
        **kwargs,
    ):
        super().__init__()
        self.config = config
        self.state_action_hidden_size = config.state_action_hidden_size
        self.max_action_dim = config.max_action_dim
        # State Encoder
        self.state_encoder = SingleEmbodimentMLP(
            input_dim=self.config.max_state_dim,
            hidden_dim=self.state_action_hidden_size,
            output_dim=self.config.input_hidden_size
        )
        # Action Encoder - Decoder
        self.action_encoder = ActionEncoder(
            action_dim=self.max_action_dim,
            hidden_size=self.config.input_hidden_size,
        )
        self.action_decoder = SingleEmbodimentMLP(
            input_dim=self.config.dit.output_dim,
            hidden_dim=self.state_action_hidden_size,
            output_dim=self.config.max_action_dim
        )
        self.action_feature_pos_emb = nn.Embedding(
            self.config.max_chunk_size,  # TODO: how to properly pass the chunksize?
            self.config.input_hidden_size
        )
        
        self.action_head = ActionDiT(
            **asdict(self.config.dit)
        )
        self.flow_matching_scheduler = config.noise_scheduler.build()

    def init_weights(self):
        logging.info("Initializing StateActionDiT weights.")
        nn.init.normal_(self.action_feature_pos_emb.weight, mean=0.0, std=0.02)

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
        # The actual action dimension.
        action = batch.pop(ACTION)
        batch_size = action.shape[0]
        action_dim = action.shape[-1]  # The actual action dimension.
        assert action_dim <= self.max_action_dim, \
            f"Action dimension {action_dim} is greater than max action dimension {self.max_action_dim}"
        if action_dim < self.max_action_dim:
            action = torch.nn.functional.pad(
                action,
                pad=(0, self.config.max_action_dim - action_dim),
                value=0.0
            )
        action_mask = torch.zeros(
            action.shape, dtype=torch.int64, device=action.device
        )
        action_mask[:, :, :action_dim] = 1  # denote valid action dimensions.
        
        # segmentation_target = torch.zeros(
        #     (batch_size, 2), dtype=torch.int64, device=self.device
        # )
        # segmentation_target_mask = torch.zeros(
        #     (batch_size, 1), dtype=torch.int64, device=self.device
        # )
        has_real_action = torch.ones(
            (batch_size,), dtype=torch.bool, device=action.device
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
        if state_dim < self.config.max_state_dim:
            state = torch.nn.functional.pad(
                state,  # (B, T, D) -> (B, T, max_state_dim)
                pad=(0, self.config.max_state_dim - state_dim),
                value=0.0
            )
        state_mask = torch.zeros_like(
            state, dtype=torch.int64, device=state.device
        )
        state_mask[:, :, :state_dim] = 1
        return state, state_mask

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        state, _ = self.prepare_state(batch)
        action, action_mask, _ = self.prepare_action(batch)

        B = action.shape[0]  # batch size
        # Flow matching components.
        x_1 = action
        noise = torch.randn(x_1.shape, device=x_1.device, dtype=x_1.dtype)
        timesteps = self.flow_matching_scheduler.sample_timesteps(
            bsz=B, device=x_1.device, dtype=x_1.dtype
        )

        x_t = self.flow_matching_scheduler.add_noise(
            x_1=x_1,
            noise=noise,  # Perturb will be done inside the scheduler.
            timesteps=timesteps
        )
        u_t = self.flow_matching_scheduler.get_target(
            x_1=x_1,
            noise=noise,  # The target is the unperturbed noise.
        )
        # Convert (continuous) t -> discrete if needed
        t_discretized = (timesteps * self.config.num_timestep_buckets).long()

        action_features = self.action_encoder(x_t, t_discretized)
        pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=x_1.device)
        pos_embs = self.action_feature_pos_emb(pos_ids).unsqueeze(0)  # [1, T, D]
        action_features = action_features + pos_embs

        # print(self.state_encoder)
        state_features = self.state_encoder(state)
        # print(f"state_features: {state_features.shape}, dtype: {state_features.dtype}")  # [B, T, D]
        sa_embs = torch.cat((state_features, action_features), dim=1)

        if encoder_attention_mask is not None and encoder_attention_mask.dtype != torch.bool:
            # Convert to bool mask.
            encoder_attention_mask = encoder_attention_mask.to(dtype=torch.bool)

        model_output = self.action_head(
            hidden_states=sa_embs,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
        )
        model_pred = self.action_decoder(model_output)
        v_t = model_pred[:, -action.shape[1]:]  # [B, T, max_action_dim]

        loss = F.mse_loss(v_t, u_t, reduction="none") * action_mask  # Exclude the padded action dimensions.
        loss = loss.sum() / action_mask.sum()
        return loss, None

    def predict_action(
        self,
        batch: dict[str, torch.Tensor],
        chunk_size: int,  # TODO: This is not elegant.
        action_dim: int,  # TODO: This is not elegant.
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        
    ) -> torch.Tensor:
        state, _ = self.prepare_state(batch)
        state_features = self.state_encoder(state)

        B = state.shape[0]
        device = state.device
        noise = torch.randn(
            size=(B, chunk_size, self.max_action_dim),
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
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output)
            v_t = pred[:, -chunk_size:]
            x_t = self.flow_matching_scheduler.step(
                v_t=v_t,
                x_t=x_t,
                timesteps=timesteps_tensor,
            ).next_sample
        return x_t[:, :, :action_dim]  # exclude the padding dims
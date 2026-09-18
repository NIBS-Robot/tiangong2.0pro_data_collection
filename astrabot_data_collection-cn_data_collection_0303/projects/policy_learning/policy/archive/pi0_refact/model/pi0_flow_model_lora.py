"""
Author: Adapted from lerobot's implementation.
Date: 2025-03-11 11:59:14
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 18:14:18
FilePath: /code/policy_learning_pipline/robot_learning/policy/pi0/model/pi0_flow_model.py
Description:

"""

from torch import nn, Tensor
import torch.nn.functional as F  # noqa: N812
import torch
import math
from policy_learning.pi0.utils import (
    create_sinusoidal_pos_embedding,
    # sample_beta,
    make_att_2d_masks,
)

# from policy_learning.pi0.model.paligemma.paligemma_with_expert import PaliGemmaWithExpertModel
# from policy_learning.pi0.model.paligemma.paligemma_model import PaliGemmaWithExpertConfig
from policy_learning.pi0.pi0_config import PI0FlowLoRAConfig
from policy_learning.pi0.model.pi0_flow_model import PI0FlowMatching
from peft import get_peft_model, LoraConfig
import logging


class PI0FlowMatchingLoRA(nn.Module):
    """
    π0: A Vision-Language-Action Flow Model for General Robot Control

    ┌──────────────────────────────┐
    │               actions        │
    │               ▲              │
    │              ┌┴─────┐        │
    │  kv cache    │Gemma │        │
    │  ┌──────────►│Expert│        │
    │  │           │      │        │
    │ ┌┴────────┐  │x 10  │        │
    │ │         │  └▲──▲──┘        │
    │ │PaliGemma│   │  │           │
    │ │         │   │  robot state │
    │ │         │   noise          │
    │ └▲──▲─────┘                  │
    │  │  │                        │
    │  │  image(s)                 │
    │  language tokens             │
    └──────────────────────────────┘
    """

    def __init__(self, config: PI0FlowLoRAConfig):
        super().__init__()
        self.config = config
        # Create the base model.
        base_model = PI0FlowMatching(config)
        if config.use_lora:
            # Configure LoRA
            logging.info("Using LoRA for the model.")
            self.paligemma_with_expert = base_model.paligemma_with_expert
            if not self.config.train_expert_only:
                lora_config_paligemma = LoraConfig(
                    r=16,
                    lora_alpha=16.0,
                    target_modules=[
                        "q_proj",
                        "o_proj",
                        "k_proj",
                        "v_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                    task_type="CAUSAL_LM",
                )
                self.paligemma_with_expert.paligemma = get_peft_model(
                    self.paligemma_with_expert.paligemma, lora_config_paligemma
                )
            lora_config_expert = LoraConfig(
                r=32,
                lora_alpha=32.0,
                target_modules=[
                    "q_proj",
                    "o_proj",
                    "k_proj",
                    "v_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                task_type="CAUSAL_LM",
            )
            # Apply LoRA to Gemma expert
            self.paligemma_with_expert.gemma_expert = get_peft_model(
                self.paligemma_with_expert.gemma_expert, lora_config_expert
            )
            print(self.paligemma_with_expert.gemma_expert.model)
            # Keep other components from the base model
            self.state_proj = base_model.state_proj
            self.action_in_proj = base_model.action_in_proj
            self.action_out_proj = base_model.action_out_proj
            self.action_time_mlp_in = base_model.action_time_mlp_in
            self.action_time_mlp_out = base_model.action_time_mlp_out
            self.flow_matching_scheduler = base_model.flow_matching_scheduler
        else:
            # If LoRA is disabled, just use the base model
            self.paligemma_with_expert = base_model.paligemma_with_expert
            self.state_proj = base_model.state_proj
            self.action_in_proj = base_model.action_in_proj
            self.action_out_proj = base_model.action_out_proj
            self.action_time_mlp_in = base_model.action_time_mlp_in
            self.action_time_mlp_out = base_model.action_time_mlp_out
            self.flow_matching_scheduler = base_model.flow_matching_scheduler
        self.flow_matching_scheduler = base_model.flow_matching_scheduler

        self.set_requires_grad()

    def set_requires_grad(self):
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj

    def sample_noise(self, shape: tuple[int, ...], device: torch.device):
        # TODO: Use our own noise sampler.
        # noise = torch.normal(
        #     mean=0.0,
        #     std=1.0,
        #     size=shape,
        #     dtype=torch.float32,
        #     device=device,
        # )
        noise = torch.randn(shape, dtype=torch.float32, device=device)
        return noise

    # def sample_time(self, bsize: int, device: torch.device):
    #     # TODO: Use our own time FlowMatchingBetaSampler.
    #     time_beta = sample_beta(1.5, 1.0, bsize, device)
    #     time = time_beta * 0.999 + 0.001
    #     return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        1. Embed images with SigLIP;
        2. Embed language tokens with embedding layer
        to prepare for PaliGemma transformer processing.

        inputs:
            images: list[torch.Tensor] [Size: (B, C, H, W), ...]
            img_masks: list[torch.Tensor] [Size: (B,), ...]
            lang_tokens: torch.Tensor Size: (B, L)
            lang_masks: torch.Tensor
        outputs:
            embs: (B, num_img_embs + num_lang_embs, dim)
            pad_masks: (B, num_img_embs + num_lang_embs) indicates if the emb is a padding token
            att_masks: (B, num_img_embs + num_lang_embs) attention mask
        """
        # TODO: avoid list in python and torch.cat ; prefer pre-allocation with torch.empty
        embs = []
        pad_masks = []
        att_masks = []

        # TODO: remove for loop
        # 1. Iterate over all available images from different cameras.
        for img, img_mask in zip(images, img_masks, strict=False):
            # 1.1 Run thru SigLIP
            img_emb = self.paligemma_with_expert.embed_image(img)
            img_emb = img_emb.to(dtype=torch.bfloat16)
            # 1.2 Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(
                img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device
            )

            bsize, num_img_embs = img_emb.shape[:2]  # [bsize, num_img_embs, dim]
            img_mask = img_mask[:, None].expand(
                bsize, num_img_embs
            )  # [bsize, num_img_embs]
            embs.append(img_emb)
            pad_masks.append(img_mask)
            # 1.3. Create attention masks so that image tokens attend to each other
            att_masks += [0] * num_img_embs

        # 2. Embed language tokens
        lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
        # 2.1 Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]  # [bsize, num_lang_embs, dim]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)  # [bsize, num_lang_embs, dim]
        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        # 3. Concatenate image and language embeddings / att masks
        embs = torch.cat(embs, dim=1)  # [bsize, num_img_embs + num_lang_embs, dim]
        pad_masks = torch.cat(pad_masks, dim=1)  # [bsize, num_img_embs + num_lang_embs]
        att_masks = torch.tensor(
            att_masks, dtype=torch.bool, device=pad_masks.device
        )  # [num_img_embs + num_lang_embs]
        att_masks = att_masks[None, :].expand(
            bsize, len(att_masks)
        )  # [bsize, num_img_embs + num_lang_embs]
        return embs, pad_masks, att_masks

    def embed_suffix(
        self, state: torch.Tensor, noisy_actions: torch.Tensor, timestep: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Embed state, noisy_actions, timestep to prepare for Expert Gemma processing.
        [state, action_time_fused]

        Inputs:
            state: torch.Tensor All-in-one state vector
            noisy_actions: torch.Tensor sampled actions along the traj
            timestep: torch.Tensor (B,)
        Outputs:
            embs: (B, n_action_steps + 1, dim)
            pad_masks: (B, 1(state) + n_action_steps)
            att_masks: (B, 1(state) + n_action_steps)
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Embed state
        state_emb = self.state_proj(state)  # [bsize, ]
        # As per pi0 implementation, cast to bfloat16
        state_emb = state_emb.to(dtype=torch.bfloat16)
        # TODO(pi0): check the input shape here.
        embs.append(state_emb[:, None, :])  # [bsize, 1, dim]
        bsize = state_emb.shape[0]
        dtype = state_emb.dtype
        device = state_emb.device

        # 1. Encode the state
        state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)  # [bsize, 1]
        pad_masks.append(state_mask)
        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1]

        # 2. Embed action + timestep
        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.config.proj_width,
            min_period=4e-3,
            max_period=4.0,
            device=device,
        ).type(dtype=dtype)
        # 3. Fuse timestep + action information using an MLP
        action_emb = self.action_in_proj(noisy_actions)
        time_emb = time_emb[:, None, :].expand_as(
            action_emb
        )  # [bsize, n_action_steps, dim]
        action_time_emb = torch.cat([action_emb, time_emb], dim=-1)
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)  # swish == silu
        action_time_emb = self.action_time_mlp_out(action_time_emb)
        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(
            bsize, action_time_dim, dtype=torch.bool, device=device
        )
        pad_masks.append(action_time_mask)

        # TODO(pi0): check the input shape here.
        assert action_time_dim == self.config.n_action_steps, (
            f"action_time_dim: {action_time_dim}, n_action_steps: {self.config.n_action_steps}"
        )
        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.n_action_steps - 1))

        embs = torch.cat(embs, dim=1)  # [bsize, n_action_steps + 1, dim]
        pad_masks = torch.cat(pad_masks, dim=1)  # [bsize, n_action_steps + 1]
        att_masks = torch.tensor(
            att_masks, dtype=embs.dtype, device=embs.device
        )  # [n_action_steps + 1]
        att_masks = att_masks[None, :].expand(
            bsize, len(att_masks)
        )  # [bsize, n_action_steps + 1]

        return embs, pad_masks, att_masks

    def forward(
        self,
        images: torch.Tensor,
        img_masks: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> Tensor:
        return self.compute_loss(
            images=images,
            img_masks=img_masks,
            lang_tokens=lang_tokens,
            lang_masks=lang_masks,
            state=state,
            actions=actions,
            noise=noise,
            time=time,
        )

    def compute_loss(
        self,
        images: torch.Tensor,
        img_masks: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        # TODO(pi0): convert this to our scheduler.
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.flow_matching_scheduler.sample_timesteps(
                bsz=actions.shape[0], device=actions.device
            )
            # time = self.sample_time(actions.shape[0], actions.device)

        if self.config.input_perturb > 0:
            noise_perturbed = noise + self.config.input_perturb * torch.randn(
                actions.shape, device=actions.device
            )
        else:
            noise_perturbed = noise

        x_t = self.flow_matching_scheduler.add_noise(actions, noise_perturbed, time)
        u_t = (1 - self.flow_matching_scheduler.config.flow_sig_min) * noise - actions
        # time_expanded = time[:, None, None]
        # # # NOTE: This is different from our denoising direction.
        # x_t = time_expanded * noise + (1 - time_expanded) * actions
        # u_t = noise - actions

        # Embed prefix and suffix.
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            state, x_t, time
        )

        # The total embed here is num_all_embs = num_img_embs + num_lang_embs + n_action_steps + 1
        pad_masks = torch.cat(
            [prefix_pad_masks, suffix_pad_masks], dim=1
        )  # [B, num_all_embs]
        att_masks = torch.cat(
            [prefix_att_masks, suffix_att_masks], dim=1
        )  # [B, num_all_embs]
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)  # Convert to 2D masks
        position_ids = (
            torch.cumsum(pad_masks, dim=1) - 1
        )  # The padded tokens are excluded.

        # TODO: Break down what is happening here.
        # (_, suffix_out), _ = self.paligemma_with_expert.forward(
        #     attention_mask=att_2d_masks,
        #     position_ids=position_ids,
        #     past_key_values=None,
        #     inputs_embeds=[prefix_embs, suffix_embs],
        #     use_cache=False,
        #     fill_kv_cache=False,
        # )
        (_, suffix_out), _ = self.paligemma_with_expert.forward_both(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            inputs_embeds=[prefix_embs, suffix_embs],
        )
        # get the embeddings for the action steps excluding the state embedding.
        suffix_out = suffix_out[:, -self.config.n_action_steps :]
        # Original openpi code, upcast attention output
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        losses = F.mse_loss(u_t, v_t, reduction="none")
        return losses

    def predict_action(
        self,
        images: torch.Tensor,
        img_masks: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> Tensor:
        """
        Do a full inference forward and compute the action
        (batch_size, num_steps, action_dim)
        """
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            # TODO(pi0): n_action_steps or chunk_size?
            # actions_shape = (bsize, self.config.n_action_steps, self.config.max_action_dim)
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        # _, past_key_values = self.paligemma_with_expert.forward(
        #     attention_mask=prefix_att_2d_masks,
        #     position_ids=prefix_position_ids,
        #     past_key_values=None,
        #     inputs_embeds=[prefix_embs, None],
        #     use_cache=self.config.use_cache,
        #     fill_kv_cache=True,
        # )
        _, past_key_values = self.paligemma_with_expert.forward_vlm(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=prefix_embs,
            use_cache=self.config.use_cache,
        )
        # Lerobot's implementation
        # x_t = noise
        # dt = -1.0 / self.config.num_inference_steps
        # dt = torch.tensor(dt, dtype=torch.float32, device=device)
        # time = torch.tensor(1.0, dtype=torch.float32, device=device)
        # while time >= -dt / 2:
        #     expanded_time = time.expand(bsize)
        #     v_t = self.denoise_step(
        #         state,
        #         prefix_pad_masks,
        #         past_key_values,
        #         x_t,
        #         expanded_time,
        #     )
        #     # Euler step
        #     x_t += dt * v_t
        #     time += dt
        x_t = noise
        dt = torch.ones((bsize), dtype=torch.float32, device=device)
        dt /= float(self.config.num_inference_steps)
        for t in range(self.config.num_inference_steps):
            # Sampling path from t=1 to t=0.
            expanded_time = 1.0 - t * dt
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )
            x_t = self.flow_matching_scheduler.step(
                model_output=v_t,
                timestep=t,
                sample=x_t,
            ).prev_sample
        return x_t

    def denoise_step(
        self,
        state: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        past_key_values: torch.Tensor,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
    ):
        """
        Run a single step of denoising.
        """
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            state, x_t, timestep
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # outputs_embeds, _ = self.paligemma_with_expert.forward(
        #     attention_mask=full_att_2d_masks,
        #     position_ids=position_ids,
        #     past_key_values=past_key_values,
        #     inputs_embeds=[None, suffix_embs],
        #     use_cache=self.config.use_cache,
        #     fill_kv_cache=False,
        # )
        outputs_embeds, _ = self.paligemma_with_expert.forward_expert(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=suffix_embs,
            use_cache=self.config.use_cache,
        )
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.n_action_steps :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t

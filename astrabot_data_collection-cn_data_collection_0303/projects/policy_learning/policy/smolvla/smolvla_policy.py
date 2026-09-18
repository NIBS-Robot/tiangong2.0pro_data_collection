'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-07-24 12:09:22
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-28 21:02:00
FilePath: /rndcode/projects/policy_learning/policy/smolvla/smolvla_policy.py
Description:
- SmolVLA policy implementations.

CUDA_VISIBLE_DEVICES=5,6,7 accelerate launch --num_processes=1 projects/policy_learning/script/train_accelerate.py \
--steps=200000 \
--ema.use_ema=true \
--policy.type=smolvla \
--policy.use_relative_action=true \
--long_horizon_training=true \
--dataset.type=lerobot_multi \
--dataset.datasets='[{"root": "/scratch/hsy/datasets/pack_pink_box_to_bag/"},{"root": "/scratch/hsy/datasets/zipping_bag/"}]' \
--dataset.load_additional_info=false \
--dataset.load_prompt=true \
--dataset.uncommon_feature_handling='discard' \
--dataloader.collate_fn=prompts_as_list \
--robot_setup.type=xarm_dual \
--robot_setup.ignore_feature_keys='["observation_states_joint_angle_right", "observation_states_joint_angle_left","observation_images_left_eye","observation_images_chest"]' \
--wandb.project=smolvla \
--job_name=debug \
--dataloader.batch_size=16 \
--dataloader.num_workers=16
'''
import math
import logging
import torch
import torch.nn as nn
# import safetensors.torch
import torch.nn.functional as F
from typing import Dict, Any, List
# from robot_common.data_types import ActionType
from robot_common.constants import ACTION, OBS_STATE_PREFIX, PROMPT_PREFIX
from transformers import AutoProcessor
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
from policy_learning.policy.smolvla.utils import (
    pad_vector,
    pad_tensor,
    sample_beta,
    make_att_2d_masks,
    create_sinusoidal_pos_embedding,
)
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.smolvla.smolvla_config import SmolVLAConfig
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from policy_learning.policy.smolvla.smolvlm_with_experts import SmolVLMWithExpertModel


class SmolVLAPolicy(PreTrainedPolicy):
    config_class = SmolVLAConfig
    name = "smolvla"

    def __init__(
        self,
        config: SmolVLAConfig,
        dataset_stats: Dict[str, Dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.normalizer = LinearNormalizer()
        self.model = SmolVLAModel(config)
        self.language_tokenizer = AutoProcessor.from_pretrained(self.config.vlm_model_name).tokenizer

    def init_weights(self):
        self.model.init_weights()

    def get_optim_params(self) -> Dict[str, Any]:
        decay_parameters = get_parameter_names(
            model=self.model,
            forbidden_layer_types=ALL_LAYERNORM_LAYERS
        )
        decay_parameters = [
            name for name in decay_parameters
            if "bias" not in name
        ]
        params = [
            # Non-decay parameters.
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if n not in decay_parameters
                    and p.requires_grad
                ],
                "weight_decay": 0.0,
            },
            # Decay parameters.
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if n in decay_parameters
                    and p.requires_grad
                ],
                "weight_decay": self.config.optimizer_weight_decay,
            },
        ]
        return params

    def prepare_images(
        self,
        batch: Dict[str, torch.Tensor],
        # observation_is_padded: Dict[str, bool] | None = None
    ):
        """
        NOTE: We have an strong assumption here that the obs step is 1.
        Prepare the normalized images and masks for the model.

        Args:
            batch: The batch of data.
                {"image_key": [bsize, seq_len, C, H, W]}
        """
        images = []  # List of [bsize, C, H, W]
        img_masks = []  # List of [bsize, ]

        num_valid_images = 0
        for key in self.config.visual_features:
            # if key in batch:
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]

            bsize = img.shape[0]
            device = img.device

            if f"padding_mask_{key}" in batch:
                # NOTE: In model the mask==True means the key is valid,
                # While in dataset the mask==True means the key is padded.
                # We need to invert the mask here.
                # batch[f"{key}_padding_mask"] (bsize, seq_len=1)
                mask = ~batch[f"padding_mask_{key}"][:, -1].bool()
            else:
                # All the images are valid.
                mask = torch.ones(bsize, dtype=torch.bool, device=device)

            images.append(img)
            img_masks.append(mask)
            num_valid_images += 1
        assert num_valid_images > 0, "No valid images found in the batch"

        # Create image features not present in the batch
        # TODO: Doesn't quite understand the logic here.
        # as fully 0 padded images.
        # for num_empty_cameras in range(len(missing_img_keys)):
        #     if num_empty_cameras >= self.config.empty_cameras:
        #         break
        #     img = torch.ones_like(img) * -1
        #     mask = torch.zeros_like(mask)
        #     images.append(img)
        #     img_masks.append(mask)
        return images, img_masks

    def prepare_language(self, batch: Dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize the text input"""
        device = batch[OBS_STATE_PREFIX].device
        tasks: List[str] = batch[PROMPT_PREFIX]

        # requires a newline at the end of the task description
        tasks = [task if task.endswith("\n") else f"{task}\n" for task in tasks]

        tokenized_prompt = self.language_tokenizer.__call__(
            tasks,
            padding=self.config.pad_language_to,
            padding_side="right",
            max_length=self.config.tokenizer_max_length,
            return_tensors="pt",
        )
        lang_tokens = tokenized_prompt["input_ids"].to(device=device)
        lang_masks = tokenized_prompt["attention_mask"].to(device=device, dtype=torch.bool)

        return lang_tokens, lang_masks

    def prepare_state(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Pad state"""
        state = (
            batch[OBS_STATE_PREFIX][:, -1, :]  # Get rid of the obs_step dimension
            if batch[OBS_STATE_PREFIX].ndim > 2
            else batch[OBS_STATE_PREFIX]
        )
        state = pad_vector(state, self.config.max_state_dim)  # Basically pad to 32.
        return state

    def prepare_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Pad action"""
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions

    @torch.no_grad
    def predict_action(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """
        nbatch = self.normalizer.normalize(batch)
        images, img_masks = self.prepare_images(nbatch)
        state = self.prepare_state(nbatch)
        lang_tokens, lang_masks = self.prepare_language(nbatch)

        nactions = self.model.predict_action(images, img_masks, lang_tokens, lang_masks, state)
        # nactions = self.model.predict_action(nbatch)
        # nactions = nactions[:, :, :self.config.action_dim]  # exclude the padding dims
        original_action_dim = self.config.action_feature[ACTION].shape[-1]
        nactions = nactions[:, :, :original_action_dim]
        actions = self.normalizer[ACTION].unnormalize(nactions)
        return ActionPredictionOutput(action=actions)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor] | None]:
        self.model.train()
        nbatch = self.normalizer.normalize(batch)  # Normalize the batch
        images, img_masks = self.prepare_images(nbatch)
        state = self.prepare_state(nbatch)
        lang_tokens, lang_masks = self.prepare_language(nbatch)
        actions = self.prepare_action(nbatch)

        # If this is desired, set --dataset.load_additional_info=true
        action_is_pad = batch.get("action_id_pad")

        loss_dict = {}
        losses = self.model.forward(images, img_masks, lang_tokens, lang_masks, state, actions)
        # loss_dict["losses_after_forward"] = losses.clone()

        if action_is_pad is not None:
            in_episode_bound = ~action_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            # loss_dict["losses_after_in_ep_bound"] = losses.clone()

        # Remove padding
        # losses = losses[:, :, : self.config.max_action_dim]
        # TODO: Or rather, we only supervise the original action dims.
        original_action_dim = self.config.action_feature[ACTION].shape[-1]
        losses = losses[:, :, :original_action_dim]
        # loss_dict["losses_after_rm_padding"] = losses.clone().item()

        # For backward pass
        loss = losses.mean()
        # For backward pass
        loss_dict["loss"] = loss
        return loss, loss_dict


class SmolVLAModel(nn.Module):
    def __init__(self, config: SmolVLAConfig):
        super().__init__()
        self.config = config
        self.vlm_with_expert = SmolVLMWithExpertModel(
            model_id=self.config.vlm_model_name,
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            # load_vlm_weights=self.config.load_vlm_weights,
            attention_mode=self.config.attention_mode,
            num_expert_layers=self.config.num_expert_layers,
            num_vlm_layers=self.config.num_vlm_layers,
            self_attn_every_n_layers=self.config.self_attn_every_n_layers,
            expert_width_multiplier=self.config.expert_width_multiplier,
            cast_dtype=self.config.vlm_dtype,
        )
        # logging.info(f"SmolVLM Model dtype: {next(self.vlm_with_expert.vlm.parameters()).dtype}")
        self.state_proj = nn.Linear(
            self.config.max_state_dim, self.vlm_with_expert.config.text_config.hidden_size
        )
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.vlm_with_expert.expert_hidden_size)
        self.action_out_proj = nn.Linear(self.vlm_with_expert.expert_hidden_size, self.config.max_action_dim)

        self.action_time_mlp_in = nn.Linear(
            self.vlm_with_expert.expert_hidden_size * 2, self.vlm_with_expert.expert_hidden_size
        )
        self.action_time_mlp_out = nn.Linear(
            self.vlm_with_expert.expert_hidden_size, self.vlm_with_expert.expert_hidden_size
        )
        self.set_trainable_parameters()

        # Tokenizer settings.
        self.fake_image_token = self.vlm_with_expert.processor.tokenizer.fake_image_token_id
        self.global_image_token = self.vlm_with_expert.processor.tokenizer.global_image_token_id
        self.global_image_start_token = torch.tensor(
            [self.fake_image_token, self.global_image_token], dtype=torch.long
        )

        self.add_image_special_tokens = self.config.add_image_special_tokens
        self.image_end_token = torch.tensor([self.fake_image_token], dtype=torch.long)
        self.prefix_length = self.config.prefix_length

    def init_weights(self):
        self.vlm_with_expert.init_weights()

    def set_trainable_parameters(self):
        # Set if we train the state projection layer.
        if self.config.train_state_proj:
            logging.info("Training the state projection layer.")
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj

    def sample_noise(self, shape, device):
        noise = torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )
        return noise

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images: List[torch.Tensor], img_masks: List[torch.Tensor], lang_tokens: torch.Tensor, lang_masks: torch.Tensor, state: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for SmolVLM transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []
        for _img_idx, (
            img,
            img_mask,
        ) in enumerate(zip(images, img_masks, strict=False)):
            if self.add_image_special_tokens:
                image_start_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.global_image_start_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(
                    image_start_token[:, :, 0], dtype=torch.bool, device=image_start_token.device
                )
                att_masks += [0] * (image_start_mask.shape[-1])
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)

            img_emb = self.vlm_with_expert.embed_image(img)
            img_emb = img_emb

            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            bsize, num_img_embs = img_emb.shape[:2]
            img_mask = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask)

            att_masks += [0] * (num_img_embs)
            if self.add_image_special_tokens:
                image_end_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.image_end_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_end_mask = torch.ones_like(
                    image_end_token[:, :, 0], dtype=torch.bool, device=image_end_token.device
                )
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * (image_end_mask.shape[1])
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        # Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        state_emb = self.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device

        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)

        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1] * (states_seq_len)
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :]

        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)
            logging.debug(f"Padding prefix to {self.prefix_length} tokens")

        att_masks = att_masks.expand(bsize, -1)

        return embs, pad_masks, att_masks

    def embed_suffix(self, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Fuse timestep + action information using an MLP
        action_emb = self.action_in_proj(noisy_actions)
        device = action_emb.device
        bsize = action_emb.shape[0]
        dtype = action_emb.dtype
        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.vlm_with_expert.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        )
        time_emb = time_emb.type(dtype=dtype)

        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)  # swish == silu
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] * self.config.chunk_size
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    def forward(
        self,
        images: List[torch.Tensor],
        img_masks: List[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        # noise: torch.Tensor | None = None,
        # time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        noise = self.sample_noise(actions.shape, actions.device)
        time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, time)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        # Original openpi code, upcast attention output
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        losses = F.mse_loss(u_t, v_t, reduction="none")
        return losses

    def predict_action(
        self,
        images: List[torch.Tensor],
        img_masks: List[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        # noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = state.shape[0]
        device = state.device

        # if noise is None:
        actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
        noise = self.sample_noise(actions_shape, device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        # Compute image and language key value cache
        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
        )
        dt = -1.0 / self.config.num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )
            # Euler step
            x_t += dt * v_t
            time += dt
        return x_t

    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache,
            fill_kv_cache=False,
        )
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t


    
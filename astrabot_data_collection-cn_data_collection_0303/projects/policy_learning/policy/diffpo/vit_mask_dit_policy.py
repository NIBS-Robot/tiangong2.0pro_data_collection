"""
Author: Generated based on vit_dit_policy.py
Date: 2025-01-28
Description:
Diffusion Policy with ViT+DiT and target mask support for multi-object grasping
"""
# CUDA_VISIBLE_DEVICES=3 python robot_learning/script/train_ema.py \
#     --steps 160000 \
#     --dataset.type=lerobot \
#     --dataset.video_backend decord \
#     --dataset.root /scratch/jihai/chess_play \
#     --dataset.load_additional_info true \
#     --dataset.load_prompt_keys true \
#     --dataset.episode 0:1 \
#     --dataloader.collate_fn prompts_as_list \
#     --policy.type=diffpo_dit_mask \
#     --robot_setup.type xarm_mobile_dual \
#     --wandb.project long_horizon \
#     --job_name vit_mask_dit \
#     --dataloader.batch_size 32 \
#     --dataloader.num_workers 8 \
#     --save_freq 5000

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import asdict
import logging
# import numpy as np
from typing import Dict, Any

from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from robot_common.constants import ACTION
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.diffpo.dit_policy_config import DiffPoDiTMaskConfig
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder import (
    TimmObsEncoder,
)
from policy_learning.policy.modules.action_head.diffusion.dit.cross_attention_dit import (
    ActionDiT,
)
from policy_learning.policy.modules.observation_encoders.state_action_encoders import (
    ActionEncoder,
    SingleEmbodimentMLP,
)
from robot_common.constants import OBS_STATE_PREFIX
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


class CrossAttentionMaskFusion(nn.Module):
    """Patch-level cross-attention to fuse RGB and mask"""

    def __init__(
        self, embed_dim=768, patch_size=16, num_heads=8, image_size=224
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2  # 196 patches

        # 🔧 Patch-level projection: Conv2d converts to patches first
        self.rgb_proj = nn.Conv2d(
            3, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.mask_key_proj = nn.Conv2d(
            1, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.mask_value_proj = nn.Conv2d(
            1, embed_dim, kernel_size=patch_size, stride=patch_size
        )

        # Multi-head attention for patch sequences
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim, num_heads, batch_first=True
        )

        # Project back to patch space, then upscale to image
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self.patch_to_img = nn.ConvTranspose2d(
            embed_dim, 3, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, rgb, mask):
        """
        Args:
            rgb: [B, 3, H, W]
            mask: [B, 1, H, W]
        Returns:
            enhanced_rgb: [B, 3, H, W]
        """
        B, C, H, W = rgb.shape

        # Convert to patch embeddings [B, embed_dim, H/16, W/16]
        rgb_patches = self.rgb_proj(rgb)  # [B, embed_dim, 14, 14]
        mask_key_patches = self.mask_key_proj(mask)  # [B, embed_dim, 14, 14]
        mask_value_patches = self.mask_value_proj(mask)  # [B, embed_dim, 14, 14]

        # Reshape to sequence format [B, num_patches, embed_dim]
        patch_h, patch_w = rgb_patches.shape[2], rgb_patches.shape[3]

        rgb_seq = rgb_patches.flatten(2).transpose(1, 2)  # [B, 196, embed_dim]
        mask_key_seq = mask_key_patches.flatten(2).transpose(
            1, 2
        )  # [B, 196, embed_dim]
        mask_value_seq = mask_value_patches.flatten(2).transpose(1, 2)

        # Patch-level cross-attention (196x196)
        enhanced_patches, _ = self.multihead_attn(
            query=rgb_seq,  # RGB patches as query
            key=mask_key_seq,  # Mask patches as key
            value=mask_value_seq,  # Mask patches as value
        )

        # Project and reshape back to image
        enhanced_patches = self.output_proj(enhanced_patches)  # [B, 196, embed_dim]
        enhanced_patches = enhanced_patches.transpose(1, 2).view(
            B, self.embed_dim, patch_h, patch_w
        )  # [B, embed_dim, 14, 14]

        # Upscale back to original image size
        enhanced_rgb = self.patch_to_img(enhanced_patches)  # [B, 3, H, W]

        return enhanced_rgb


class MaskGuidedTokenizer(nn.Module):
    """Generate target-aware tokens from mask information"""

    def __init__(self, embed_dim, num_target_tokens=4):
        super().__init__()
        self.num_target_tokens = num_target_tokens
        self.embed_dim = embed_dim

        # Multi-scale mask feature extraction
        self.mask_analyzer = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        # Generate target tokens
        self.target_token_generator = nn.Linear(128, num_target_tokens * embed_dim)

        # Global and local feature extractors
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.local_pool = nn.AdaptiveAvgPool2d((3, 3))
        self.global_proj = nn.Linear(1, embed_dim)
        self.local_proj = nn.Linear(9, embed_dim)

    def forward(self, mask):
        """
        Args:
            mask: [B, 1, H, W] target mask
        Returns:
            target_tokens: [B, num_target_tokens, embed_dim]
        """
        B = mask.shape[0]

        if self.num_target_tokens == 2:
            # Hierarchical: global + local tokens
            global_feat = self.global_pool(mask).view(B, 1)
            global_token = self.global_proj(global_feat).unsqueeze(1)

            local_feat = self.local_pool(mask).view(B, 9)
            local_token = self.local_proj(local_feat).unsqueeze(1)

            return torch.cat([global_token, local_token], dim=1)
        else:
            # Multi-token generation
            mask_features = self.mask_analyzer(mask).flatten(1)
            target_tokens = self.target_token_generator(mask_features)
            target_tokens = target_tokens.view(
                B, self.num_target_tokens, self.embed_dim
            )
            return target_tokens


class HierarchicalMaskEncoder(nn.Module):
    """Multi-scale mask feature extraction"""

    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

        # Multi-scale processing
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.local_pool = nn.AdaptiveAvgPool2d((3, 3))

        self.global_proj = nn.Linear(1, embed_dim)
        self.local_proj = nn.Linear(9, embed_dim)

    def forward(self, mask):
        """
        Args:
            mask: [B, 1, H, W]
        Returns:
            [B, 2, embed_dim] (global + local tokens)
        """
        B = mask.shape[0]

        # Global feature
        global_feat = self.global_pool(mask).view(B, 1)
        global_token = self.global_proj(global_feat).unsqueeze(1)

        # Local feature
        local_feat = self.local_pool(mask).view(B, 9)
        local_token = self.local_proj(local_feat).unsqueeze(1)

        return torch.cat([global_token, local_token], dim=1)


class MaskTokenizer(nn.Module):
    """Convert mask to tokens that can be appended to vision embeddings"""
    
    def __init__(self, embed_dim=768, num_mask_tokens=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_mask_tokens = num_mask_tokens
        
        # Mask feature extraction
        self.mask_encoder = nn.Sequential(
            nn.Conv2d(1, 64, 3, 2, 1),    # [B,1,224,224] -> [B,64,112,112]
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),  # -> [B,128,56,56]
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, 2, 1), # -> [B,256,28,28]
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7)),  # -> [B,256,7,7]
            nn.Flatten(),                  # -> [B,256*49]
        )
        
        # Convert to mask tokens
        self.token_generator = nn.Linear(256 * 49, num_mask_tokens * embed_dim)
        
    def forward(self, mask):
        """
        Args:
            mask: [B, 1, H, W] - target mask
        Returns:
            mask_tokens: [B, num_mask_tokens, embed_dim]
        """
        B = mask.shape[0]
        
        # Extract mask features
        mask_features = self.mask_encoder(mask)  # [B, 256*49]
        
        # Generate mask tokens
        mask_tokens = self.token_generator(mask_features)  # [B, num_mask_tokens * embed_dim]
        mask_tokens = mask_tokens.view(B, self.num_mask_tokens, self.embed_dim)
        
        return mask_tokens


class DiffPoDiTMaskModel(nn.Module):
    def __init__(self, shape_meta: Dict[str, Any], config: DiffPoDiTMaskConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim
        self.action_horizon = config.chunk_size
        self.num_timestep_buckets = config.num_timestep_buckets
        self.action_dim = config.action_dim

        if config.max_state_dim is not None:
            self.max_state_dim = config.max_state_dim
        else:
            assert OBS_STATE_PREFIX in config.input_features, (
                "Only takes one `observation_state` input."
            )
            self.max_state_dim = config.input_features[OBS_STATE_PREFIX]["shape"][-1]

        # State Encoder
        self.state_encoder = SingleEmbodimentMLP(
            input_dim=self.max_state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )

        # Action Encoder - Decoder
        self.action_encoder = ActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = SingleEmbodimentMLP(
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        # Vision encoder setup
        self.config.obs_encoder.n_emb = self.input_embedding_dim
        self.config.obs_encoder.frozen = not config.tune_vision_encoder

        # Filter out mask channels from shape_meta for obs_encoder
        # obs_encoder should only process RGB images, not masks
        shape_meta_filtered = {}
        full_shape_meta = {**config.input_features, **config.output_features}
        for key, value in full_shape_meta.items():
            # Exclude mask channels from obs_encoder shape_meta
            if config.use_target_mask and config.target_mask_channel_name in key:
                continue  # Skip mask channels
            shape_meta_filtered[key] = value

        self.obs_encoder = TimmObsEncoder(
            shape_meta=shape_meta_filtered,  # Use filtered shape_meta
            n_obs_steps=config.n_obs_steps,
            **asdict(self.config.obs_encoder),
        )

        # Mask processing modules
        if config.use_target_mask:
            if config.target_token_method == "enhanced_visual":
                # concatenate and then 1x1 conv
                self.input_projector = nn.Conv2d(4, 3, 1, bias=False)
                # initialize weights to keep RGB info and fuse mask
                with torch.no_grad():
                    self.input_projector.weight[:3, :3, 0, 0] = torch.eye(3)
                    self.input_projector.weight[:, 3:4, 0, 0] = (
                        config.target_mask_fusion_weight
                    )

            elif config.target_token_method == "cross_attention":
                # use cross-attention to fuse RGB and mask (early fusion)
                self.cross_attn_fusion = CrossAttentionMaskFusion(
                    embed_dim=self.input_embedding_dim, num_heads=8
                )
            
            elif config.target_token_method == "mask_aware_cross_attention":
                # Add mask tokens to vision embeddings for DiT cross attention
                self.mask_tokenizer = MaskTokenizer(
                    embed_dim=self.input_embedding_dim,
                    num_mask_tokens=4  # 4 mask tokens to represent target info
                )

        # Action head
        self.action_head = ActionDiT(**asdict(config.action_head))

        # Flow matching scheduler
        self.flow_matching_scheduler = config.noise_scheduler.build()

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(
                config.max_seq_len, self.input_embedding_dim
            )
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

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
            p.requires_grad = True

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
            self.obs_encoder.key_model_map.requires_grad_(False)
            logging.info("Vision encoder is frozen.")

        if not any(p.requires_grad for p in self.parameters()):
            logging.warning("No trainable parameters found!")

    def set_frozen_modules_to_eval_mode(self):
        """Set frozen modules to eval mode during training"""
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

    def _process_mask_input(
        self, nobs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Process target mask based on configuration"""
        if (
            not self.config.use_target_mask
            or self.config.target_mask_channel_name not in nobs
        ):
            return nobs

        processed_nobs = nobs.copy()
        target_mask = nobs[self.config.target_mask_channel_name]

        # Convert mask to float32 and normalize to [0, 1] range
        if target_mask.dtype == torch.uint8:
            target_mask = target_mask.float() / 255.0
        elif target_mask.dtype in [torch.int32, torch.int64]:
            target_mask = target_mask.float()

        # Ensure mask is in [0, 1] range
        if target_mask.max() > 1.0:
            target_mask = target_mask / target_mask.max()

        # Handle shape conversions - convert RGB masks to grayscale
        if len(target_mask.shape) == 5:
            # [B, n_obs_steps, 3, 224, 224] -> [B, n_obs_steps, 1, 224, 224]
            if target_mask.shape[2] == 3:
                target_mask = target_mask.mean(dim=2, keepdim=True)
        elif len(target_mask.shape) == 4:
            if target_mask.shape[1] == 3:
                # [B, 3, 224, 224] -> [B, 1, 224, 224]
                target_mask = target_mask.mean(dim=1, keepdim=True)
            elif target_mask.shape[1] == self.config.n_obs_steps:
                # [B, n_obs_steps, 224, 224] -> [B, n_obs_steps, 1, 224, 224]
                target_mask = target_mask.unsqueeze(2)
        elif len(target_mask.shape) == 3:
            # [B, 224, 224] -> [B, 1, 224, 224]
            target_mask = target_mask.unsqueeze(1)

        # Ensure final mask is float32
        target_mask = target_mask.float()

        processed_nobs[self.config.target_mask_channel_name] = target_mask
        return processed_nobs

    def _prepare_vision_embeds(self, nobs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Process vision input with mask integration"""

        # Process mask input first
        processed_nobs = self._process_mask_input(nobs)

        if (
            self.config.use_target_mask
            and self.config.target_mask_channel_name in processed_nobs
        ):
            target_mask = processed_nobs[self.config.target_mask_channel_name]
            
            # Get the corresponding RGB image key for this specific mask
            rgb_key = self.config.target_mask_channel_name.replace("_masks", "")
            
            # Only process the RGB image that corresponds to this mask
            if rgb_key in processed_nobs:
                rgb = processed_nobs[rgb_key]
                
                if self.config.target_token_method == "enhanced_visual":
                    # channel concatenation for SPECIFIC RGB image only
                    if len(rgb.shape) == 5 and len(target_mask.shape) == 5:
                        # [B, T, 3, H, W] + [B, T, 1, H, W] -> [B, T, 4, H, W]
                        rgbm = torch.cat([rgb, target_mask], dim=2)
                        # then use 1x1 conv to convert to 3 channels for ViT
                        B, T, C, H, W = rgbm.shape
                        rgbm_flat = rgbm.view(B * T, C, H, W)
                        enhanced_rgb_flat = self.input_projector(rgbm_flat)
                        enhanced_rgb = enhanced_rgb_flat.view(B, T, 3, H, W)
                        # Only update the specific RGB image
                        processed_nobs[rgb_key] = enhanced_rgb
                    elif len(rgb.shape) == 4 and len(target_mask.shape) == 4:
                        # [B, 3, H, W] + [B, 1, H, W] -> [B, 4, H, W]
                        rgbm = torch.cat([rgb, target_mask], dim=1)
                        enhanced_rgb = self.input_projector(rgbm)
                        # Only update the specific RGB image
                        processed_nobs[rgb_key] = enhanced_rgb
                    
                elif self.config.target_token_method == "cross_attention":
                    # Cross-attention for SPECIFIC RGB image only
                    if len(rgb.shape) == 5 and len(target_mask.shape) == 5:
                        # Process all timesteps in one batch
                        B, T, C, H, W = rgb.shape
                        rgb_flat = rgb.view(B * T, C, H, W)  
                        mask_flat = target_mask.view(B * T, 1, H, W)  
                        
                        enhanced_rgb_flat = self.cross_attn_fusion(rgb_flat, mask_flat)
                        enhanced_rgb = enhanced_rgb_flat.view(B, T, C, H, W)
                        # Only update the specific RGB image
                        processed_nobs[rgb_key] = enhanced_rgb
                    elif len(rgb.shape) == 4 and len(target_mask.shape) == 4:
                        enhanced_rgb = self.cross_attn_fusion(rgb, target_mask)
                        # Only update the specific RGB image
                        processed_nobs[rgb_key] = enhanced_rgb
            
            # Remove mask from processed_nobs to avoid passing it to obs_encoder
            processed_nobs.pop(self.config.target_mask_channel_name, None)
            
            # Now process ALL images (enhanced + unchanged) with obs_encoder
            vision_embeds = self.obs_encoder(processed_nobs)
            
            if self.config.target_token_method == "mask_aware_cross_attention":
                # Convert 5D mask to 4D for tokenizer
                mask_4d = (
                    target_mask[:, -1] 
                    if len(target_mask.shape) == 5 
                    else target_mask
                )
                # Generate mask tokens and append to vision embeddings
                mask_tokens = self.mask_tokenizer(mask_4d)  # [B, 4, embed_dim]
                vision_embeds = torch.cat([vision_embeds, mask_tokens], dim=1)
                
                print(f"[DEBUG] Vision embeds shape after adding mask tokens: "
                      f"{vision_embeds.shape}")
                print(f"[DEBUG] Added {mask_tokens.shape[1]} mask tokens")
        else:
            # No mask processing, direct call to obs_encoder
            vision_embeds = self.obs_encoder(processed_nobs)

        # Standard dimension adjustment from original vit_dit_policy.py
        if len(vision_embeds.shape) == 2:
            vision_embeds = vision_embeds.unsqueeze(1)
        return vision_embeds

    def compute_loss(self, nbatch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute training loss with mask-aware processing"""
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
        )

        x_t = self.flow_matching_scheduler.add_noise(
            original_samples=x_1, noise=noise_perturbed, timesteps=timesteps
        )
        u_t = self.flow_matching_scheduler.get_target(
            original_samples=x_1,
            noise=noise,
        )

        t_discretized = (timesteps * self.num_timestep_buckets).long()
        action_features = self.action_encoder(x_t, t_discretized)

        if self.config.add_pos_embed:
            pos_ids = torch.arange(
                action_features.shape[1], dtype=torch.long, device=device
            )
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        state_features = self.state_encoder(nobs[OBS_STATE_PREFIX])
        sa_embs = torch.cat((state_features, action_features), dim=1)

        model_output = self.action_head(
            hidden_states=sa_embs,
            encoder_hidden_states=vision_embeds,
            encoder_attention_mask=None,
            timestep=t_discretized,
        )
        model_pred = self.action_decoder(model_output)
        v_t = model_pred[:, -nactions.shape[1] :]

        action_is_pad = nobs["action_is_pad"]
        in_episode_bound = (~action_is_pad).unsqueeze(-1)
        loss = F.mse_loss(u_t, v_t, reduction="none") * in_episode_bound
        in_episode_bound = in_episode_bound.expand_as(loss)
        loss = loss.sum() / in_episode_bound.sum()
        return loss

    @torch.no_grad()
    def predict_action(self, nobs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict actions with mask-aware processing"""
        vision_embeds = self._prepare_vision_embeds(nobs)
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
            t_cont = step / float(num_steps)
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
            sa_embs = torch.cat((state_features, action_features), dim=1)
            model_output = self.action_head(
                hidden_states=sa_embs,
                encoder_hidden_states=vision_embeds,
                encoder_attention_mask=None,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output)
            v_t = pred[:, -self.action_horizon :]
            x_t = self.flow_matching_scheduler.step(
                model_output=v_t,
                timestep=t_cont,
                sample=x_t,
            ).prev_sample
        return x_t


class DiffPoDiTMaskPolicy(PreTrainedPolicy):
    """
    Diffusion Policy using ViT+DiT with target mask support for multi-object grasping
    """

    config_class = DiffPoDiTMaskConfig
    name = "diffpo_dit_mask"

    def __init__(
        self,
        config: DiffPoDiTMaskConfig,
        dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.diffpo_model = DiffPoDiTMaskModel(
            shape_meta={**config.input_features, **config.output_features},
            config=config,
        )

        # Initialize the normalizer
        self.normalizer = LinearNormalizer()

        obs_encoder_params = sum(
            p.numel() for p in self.diffpo_model.obs_encoder.parameters()
        )
        dit_params = sum(p.numel() for p in self.diffpo_model.action_head.parameters())
        mask_params = 0
        if config.use_target_mask:
            if hasattr(self.diffpo_model, "input_projector"):
                mask_params += sum(
                    p.numel() for p in self.diffpo_model.input_projector.parameters()
                )
            if hasattr(self.diffpo_model, "target_encoder"):
                mask_params += sum(
                    p.numel() for p in self.diffpo_model.target_encoder.parameters()
                )
            if hasattr(self.diffpo_model, "mask_tokenizer"):
                mask_params += sum(
                    p.numel() for p in self.diffpo_model.mask_tokenizer.parameters()
                )
            if hasattr(self.diffpo_model, "hierarchical_encoder"):
                mask_params += sum(
                    p.numel()
                    for p in self.diffpo_model.hierarchical_encoder.parameters()
                )

        logging.info(
            f"Total parameters: {obs_encoder_params + dit_params + mask_params}"
        )
        logging.info(f"Obs encoder parameters: {obs_encoder_params}")
        logging.info(f"ActionDiT action head parameters: {dit_params}")
        logging.info(f"Mask processing parameters: {mask_params}")
        logging.info(f"Target mask method: {config.target_token_method}")

    def get_optim_params(self):
        """Get optimizer parameter groups with mask module support"""
        decay_parameters = get_parameter_names(
            model=self.diffpo_model, forbidden_layer_types=ALL_LAYERNORM_LAYERS
        )
        decay_parameters = [name for name in decay_parameters if "bias" not in name]

        optim_no_decay_group = {
            "params": [
                p
                for n, p in self.diffpo_model.named_parameters()
                if (
                    "obs_encoder" not in n
                    and n not in decay_parameters
                    and p.requires_grad
                )
            ],
            "weight_decay": 0.0,
        }
        optim_decay_group = {
            "params": [
                p
                for n, p in self.diffpo_model.named_parameters()
                if (
                    "obs_encoder" not in n and n in decay_parameters and p.requires_grad
                )
            ],
            "weight_decay": self.config.optimizer_weight_decay,
        }

        if self.config.optimizer_vision_lr is not None:
            # Use different learning rate for pretrained vision tower parameters
            vision_tower_decay_params = [
                p
                for n, p in self.diffpo_model.named_parameters()
                if (
                    p.requires_grad
                    and "obs_encoder" in n
                    and "key_model_map" in n
                    and n in decay_parameters
                )
            ]
            vision_tower_no_decay_params = [
                p
                for n, p in self.diffpo_model.named_parameters()
                if (
                    p.requires_grad
                    and "obs_encoder" in n
                    and "key_model_map" in n
                    and n not in decay_parameters
                )
            ]
            other_vision_decay_params = [
                p
                for n, p in self.diffpo_model.named_parameters()
                if (
                    p.requires_grad
                    and "obs_encoder" in n
                    and "key_model_map" not in n
                    and n in decay_parameters
                )
            ]
            other_vision_no_decay_params = [
                p
                for n, p in self.diffpo_model.named_parameters()
                if (
                    p.requires_grad
                    and "obs_encoder" in n
                    and "key_model_map" not in n
                    and n not in decay_parameters
                )
            ]

            optim_no_decay_group["params"].extend(other_vision_no_decay_params)
            optim_decay_group["params"].extend(other_vision_decay_params)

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
            optim_no_decay_group["params"].extend(
                [
                    p
                    for n, p in self.diffpo_model.named_parameters()
                    if (
                        "obs_encoder" in n
                        and p.requires_grad
                        and n not in decay_parameters
                    )
                ]
            )
            optim_decay_group["params"].extend(
                [
                    p
                    for n, p in self.diffpo_model.named_parameters()
                    if (
                        "obs_encoder" in n and p.requires_grad and n in decay_parameters
                    )
                ]
            )
            optimizer_grouped_parameters = [
                optim_no_decay_group,
                optim_decay_group,
            ]

        return optimizer_grouped_parameters

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, None]:
        """Run the batch through the model and compute the loss for training"""
        batch = self.normalizer.normalize(batch)
        loss = self.diffpo_model.compute_loss(batch)
        return loss, None

    @torch.no_grad
    def predict_action(self, batch: dict[str, torch.Tensor]) -> ActionPredictionOutput:
        """For inference - prediction action from observation with mask support"""
        batch = self.normalizer.normalize(batch)
        naction = self.diffpo_model.predict_action(batch)
        action = self.normalizer[ACTION].unnormalize(naction)
        return ActionPredictionOutput(action=action)

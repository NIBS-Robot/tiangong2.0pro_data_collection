# diffpo_gemma_double_kvcache_pi0style.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder import TimmObsEncoder
from policy_learning.pi0_refact.model.paligemma.gemma_action_expert_model import GemmaActionExpertModel
from policy_learning.pi0_refact.model.paligemma.paligemma_model import PaliGemmaWithExpertConfig
from robot_common.utils.utils_fn import format_big_number
from policy_learning.pi0_refact.utils import (
    make_att_2d_masks,
    create_sinusoidal_pos_embedding,
)
from policy_learning.policy.common.utils import (
    get_device_from_parameters, 
    get_dtype_from_parameters
)

from policy_learning.policy.diffpo.diffpo_config import DiffPoGemmaConfig
from robot_common.constants import ACTION
from .obs_kv_encoder import ObsKVEncoderModel, ObsKVEncoderConfig
import logging


class DiffPoGemmaModel(nn.Module):
    """
    - Step (A): obs => TimmObsEncoder => single prefix token => 
                "prefix_1d_pad, prefix_1d_att => prefix_2d => position_ids => ObsKVEncoder => prefix_kv"
      This replicates Pi0's "forward_vlm" idea but with a separate model so we don't reuse the same Expert.
    - Step (B): partial-noise actions => suffix tokens => 
                build 2D mask that merges prefix & suffix => position_ids offset => 
                Expert => velocity => MSE
    - The attention_mask and position_ids logic is exactly as pi0_flow_model does:
        prefix_pad = 1 => valid, prefix_att = 0 => no block
        suffix_pad = 1 => valid, suffix_att = [1,0,0,...]
        then convert to 2D with make_att_2d_masks and do position_ids = cumsum(...)-1
    """

    def __init__(self, shape_meta: dict, config: DiffPoGemmaConfig):
        super().__init__()
        self.config = config

        # 1) TimmObsEncoder => prefix embeddings
        self.obs_encoder = TimmObsEncoder(
            shape_meta=shape_meta,
            n_obs_steps=config.n_obs_steps,
            model_name=config.vision_backbone,
            pretrained=config.pretrained,
            use_group_norm=config.use_group_norm,
            vision_aggregation=config.vision_aggregation,
            feature_aggregation=config.feature_aggregation,
            downsample_ratio=config.downsample_ratio,
            share_rgb_model=config.share_rgb_model,
            feature_projection=config.feature_projection,
            image_embed_dims=config.image_embed_dims,
            lowdim_embed_dims=config.lowdim_embed_dims
        )

        # 2) "ObsKVEncoderModel" => 18-layer to produce prefix_kv 
        self.obs_kv_config = ObsKVEncoderConfig(
            hidden_size=512,     
            num_hidden_layers=18,
            num_attention_heads=8,
            intermediate_size=2048,
            head_dim=256,
        )
        self.obs_kv_encoder = ObsKVEncoderModel(self.obs_kv_config, attention_implementation="eager")

        # We'll project from TimmObsEncoder dimension => 1024
        obs_dim = int(self.obs_encoder.feature_dim[-1])
        self.obs_proj = nn.Linear(obs_dim, self.obs_kv_config.hidden_size)

        # 3) "Expert" => suffix pass
        #    We define a Pi0 config for the Expert portion
        pi0_cfg = PaliGemmaWithExpertConfig(
            attention_implementation="eager",
        )
        self.expert_model = GemmaActionExpertModel(config=pi0_cfg)
        # self.d_expert = pi0_cfg.gemma_expert_config.hidden_size
        # if self.d_expert != self.obs_kv_config.hidden_size:
        #     raise ValueError("ObsKVEncoder hidden_size != Expert hidden_size, mismatch")

        # 4) Suffix action in/out
        self.action_dim = shape_meta[ACTION]["shape"][0]
        self.proj_width = 1024
        self.action_in_proj = nn.Linear(self.action_dim, self.proj_width)
        self.action_out_proj = nn.Linear(self.proj_width, self.action_dim)

        # MLP time+action => (proj_width*2 -> proj_width)
        self.action_time_mlp_in = nn.Linear(self.proj_width * 2, self.proj_width)
        self.action_time_mlp_out = nn.Linear(self.proj_width, self.proj_width)

        # 5) Flow matching scheduler
        self.noise_scheduler = config.noise_scheduler.build()
        self.num_inference_steps = getattr(self.noise_scheduler, "num_inference_steps", 10)
        self.input_perturb = getattr(config, "input_perturb", 0.0)
        
        #logging
        obs_encoder_params = sum(p.numel() for p in self.obs_encoder.parameters())
        obs_kv_encoder_params = sum(p.numel() for p in self.obs_kv_encoder.parameters())
        expert_params = sum(p.numel() for p in self.expert_model.parameters())
        # plus the linear projections (action_in_proj, out_proj, etc.)
        other_params = sum(p.numel() for name, p in self.named_parameters()
                   if "obs_encoder" not in name and "obs_kv_encoder" not in name and "expert_model" not in name)

        total_params = obs_encoder_params + obs_kv_encoder_params + expert_params + other_params

        logging.info(f"[DiffPoGemmaModel] obs_encoder params: {format_big_number(obs_encoder_params)}")
        logging.info(f"[DiffPoGemmaModel] obs_kv_encoder params: {format_big_number(obs_kv_encoder_params)}")
        logging.info(f"[DiffPoGemmaModel] gemma_expert (suffix) params: {format_big_number(expert_params)}")
        logging.info(f"[DiffPoGemmaModel] other projections params: {format_big_number(other_params)}")
        logging.info(f"[DiffPoGemmaModel] Total model params: {format_big_number(total_params)}")

        

    def forward(self, batch: dict) -> torch.Tensor:
        """
        Return MSE flow matching loss
        """
        return self.compute_loss(batch)

    def compute_loss(self, nbatch: dict) -> torch.Tensor:
        """
        (A) prefix pass => prefix_kv
        (B) suffix pass => velocity => MSE
        replicate pi0_flow_model attention mask & position_ids logic
        """
        device = nbatch[next(iter(nbatch))].device

        # 1) ground-truth action
        actions = nbatch.pop(ACTION)  # (B, chunk_size, action_dim)
        B, chunk_size, A = actions.shape

        # 2) prefix embedding
        obs_feat = self.obs_encoder(nbatch)        # (B, obs_dim)
        obs_feat = self.obs_proj(obs_feat)         # (B, 1024)
        prefix_embs = obs_feat.unsqueeze(1)        # (B, 1, 1024)

        # 2a) prefix pad=1 => valid, prefix att=0 => no block
        prefix_pad = torch.ones((B, 1), dtype=torch.bool, device=device)
        prefix_att = torch.zeros((B, 1), dtype=torch.bool, device=device)
        # => 2D mask
        prefix_2d_mask = make_att_2d_masks(prefix_pad, prefix_att)
        # => position_ids
        prefix_pos_ids = torch.cumsum(prefix_pad, dim=1) - 1  # (B,1)

        # 3) "prefix pass" => obs_kv_encoder => prefix_kv
        prefix_out, prefix_kv = self.obs_kv_encoder.forward(
            input_embeds=prefix_embs.to(dtype=torch.float16),
            attention_mask=prefix_2d_mask,    # shape (B,1,1)
            position_ids=prefix_pos_ids,
            use_cache=True,
            fill_kv_cache=True,
            past_key_values=None
        )
        # prefix_out => (B,1,1024), prefix_kv => 18-layer dict

        # 4) partial noise
        noise = torch.randn_like(actions, device=device)
        timesteps = self.noise_scheduler.sample_timesteps(bsz=B, device=device)
        if self.input_perturb > 0:
            noise_perturbed = noise + self.input_perturb * torch.randn_like(noise, device=device)
        else:
            noise_perturbed = noise
        x_t = self.noise_scheduler.add_noise(actions, noise_perturbed, timesteps)
        # velocity target
        # pi0 code: u_t = (1 - flow_sig_min)* noise - actions
        flow_sig_min = getattr(self.noise_scheduler.config, "flow_sig_min", 0.0)
        v_target = (1 - flow_sig_min) * noise - actions

        # 5) suffix => time+action
        a_emb = self.action_in_proj(x_t)  # (B,chunk_size,proj_width)
        t_emb = create_sinusoidal_pos_embedding(
            timesteps, self.proj_width, min_period=4e-3, max_period=4.0, device=device
        ).to(dtype=a_emb.dtype)
        t_emb = t_emb.unsqueeze(1).expand(B, chunk_size, -1)
        fused = torch.cat([a_emb, t_emb], dim=-1)
        fused = self.action_time_mlp_in(fused)
        fused = F.silu(fused)
        fused = self.action_time_mlp_out(fused)
        suffix_embs = fused  # (B, chunk_size, proj_width)

        # 5a) pad=1 => valid for all suffix tokens
        suffix_pad = torch.ones((B, chunk_size), dtype=torch.bool, device=device)
        # pi0 sets the first suffix token att=1 => block, rest=0 => free
        if chunk_size > 0:
            att_list = [1] + [0] * (chunk_size - 1)
        else:
            att_list = []
        suffix_att_line = torch.tensor(att_list, dtype=torch.bool, device=device)
        suffix_att = suffix_att_line.unsqueeze(0).expand(B, chunk_size)
        # => 2D mask for suffix alone
        suffix_2d_mask = make_att_2d_masks(suffix_pad, suffix_att)  # shape (B, chunk_size, chunk_size)

        prefix_len = prefix_pad.shape[1]  # =1
        prefix_2d_block = torch.zeros((B, chunk_size, prefix_len), dtype=torch.bool, device=device)
        # final => cat on last dim
        full_att_2d = torch.cat([prefix_2d_block, suffix_2d_mask], dim=2)  # (B, chunk_size, 1+chunk_size)

        # position_ids => offset = sum(prefix_pad) => prefix_len
        prefix_offsets = prefix_pad.sum(dim=1, keepdim=True)  # shape (B,1)
        # suffix_pos = prefix_offsets + cumsum(suffix_pad)-1 => shape (B,chunk_size)
        suffix_pos = prefix_offsets + torch.cumsum(suffix_pad, dim=1) - 1

        # 6) suffix => expert => velocity
        suffix_out, _ = self.expert_model.forward(
            input_embeds=suffix_embs.to(dtype=torch.float16),
            attention_mask=full_att_2d,  # (B, chunk_size, prefix_len+chunk_size)
            position_ids=suffix_pos,     # (B, chunk_size)
            use_cache=True,
            fill_kv_cache=False,
            past_key_values=prefix_kv
        )
        suffix_out = suffix_out.to(torch.float32)
        # We want a final linear -> action space
        v_pred = self.action_out_proj(suffix_out)  # shape (B, chunk_size, action_dim)

        # 7) MSE
        loss = F.mse_loss(v_pred, v_target, reduction="mean")
        return loss

    @torch.no_grad()
    def predict_action(self, nbatch: dict) -> torch.Tensor:
        """
        Inference: 
          prefix pass once => prefix_kv
          repeated suffix passes => iterative update x_t
          replicate pi0's 'predict_action' & 'denoise_step'
        """
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)
        B = next(iter(nbatch.values())).shape[0]
        chunk_size = self.config.chunk_size

        # 1) prefix pass
        obs_feat = self.obs_encoder(nbatch)
        obs_feat = self.obs_proj(obs_feat)
        prefix_embs = obs_feat.unsqueeze(1)   # (B,1,1024)

        prefix_pad = torch.ones((B, 1), dtype=torch.bool, device=device)
        prefix_att = torch.zeros((B, 1), dtype=torch.bool, device=device)
        prefix_2d = make_att_2d_masks(prefix_pad, prefix_att)
        prefix_pos = torch.cumsum(prefix_pad, dim=1) - 1

        prefix_out, prefix_kv = self.obs_kv_encoder.forward(
            input_embeds=prefix_embs.to(dtype=torch.float16),
            attention_mask=prefix_2d,
            position_ids=prefix_pos,
            use_cache=True,
            fill_kv_cache=True,
            past_key_values=None
        )

        # x_t = random
        x_t = torch.randn((B, chunk_size, self.action_dim), device=device, dtype=dtype)
        # do euler steps from t=0...1
        steps = self.noise_scheduler.num_inference_steps
        dt = 1.0 / float(steps)
        for i in range(steps):
            t_scalar = dt * i
            v_pred = self._denoise_step(prefix_kv, x_t, t_scalar)
            x_t = self.noise_scheduler.step(
                model_output=v_pred,
                timestep=i,
                sample=x_t
            ).prev_sample
        return x_t

    def _denoise_step(
        self, 
        prefix_kv: torch.Tensor, 
        x_t: torch.Tensor, 
        time_scalar: float
    ) -> torch.Tensor:
        """
        Single suffix forward, replicating pi0_flow_model.denoise_step
        """
        B, chunk_size, _ = x_t.shape
        device = x_t.device
        dtype = x_t.dtype

        # embed suffix
        a_emb = self.action_in_proj(x_t)
        t_val = x_t.new_full((B, ), time_scalar)
        t_emb = create_sinusoidal_pos_embedding(
            t_val, self.proj_width, min_period=4e-3, max_period=4.0, device=device
        ).to(dtype=dtype)
        t_emb = t_emb.unsqueeze(1).expand(B, chunk_size, -1)
        fused = torch.cat([a_emb, t_emb], dim=-1)
        fused = self.action_time_mlp_in(fused)
        fused = F.silu(fused)
        fused = self.action_time_mlp_out(fused)

        # build 2D mask: 
        # suffix_pad => 1 => valid
        suffix_pad = torch.ones((B, chunk_size), dtype=torch.bool, device=device)
        # first token => att=1 => block, rest=0 => free (like pi0)
        if chunk_size > 0:
            att_list = [1] + [0] * (chunk_size - 1)
        else:
            att_list = []
        suffix_att_line = torch.tensor(att_list, dtype=torch.bool, device=device)
        suffix_att = suffix_att_line.unsqueeze(0).expand(B, chunk_size)
        suffix_2d_mask = make_att_2d_masks(suffix_pad, suffix_att)  # shape (B, chunk_size, chunk_size)

        # prefix length:
        prefix_len = prefix_kv[0]["key_states"].shape[1]  # number of prefix tokens
        # columns => prefix_len + chunk_size
        prefix_2d_block = torch.zeros((B, chunk_size, prefix_len), dtype=torch.bool, device=device)
        full_att_2d = torch.cat([prefix_2d_block, suffix_2d_mask], dim=2)

        # position_ids => offset = prefix_len + cumsum(suffix_pad)-1
        offset = torch.full((B, 1), prefix_len, dtype=torch.long, device=device)
        suffix_pos = offset + torch.cumsum(suffix_pad, dim=1) - 1

        # forward expert
        out, _ = self.expert_model.forward(
            input_embeds=fused.to(dtype=torch.float16),
            attention_mask=full_att_2d,
            position_ids=suffix_pos,
            use_cache=True,
            fill_kv_cache=False,
            past_key_values=prefix_kv
        )
        out = out.to(torch.float32)
        v_pred = self.action_out_proj(out)
        return v_pred

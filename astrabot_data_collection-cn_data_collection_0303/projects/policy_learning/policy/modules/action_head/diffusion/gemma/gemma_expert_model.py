"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-18 13:12:24
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-18 10:36:41
FilePath: /code/policy_learning_pipline/robot_learning/policy/action_head/gemma/gemma_action_expert_model.py
Description:
Gemma as action expert model for flow matching action diffusion.
TODO: This is experimental and not verified yet.
"""
from dataclasses import dataclass
import torch
from torch import nn
from transformers.models.gemma.modeling_gemma import GemmaForCausalLM
from policy_learning.pi0_refact.utils.flex_attention import flex_attention_forward
from transformers import GemmaConfig
from transformers.models.gemma.modeling_gemma import GemmaDecoderLayer
from typing import Dict
from policy_learning.policy.modules.module_config import ModuleConfig
# import logging


@ModuleConfig.register_subclass("action_gemma_expert")
@dataclass
class GemmaExpertConfig(ModuleConfig):
    # For the expert model.
    model_type = "gemma_expert"
    attention_implementation: str = "eager"
    # For the gemma model.
    attention_bias: bool = False
    attention_dropout: float = 0.0
    bos_token_id: int = 2
    eos_token_id: int = 1
    head_dim: int = 256
    hidden_act: str = "gelu_pytorch_tanh"
    hidden_activation: str = "gelu_pytorch_tanh"
    hidden_size: int = 1024  # hidden size of input embedding
    initializer_range: float = 0.02
    intermediate_size: int = 4096
    max_position_embeddings: int = 8192
    num_attention_heads: int = 8
    num_hidden_layers: int = 18
    num_key_value_heads: int = 1
    pad_token_id: int = 0
    rms_norm_eps: float = 1e-06
    rope_theta: float = 10000.0
    torch_dtype: str = "float32"
    transformers_version: str = "4.48.1"
    use_cache: bool = True
    vocab_size: int = 257152

    def build(self, **kwargs):
        self._update_config(**kwargs)
        return GemmaActionExpertModel(self)


def apply_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    max_wavelength: int = 10_000,
) -> torch.Tensor:
    """
    Applies RoPE positions [B, L] to x [B, L, H, D].
    """
    d_half = x.shape[-1] // 2
    device = x.device
    dtype = x.dtype
    x = x.to(torch.float32)

    freq_exponents = (2.0 / x.shape[-1]) * torch.arange(
        d_half, dtype=torch.float32, device=device
    )
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(
        torch.float32
    )

    radians = radians[..., None, :]

    sin = torch.sin(radians)  # .to(dtype=dtype)
    cos = torch.cos(radians)  # .to(dtype=dtype)

    x1, x2 = x.split(d_half, dim=-1)
    res = torch.empty_like(x)
    res[..., :d_half] = x1 * cos - x2 * sin
    res[..., d_half:] = x2 * cos + x1 * sin

    return res.to(dtype)


class GemmaActionExpertModel(nn.Module):
    def __init__(self, config: GemmaExpertConfig):
        super().__init__()
        # self.config = config
        self.gemma_config = GemmaConfig(
            model_type="gemma",
            attention_bias=config.attention_bias,
            attention_dropout=config.attention_dropout,
            bos_token_id=config.bos_token_id,
            eos_token_id=config.eos_token_id,
            head_dim=config.head_dim,
            hidden_act=config.hidden_act,
            hidden_activation=config.hidden_activation,
            hidden_size=config.hidden_size,  # hidden size of input embedding
            initializer_range=config.initializer_range,
            intermediate_size=config.intermediate_size,
            max_position_embeddings=config.max_position_embeddings,
            num_attention_heads=config.num_attention_heads,
            num_hidden_layers=config.num_hidden_layers,
            num_key_value_heads=config.num_key_value_heads,
            pad_token_id=config.pad_token_id,
            rms_norm_eps=config.rms_norm_eps,
            rope_theta=config.rope_theta,
            torch_dtype=config.torch_dtype,
            transformers_version=config.transformers_version,
            use_cache=config.use_cache,
            vocab_size=config.vocab_size,
        )
        self.model = GemmaForCausalLM(config=self.gemma_config)
        self.model.model.embed_tokens = None

        # Project to bfloat16 as per pi0's implementation.
        params_to_change_dtype = [
            "language_model.model.layers",
            "model.layers",
            "vision_tower",
            "multi_modal",
        ]
        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_change_dtype):
                param.data = param.data.to(dtype=torch.bfloat16)

        match config.attention_implementation:
            case "eager":
                self.attention_forward = self.eager_attention_forward
            case "flex":
                self.attention_forward = flex_attention_forward

    def single_layer_forward(
        self,
        layer_idx: int,
        input_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        q_position_ids: torch.Tensor | None = None,
        k_cache: Dict[str, torch.Tensor] | None = None,
        v_cache: Dict[str, torch.Tensor] | None = None,
        q_cache: Dict[str, torch.Tensor] | None = None,
    ):
        """
        This function is used to forward a single layer of the model.

        If cross-attn output for the precedent encoder / vlm layers is needed,
        call this function with q_cache input presented instead of using the default forward method.

        Returns:
            out_emb: The output embedding of the layer.
            attn_out: The output of the cross-attention layer for the precedent encoder / vlm layers.
                This is used during training phase for models with q_cache input presented.
        """
        batch_size = input_embeds.shape[0]
        expert_embed_length = input_embeds.shape[1]
        layer: GemmaDecoderLayer = self.model.model.layers[layer_idx]
        # LayerNorm before attention
        x = layer.input_layernorm(input_embeds)  # shape: [B, L, D]

        # MHA / MQA QKV projection
        input_shape = x.shape[:-1]  # shape: [B, L]
        shape = (
            *input_shape,  # shape: [B, L]
            -1,
            self.gemma_config.head_dim,
        )  # shape: [..., num_heads, head_dim]

        # Multi-head QKV projection
        x = x.to(dtype=torch.bfloat16)
        q = layer.self_attn.q_proj(x).view(shape)  # shape: [B, L, num_attn_heads, head_dim]
        k = layer.self_attn.k_proj(x).view(shape)  # shape: [B, L, num_kv_heads, head_dim]
        v = layer.self_attn.v_proj(x).view(shape)  # shape: [B, L, num_kv_heads, head_dim]
        

        # logging.info(f"action_head q shape: {q.shape}")
        # logging.info(f"action_head k shape: {k.shape}")
        # logging.info(f"action_head v shape: {v.shape}")
        # print(f"k_cache shape: {k_cache.shape}")
        # print(f"v_cache shape: {v_cache.shape}")

        # # Handle past_key_values
        assert k_cache is not None and v_cache is not None, \
            "k_cache and v_cache must be provided"
        k = torch.cat(
            [k_cache, k], dim=1
        )  # [B, L_total, H, D_head]
        v = torch.cat(
            [v_cache, v], dim=1
        )  # [B, L_total, H, D_head]
        if q_cache is not None:
            # This is for decoder-only models during training phase,
            # where we are doing cross-attention with the qkv from the previous vlm layers.
            q = torch.cat(
                [q_cache, q], dim=1
            )  # [B, L_total, H, D_head]
            q = apply_rope(q, position_ids)  # shape: [B, L, H, D]
        else:
            assert q_position_ids is not None, "q_position_ids must be provided"
            q = apply_rope(q, q_position_ids)  # shape: [B, L, H, D]
        k = apply_rope(k, position_ids)  # shape: [B, L, H, D]

        attn_out = self.attention_forward(
            attention_mask=attention_mask,
            batch_size=batch_size,
            head_dim=self.gemma_config.head_dim,
            query_states=q,
            key_states=k,
            value_states=v,
        )
        # logging.info(f"attn_out shape: {attn_out.shape}")
        # attn_out = attn_out.to(dtype=torch.bfloat16)

        # Project attention output to output dimension
        proj_dtype = layer.self_attn.o_proj.weight.dtype
        if attn_out.dtype != proj_dtype:
            attn_out = attn_out.to(proj_dtype)
        out_emb = layer.self_attn.o_proj(attn_out[:, -expert_embed_length:, ...])

        # Add & Norm (residual connection)
        out_emb += input_embeds
        residual = out_emb.clone()

        # Feed-forward block
        out_emb = layer.post_attention_layernorm(out_emb)
        out_emb = layer.mlp(out_emb)
        out_emb += residual

        input_embeds = out_emb
        return out_emb, attn_out[:, :-expert_embed_length, ...]

    def forward(
        self,
        input_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        q_position_ids: torch.Tensor | None = None,
        layered_kv_cache: Dict[int, Dict[str, torch.Tensor]] | None = None,
        uniform_kv_cache: Dict[str, torch.Tensor] | None = None,
    ):
        """
        The layered_kv_cache and uniform_kv_cache are used
        to differentiate between encoder-decoder and decoder-only models.

        For pi0-like models, the kv_cache is layer-specific as it has a decoder-only structure.
        When using for encoder-decoder models like diffpo, the kv_cache is the same across layers.
        """
        assert not (layered_kv_cache is not None and uniform_kv_cache is not None), \
            "Only one of layered_kv_cache or uniform_kv_cache should be provided"
        for layer_idx in range(self.gemma_config.num_hidden_layers):
            if uniform_kv_cache is not None:
                k_cache = uniform_kv_cache["key_states"]
                v_cache = uniform_kv_cache["value_states"]
                # q cache here might be None for encoder-decoder models
                # For decoder-only models, q_cache is not None
                q_cache = uniform_kv_cache.get("query_states", None)
            elif layered_kv_cache is not None:
                this_layer_cache = layered_kv_cache[layer_idx]
                k_cache = this_layer_cache["key_states"]
                v_cache = this_layer_cache["value_states"]
                q_cache = this_layer_cache.get("query_states", None)
            else:
                raise ValueError("No kv_cache provided")
            out_emb, _ = self.single_layer_forward(
                layer_idx=layer_idx,
                input_embeds=input_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                q_position_ids=q_position_ids,
                k_cache=k_cache,
                v_cache=v_cache,
                q_cache=q_cache
            )
            input_embeds = out_emb
        return out_emb

    def eager_attention_forward(
        self,
        attention_mask: torch.Tensor,
        batch_size: int,
        head_dim: int,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ):
        num_att_heads = self.gemma_config.num_attention_heads
        num_key_value_heads = self.gemma_config.num_key_value_heads
        num_key_value_groups = num_att_heads // num_key_value_heads

        # query_states: batch_size, sequence_length, num_att_head, head_dim
        # key_states: batch_size, sequence_length, num_key_value_head, head_dim
        # value_states: batch_size, sequence_length, num_key_value_head, head_dim
        sequence_length = key_states.shape[1]

        key_states = key_states[:, :, :, None, :].expand(
            batch_size,
            sequence_length,
            num_key_value_heads,
            num_key_value_groups,
            head_dim,
        )
        key_states = key_states.reshape(
            batch_size,
            sequence_length,
            num_key_value_heads * num_key_value_groups,
            head_dim,
        )

        value_states = value_states[:, :, :, None, :].expand(
            batch_size,
            sequence_length,
            num_key_value_heads,
            num_key_value_groups,
            head_dim,
        )
        value_states = value_states.reshape(
            batch_size,
            sequence_length,
            num_key_value_heads * num_key_value_groups,
            head_dim,
        )

        # Attention here is upcasted to float32 to match the original eager implementation.

        query_states = query_states.to(dtype=torch.float32)
        key_states = key_states.to(dtype=torch.float32)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        att_weights = torch.matmul(query_states, key_states.transpose(2, 3))
        att_weights *= head_dim**-0.5
        big_neg = -2.3819763e38  # See gemma/modules.py

        masked_att_weights = torch.where(
            attention_mask[:, None, :, :], att_weights, big_neg
        )

        probs = nn.functional.softmax(masked_att_weights, dim=-1)
        probs = probs.to(dtype=value_states.dtype)

        # probs: batch_size, num_key_value_head, num_att_head, sequence_length, sequence_length
        # value_states: batch_size, sequence_length, num_att_heads, head_dim

        att_output = torch.matmul(probs, value_states.permute(0, 2, 1, 3))

        att_output = att_output.permute(0, 2, 1, 3)
        # we use -1 because sequence length can change
        att_output = att_output.reshape(
            batch_size, -1, num_key_value_heads * num_key_value_groups * head_dim
        )

        return att_output

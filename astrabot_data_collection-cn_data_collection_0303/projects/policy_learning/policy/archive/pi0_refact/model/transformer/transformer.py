# transformer/transformer.py
from typing import Tuple, Optional

import torch
from torch import nn
from policy_learning.pi0_refact.utils.pi0_utils import apply_rope


def run_transformer_forward(
    model: nn.Module,
    input_embeds: torch.FloatTensor,  # shape: [B, L, D]- batch_size x seq_len x embedding_dim
    attention_mask: torch.Tensor,
    position_ids: torch.LongTensor,
    head_dim: int,  # dimension per attention head
    num_layers: int,  # number of transformer layers
    use_cache: bool,
    fill_kv_cache: bool,
    past_key_values: Optional[
        dict
    ] = None,  # Optional[Dict[layer_idx, {"key_states": ..., "value_states": ...}]]
    atten: Optional[callable] = None,
) -> Tuple[torch.FloatTensor, dict]:
    """
    Runs a Transformer forward pass (shared for VLM and Action Expert).
    Args:
        model (nn.Module): The transformer backbone (either VLM or Action Expert).
        input_embeds (torch.FloatTensor): Input embeddings. Shape: [B, L, D]
        attention_mask (torch.BoolTensor): Attention mask.
        position_ids (torch.LongTensor): Positional IDs.
        head_dim (int): Head dimension for attention.
        num_layers (int): Number of transformer layers.
        use_cache (bool): Whether to use kv cache.
        fill_kv_cache (bool): Whether to fill new kv cache.
        past_key_values (Optional[dict]): Cache for key/value pairs.

    Returns:
        output: Final layer output embeddings. Shape: [B, L, D]
        past_key_values: Updated cache if use_cache is True.
    """
    batch_size = input_embeds.shape[0]

    for layer_idx in range(num_layers):
        layer = model.layers[layer_idx]
        # LayerNorm before attention
        x = layer.input_layernorm(input_embeds)  # shape: [B, L, D]

        # Prepare for multi-head QKV projection
        input_shape = x.shape[:-1]  # shape: [B, L]
        shape = (*input_shape, -1, layer.self_attn.head_dim)  # shape: [B, L, H, D]

        # Multi-head QKV projection
        x = x.to(dtype=torch.bfloat16)
        q = layer.self_attn.q_proj(x).view(shape)  # shape: [B, L, H, D]
        k = layer.self_attn.k_proj(x).view(shape)  # shape: [B, L, H, D]
        v = layer.self_attn.v_proj(x).view(shape)  # shape: [B, L, H, D]

        # Apply RoPE to query and key for positional encoding
        q = apply_rope(q, position_ids)  # shape: [B, L, H, D]
        k = apply_rope(k, position_ids)  # shape: [B, L, H, D]

        # # Handle past_key_values
        if use_cache:
            if past_key_values is None:
                past_key_values = {}
            if fill_kv_cache:
                past_key_values[layer_idx] = {"key_states": k, "value_states": v}
            else:
                k = torch.cat(
                    [past_key_values[layer_idx]["key_states"], k], dim=1
                )  # [B, L_total, H, D_head]
                v = torch.cat([past_key_values[layer_idx]["value_states"], v], dim=1)

        # import logging
        # logging.info(f"attention_mask: {attention_mask.shape}")
        # logging.info(f"q: {q.shape}")
        # logging.info(f"k: {k.shape}")
        # logging.info(f"v: {v.shape}")
        # Compute attention output
        attn_out = atten(attention_mask, batch_size, head_dim, q, k, v)
        attn_out = attn_out.to(dtype=torch.bfloat16)

        # Project attention output to output dimension
        proj_dtype = layer.self_attn.o_proj.weight.dtype
        if attn_out.dtype != proj_dtype:
            attn_out = attn_out.to(proj_dtype)
        attn_out = layer.self_attn.o_proj(attn_out)

        # Add & Norm (residual connection)
        attn_out += input_embeds
        residual = attn_out.clone()

        # Feed-forward block
        attn_out = layer.post_attention_layernorm(attn_out)
        attn_out = layer.mlp(attn_out)
        attn_out += residual

        input_embeds = attn_out

    out = model.norm(input_embeds)  # [B, L, D]
    return out, past_key_values

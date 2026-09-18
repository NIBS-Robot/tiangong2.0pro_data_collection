# obs_kv_encoder.py

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from transformers.models.gemma.modeling_gemma import GemmaForCausalLM
from policy_learning.pi0_refact.model.transformer.transformer import run_transformer_forward
from policy_learning.pi0_refact.utils.flex_attention import flex_attention_forward
from transformers.models.auto import CONFIG_MAPPING


class ObsKVEncoderConfig(PretrainedConfig):
    model_type = "GemmaObsKVEncoder"

    def __init__(
        self,
        hidden_size=1024,
        num_hidden_layers=18,
        num_attention_heads=8,
        intermediate_size=4096,
        head_dim=256,
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        hidden_act="gelu_pytorch_tanh",
        **kwargs
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.attention_dropout = attention_dropout
        self.hidden_act = hidden_act
        
        self.gemma_config = CONFIG_MAPPING["gemma"](
            attention_bias=False,
            attention_dropout=self.attention_dropout,
            bos_token_id=2,
            eos_token_id=1,
            head_dim=self.head_dim,
            hidden_act=self.hidden_act,
            hidden_activation="gelu_pytorch_tanh",
            hidden_size=self.hidden_size,
            initializer_range=0.02,
            intermediate_size=self.intermediate_size,
            max_position_embeddings=8192,
            model_type="gemma",
            num_attention_heads=self.num_attention_heads,
            num_hidden_layers=self.num_hidden_layers,
            num_key_value_heads=1,
            pad_token_id=0,
            rms_norm_eps=self.rms_norm_eps,
            rope_theta=10000.0,
            torch_dtype="float32",
            transformers_version="4.48.1",
            use_cache=True,
            vocab_size=257152,
        )

class ObsKVEncoderModel(nn.Module):
    """
    A minimal 18-layer Gemma-like model that:
      (B, prefix_len, hidden_size) -> prefix_out, prefix_kv
    We pass `use_cache=True, fill_kv_cache=True` to store K/V states for each layer.
    """
    def __init__(self, config: ObsKVEncoderConfig, attention_implementation="eager"):
        super().__init__()
        self.config = config.gemma_config
        self.attention_implementation = attention_implementation
        # We'll create a "GemmaForCausalLM" but ignore the embed_tokens 
        base_model = GemmaForCausalLM(self.config)
        self.model = base_model.model
        self.model.embed_tokens = None
        params_to_change_dtype = [
            "language_model.model.layers",
            "model.layers", 
            "vision_tower",
            "multi_modal",
        ]
        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_change_dtype):
                param.data = param.data.to(dtype=torch.bfloat16)

    def forward(
        self,
        input_embeds: torch.Tensor,    # (B, prefix_len, hidden_size)
        attention_mask: torch.Tensor,  # (B, prefix_len, prefix_len), True => block
        position_ids: torch.Tensor,    # (B, prefix_len)
        use_cache: bool = True,
        fill_kv_cache: bool = True,
        past_key_values=None,
    ):
        if self.attention_implementation == "flex":
            atten_fn = flex_attention_forward
        elif self.attention_implementation == "eager":
            atten_fn = self.eager_attention_forward
        else:
            raise ValueError(f"Invalid attention implementation: {self.attention_implementation}")

        out, kv = run_transformer_forward(
            model=self.model,
            input_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            head_dim=self.config.head_dim,
            num_layers=self.config.num_hidden_layers,
            use_cache=use_cache,
            fill_kv_cache=fill_kv_cache,
            past_key_values=past_key_values,
            atten=atten_fn
        )
        # out => (B, prefix_len, hidden_size)
        return out, kv
    
    def eager_attention_forward(
        self, attention_mask, batch_size, head_dim, query_states, key_states, value_states
    ):
        num_att_heads = self.config.num_attention_heads
        num_key_value_heads = self.config.num_key_value_heads
        num_key_value_groups = num_att_heads // num_key_value_heads

        # query_states: batch_size, sequence_length, num_att_head, head_dim
        # key_states: batch_size, sequence_length, num_key_value_head, head_dim
        # value_states: batch_size, sequence_length, num_key_value_head, head_dim
        sequence_length = key_states.shape[1]

        key_states = key_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        key_states = key_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        value_states = value_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        value_states = value_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        # Attention here is upcasted to float32 to match the original eager implementation.

        query_states = query_states.to(dtype=torch.float32)
        key_states = key_states.to(dtype=torch.float32)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        att_weights = torch.matmul(query_states, key_states.transpose(2, 3))
        att_weights *= head_dim**-0.5
        big_neg = -2.3819763e38  # See gemma/modules.py

        masked_att_weights = torch.where(attention_mask[:, None, :, :], att_weights, big_neg)

        probs = nn.functional.softmax(masked_att_weights, dim=-1)
        probs = probs.to(dtype=value_states.dtype)

        # probs: batch_size, num_key_value_head, num_att_head, sequence_length, sequence_length
        # value_states: batch_size, sequence_length, num_att_heads, head_dim

        att_output = torch.matmul(probs, value_states.permute(0, 2, 1, 3))

        att_output = att_output.permute(0, 2, 1, 3)
        # we use -1 because sequence length can change
        att_output = att_output.reshape(batch_size, -1, num_key_value_heads * num_key_value_groups * head_dim)

        return att_output

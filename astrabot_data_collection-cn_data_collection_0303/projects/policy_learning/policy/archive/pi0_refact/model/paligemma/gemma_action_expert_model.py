### gemma_action_expert_model.py

import torch
from torch import nn
from transformers.models.gemma.modeling_gemma import GemmaForCausalLM
from policy_learning.pi0_refact.model.transformer.transformer import (
    run_transformer_forward,
)


class GemmaActionExpertModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = GemmaForCausalLM(config=config.gemma_expert_config)
        self.model.model.embed_tokens = None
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
        input_embeds,
        attention_mask,
        position_ids,
        use_cache=False,
        fill_kv_cache=False,
        past_key_values=None,
        atten=None,
    ):
        model = self.model.model
        if atten is None:
            atten = self.eager_attention_forward
        return run_transformer_forward(
            model=model,
            input_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            head_dim=self.config.paligemma_config.text_config.head_dim,
            num_layers=self.config.paligemma_config.text_config.num_hidden_layers,
            use_cache=use_cache,
            fill_kv_cache=fill_kv_cache,
            past_key_values=past_key_values,
            atte=atten,
        )

    def eager_attention_forward(
        self,
        attention_mask,
        batch_size,
        head_dim,
        query_states,
        key_states,
        value_states,
    ):
        num_att_heads = self.config.gemma_expert_config.num_attention_heads
        num_key_value_heads = self.config.gemma_expert_config.num_key_value_heads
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

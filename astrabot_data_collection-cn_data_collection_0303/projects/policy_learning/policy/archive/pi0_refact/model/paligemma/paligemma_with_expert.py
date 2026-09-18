### pali_gemma_expert_wrapper.py
from typing import List, Optional, Union

import torch
import torch.version
from pytest import Cache
from torch import nn
from policy_learning.pi0_refact.model.paligemma.paligemma_model import (
    PaliGemmaWithExpertConfig,
)
from policy_learning.pi0_refact.model.paligemma.paligemma_vlm_model import (
    PaliGemmaVLMModel,
)
from policy_learning.pi0_refact.model.paligemma.gemma_action_expert_model import (
    GemmaActionExpertModel,
)
from policy_learning.pi0_refact.utils.flex_attention import flex_attention_forward


class PaliGemmaWithExpertModel(nn.Module):
    def __init__(self, config: PaliGemmaWithExpertConfig):
        super().__init__()
        self.config = config
        self.vlm = PaliGemmaVLMModel(config=config)
        self.expert = GemmaActionExpertModel(config=config)
        self.attention_implementation = self.get_attention_interface()

        self.to_bfloat16_like_physical_intelligence()
        self.set_requires_grad()

    def set_requires_grad(self):
        if self.config.freeze_vision_encoder:
            self.vlm.model.vision_tower.eval()
            for params in self.vlm.model.vision_tower.parameters():
                params.requires_grad = False

        if self.config.train_expert_only:
            self.vlm.model.eval()
            for params in self.vlm.model.parameters():
                params.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.freeze_vision_encoder:
            self.vlm.model.vision_tower.eval()
        if self.config.train_expert_only:
            self.vlm.model.eval()

    def to_bfloat16_like_physical_intelligence(self):
        self.vlm.model = self.vlm.model.to(dtype=torch.bfloat16)

        params_to_change_dtype = [
            "language_model.model.layers",
            "model.layers",
            "vision_tower",
            "multi_modal",
        ]
        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_change_dtype):
                param.data = param.data.to(dtype=torch.bfloat16)

    def embed_image(self, image: torch.Tensor):
        return self.vlm.embed_image(image)

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.vlm.embed_language_tokens(tokens)

    def forward_vlm(
        self,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[List[torch.FloatTensor], Cache]] = None,
        inputs_embeds: torch.FloatTensor = None,
        use_cache: Optional[bool] = None,
    ):
        return self.vlm.forward(
            inputs_embeds,
            attention_mask,
            position_ids,
            use_cache=True,
            fill_kv_cache=True,
            past_key_values=past_key_values,
            atten=self.attention_implementation,
        )

    def forward_expert(
        self,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[List[torch.FloatTensor], Cache]] = None,
        inputs_embeds: torch.FloatTensor = None,
        use_cache: Optional[bool] = None,
    ):
        return self.expert.forward(
            inputs_embeds,
            attention_mask,
            position_ids,
            use_cache=True,
            fill_kv_cache=False,
            past_key_values=past_key_values,
            atten=self.attention_implementation,
        )

    def forward_both(
        self,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: List[torch.FloatTensor] = None,
    ):
        """
        Modular forward method to separately handle VLM and Expert.

        Args:
            attention_mask: Full 2D attention mask for both parts [B, L, L].
            position_ids: Shared positional encoding [B, L].
            inputs_embeds: [prefix_embs, suffix_embs], each of shape [B, L_prefix/L_suffix, D]
            use_cache: Whether to use KV cache.

        Returns:
            Tuple of outputs and expert KV cache.
        """
        prefix_embs, suffix_embs = inputs_embeds
        batch_size, prefix_len, _ = prefix_embs.shape
        suffix_len = suffix_embs.shape[1]

        # VLM forward
        vlm_output, kv_cache = self.forward_vlm(
            inputs_embeds=prefix_embs,
            attention_mask=attention_mask[:, :prefix_len, :prefix_len],
            position_ids=position_ids[:, :prefix_len],
            past_key_values=None,
        )
        # logging.info(f"kv_cache: {kv_cache[0]['key_states'].shape}")
        # logging.info(f"kv_cache: {kv_cache[0]['value_states'].shape}")
        expert_output, _ = self.forward_expert(
            inputs_embeds=suffix_embs,
            attention_mask=attention_mask[:, prefix_len:, : prefix_len + suffix_len],
            position_ids=position_ids[:, prefix_len:],
            past_key_values=kv_cache,
        )

        return [vlm_output, expert_output], kv_cache

    def get_attention_interface(self):
        if self.config.attention_implementation == "fa2":
            attention_interface = self.flash_attention_forward
        elif self.config.attention_implementation == "flex":
            attention_interface = flex_attention_forward
        else:
            attention_interface = self.eager_attention_forward
        return attention_interface

    def flash_attention_forward(
        self,
        attention_mask,
        batch_size,
        head_dim,
        query_states,
        key_states,
        value_states,
    ):
        raise NotImplementedError("FA2 is not implemented (yet)")

    def eager_attention_forward(
        self,
        attention_mask,
        batch_size,
        head_dim,
        query_states,
        key_states,
        value_states,
    ):
        num_att_heads = self.config.paligemma_config.text_config.num_attention_heads
        num_key_value_heads = (
            self.config.paligemma_config.text_config.num_key_value_heads
        )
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

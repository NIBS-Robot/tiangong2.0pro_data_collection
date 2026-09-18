### paligemma_vlm_model.py

import torch
from torch import nn
from transformers.models.paligemma.modeling_paligemma import (
    PaliGemmaForConditionalGeneration,
)
from policy_learning.pi0_refact.model.transformer.transformer import (
    run_transformer_forward,
)


class PaliGemmaVLMModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = PaliGemmaForConditionalGeneration(config=config.paligemma_config)

    def embed_image(self, image: torch.Tensor):
        return self.model.get_image_features(image)

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.model.language_model.model.embed_tokens(tokens)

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
        model = self.model.language_model.model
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
            atten=atten,
        )

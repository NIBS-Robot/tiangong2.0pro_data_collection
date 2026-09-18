'''
Author: Si-Yuan Huang
Date: 2025-04-20
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-16 17:29:18
FilePath: /code_new/projects/policy_learning/policy/modules/language/llama/llama_backbone.py
Description: LLAMA backbone wrapper.
'''

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Dict, List, Tuple
from robot_common.constants import PROMPT_PREFIX
from transformers import AutoTokenizer, LlamaModel
from policy_learning.policy.modules.module_config import ModuleConfig
from policy_learning.policy.modules.language.utils.embedding_cache import (
    EmbedCache
)


# specify the hidden size of the model.
MODEL_NAME_TO_HIDDEN_SIZE = {
    "meta-llama/Llama-3.2-1B": 2048,
}


@ModuleConfig.register_subclass("llm_llama")
@dataclass
class LlamaEncoderConfig(ModuleConfig):
    """
    Configuration for the LlamaEncoder.
    """
    model_name: str = "meta-llama/Llama-3.2-1B"
    cache_dir: str | None = None  # For embedding caching, not in use.
    output_projection_dim: int | None = None
    use_offload_folder: str | None = None
    llama_model_kwargs: Dict | None = None
    tokenizer_max_length: int = 1024
    tune_llm: bool = False
    model_dtype: str = "float32"

    def build(self, **kwargs) -> "LlamaEncoder":
        self._update_config(**kwargs)
        return LlamaEncoder(config=self)


class LlamaEncoder(nn.Module):
    available_models = list(MODEL_NAME_TO_HIDDEN_SIZE.keys())

    def __init__(
        self,
        config: LlamaEncoderConfig,
    ):
        super().__init__()
        self.config = config
        self.torch_dtype = config.model_dtype or torch.bfloat16

        self.lang_embed_cache = None
        if config.cache_dir is not None:
            self.lang_embed_cache = EmbedCache(cache_dir=config.cache_dir)

        if config.llama_model_kwargs is None:
            config.llama_model_kwargs = {
                "low_cpu_mem_usage": True,
                "torch_dtype": self.torch_dtype,
            }

        assert config.model_name in self.available_models
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=config.model_name,
            model_max_length=config.tokenizer_max_length,
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        self.model = LlamaModel.from_pretrained(
            pretrained_model_name_or_path=config.model_name,
            **config.llama_model_kwargs,
        )
        
        self.output_proj = nn.Identity()
        if self.config.output_projection_dim is not None\
                and self.config.output_projection_dim != MODEL_NAME_TO_HIDDEN_SIZE[config.model_name]:
            print("Creating output projection.")
            hidden_size = MODEL_NAME_TO_HIDDEN_SIZE[config.model_name]
            if hidden_size != self.config.output_projection_dim:
                self.output_proj = nn.Linear(hidden_size, self.config.output_projection_dim)
                nn.init.xavier_uniform_(self.output_proj.weight)
                nn.init.zeros_(self.output_proj.bias)
        
        self.output_proj_dtype = next(self.output_proj.parameters()).dtype
        self.model_max_length = config.tokenizer_max_length
        self.set_trainable_parameters(config.tune_llm)

    def set_trainable_parameters(self, tune_llm: bool):
        if not tune_llm:
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.config.tune_llm:
            self.model.eval()

    def forward(
        self,
        batch: Dict[str, torch.Tensor | List[str]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.get_text_embeddings(batch[PROMPT_PREFIX])

    def get_text_embeddings(
        self,
        texts: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        text_tokens_and_mask = self.tokenizer(
            texts,
            max_length=self.model_max_length,
            padding="longest",
            truncation=True,
            return_attention_mask=True,
            add_special_tokens=True,
            return_tensors="pt",
        )

        input_ids = text_tokens_and_mask["input_ids"].to(self.model.device)
        attention_mask = text_tokens_and_mask["attention_mask"].to(self.model.device)

        text_encoder_embs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        
        if text_encoder_embs.dtype != self.output_proj_dtype:
            text_encoder_embs = text_encoder_embs.to(dtype=self.output_proj_dtype)
        text_encoder_embs = self.output_proj(text_encoder_embs)
        attention_mask = attention_mask.to(dtype=torch.bool)
        
        return text_encoder_embs, attention_mask

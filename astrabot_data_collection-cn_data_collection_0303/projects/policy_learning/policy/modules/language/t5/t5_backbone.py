'''
Author: Si-Yuan Huang
Date: 2025-04-19 00:38:38
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-20 13:53:10
FilePath: /code/projects/robot_learning/robot_learning/policy/modules/language/t5/t5_backbone.py
Description: 

'''
from policy_learning.policy.modules.module_config import ModuleConfig
from dataclasses import dataclass
import torch
import torch.nn as nn
from transformers import AutoTokenizer, T5EncoderModel
from policy_learning.policy.modules.language.utils.embedding_cache import (
    EmbedCache
)
from typing import Dict, List, Tuple
from robot_common.constants import PROMPT_PREFIX


MODEL_NAME_TO_HIDDEN_SIZE = {
    "google/t5-v1_1-xxl": 1024,
    "google/t5-v1_1-base": 768,
    "google/t5-efficient-base": 768,
    "google/t5-v1_1-large": 1024,
    "google/t5-efficient-large": 1024,
    "google/t5-v1_1-xl": 2048,
    "google/t5-efficient-xl": 1024,
}


@ModuleConfig.register_subclass("llm_t5")
@dataclass
class T5EncoderConfig(ModuleConfig):
    """
    Configuration for the T5Embedder.
    """
    model_name: str = "google/t5-efficient-large"
    cache_dir: str | None = None  # For embedding caching.
    output_projection_dim: int | None = None
    use_offload_folder: str | None = None
    t5_model_kwargs: Dict | None = None
    tokenizer_max_length: int = 1024
    tune_llm: bool = False
    model_dtype: str = "bfloat16"

    def build(self, **kwargs) -> "T5Encoder":
        self._update_config(**kwargs)
        return T5Encoder(config=self)


class T5Encoder(nn.Module):
    available_models = list(MODEL_NAME_TO_HIDDEN_SIZE.keys())

    def __init__(
        self,
        config: T5EncoderConfig,
    ):
        super().__init__()
        self.config = config
        # self.device = torch.device(config.device)
        self.torch_dtype = config.model_dtype or torch.bfloat16

        self.lang_embed_cache = None
        if config.cache_dir is not None:
            self.lang_embed_cache = EmbedCache(cache_dir=config.cache_dir)

        # This is the kwargs from RDT-1B.
        if config.t5_model_kwargs is None:
            config.t5_model_kwargs = {
                "low_cpu_mem_usage": True,
                "torch_dtype": self.torch_dtype,
            }

            # config.t5_model_kwargs["device_map"] = {
            #     "shared": self.device,
            #     "encoder": self.device,
            # }

        # self.use_text_preprocessing = config.use_text_preprocessing

        assert config.model_name in self.available_models
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=config.model_name,
            model_max_length=config.tokenizer_max_length,
        )
        # TODO: Use auto model - 
        self.model = T5EncoderModel.from_pretrained(
            pretrained_model_name_or_path=config.model_name,
            **config.t5_model_kwargs,
        )
        
        self.output_proj = nn.Identity()
        if self.config.output_projection_dim is not None\
                and self.config.output_projection_dim != MODEL_NAME_TO_HIDDEN_SIZE[config.model_name]:
            print("Creating output projection.")
            hidden_size = MODEL_NAME_TO_HIDDEN_SIZE[config.model_name]
            if hidden_size != self.config.output_projection_dim:
                self.output_proj = nn.Linear(hidden_size, self.config.output_projection_dim)
                # self.output_norm = nn.LayerNorm(self.config.output_projection_dim)
                # initialize the weights of the output projection.
                nn.init.xavier_uniform_(self.output_proj.weight)
                nn.init.zeros_(self.output_proj.bias)
                # torch.nn.init.zeros_(self.output_norm.bias)
                # torch.nn.init.ones_(self.output_norm.weight)
        self.output_proj_dtype = next(self.output_proj.parameters()).dtype

        self.model_max_length = config.tokenizer_max_length
        self.set_trainable_parameters(config.tune_llm)
        # self.set_model_dtype(config.model_dtype)

    # def set_model_dtype(self, model_dtype: str):
    #     if self.model.dtype != model_dtype:
    #         self.model.to(dtype=model_dtype)
    #         torch.bfloat16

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
        # if self.lang_embed_cache is not None:
        #     embed_dict = self.lang_embed_cache.load_embedding(
        #         batch[PROMPT_PREFIX],
        #         device=self.model.device
        #     )
        #     return embed_dict["text_encoder_embs"], embed_dict["attention_mask"]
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
        )  # Not a fixed length sequence.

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
        
        # if self.lang_embed_cache is not None:
        #     for i, text in enumerate(texts):
        #         self.lang_embed_cache.cache_embedding(
        #             text,
        #             text_encoder_embs=text_encoder_embs[i],
        #             attention_mask=attention_mask[i]
        #         )
        return text_encoder_embs, attention_mask

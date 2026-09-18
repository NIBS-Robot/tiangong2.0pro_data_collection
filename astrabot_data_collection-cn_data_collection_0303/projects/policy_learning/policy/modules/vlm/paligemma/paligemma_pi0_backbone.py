'''
Author: Si-Yuan Huang
Date: 2025-04-08 23:18:49
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-26 02:25:08
FilePath: /robot_learning/robot_learning/policy/modules/vlm/paligemma/paligemma_pi0_backbone.py
Description: 
- PaliGemma Implementation from lerobot pi0. The difference is that the it serves as a part of the MoE decoder-only model.
'''
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from transformers.models.paligemma.configuration_paligemma import PaliGemmaConfig
from typing import Dict, Any, List
from transformers.models.paligemma.modeling_paligemma import (
    PaliGemmaForConditionalGeneration,
)
# from typing import List
import logging
from transformers import AutoTokenizer
import math
from policy_learning.policy.modules.vlm.paligemma.paligemma_utils import (
    apply_rope,
    make_att_2d_masks,
)
from policy_learning.policy.modules.module_config import ModuleConfig


@ModuleConfig.register_subclass("vlm_paligemma_pi0")
@dataclass
class PaliGemmaBackboneConfig(ModuleConfig):
    model_type: str = "PaliGemma2B"

    tune_vision_encoder: bool = True
    tune_llm: bool = False
    attention_implementation: str = "eager"

    # If specified, will project the output to this dimension
    # if the VLM embedding dim is not equal to the input embedding dim.
    output_projection_dim: int | None = None
    dropout: float = 0.0

    language_tokenizer: str = "google/paligemma-3b-pt-224"
    tokenizer_max_length: int = 48

    paligemma_config: Dict[str, Any] = field(default_factory=lambda: {
        "transformers_version": "4.48.1",
        "_vocab_size": 257152,
        "bos_token_id": 2,
        "eos_token_id": 1,
        "hidden_size": 2048,  # Hidden size of the VLM backbone.
        "image_token_index": 257152,
        "model_type": "paligemma",
        "pad_token_id": 0,
        "projection_dim": 2048,
        "text_config": {
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": 2048,
            "intermediate_size": 16384,
            "model_type": "gemma",
            "num_attention_heads": 8,
            "num_hidden_layers": 18,
            "num_image_tokens": 256,
            "num_key_value_heads": 1,
            "torch_dtype": "float32",
            "vocab_size": 257152,
        },
        "vision_config": {
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "model_type": "siglip_vision_model",
            "num_attention_heads": 16,
            "num_hidden_layers": 27,
            "num_image_tokens": 256,
            "patch_size": 14,
            "projection_dim": 2048,
            "projector_hidden_act": "gelu_fast",
            "torch_dtype": "float32",
            "vision_use_head": False,
        },
    })

    def build(self, **kwargs):
        if kwargs:
            self._update_config(**kwargs)
        return PaliGemmaBackbone(self)


class PaliGemmaBackbone(nn.Module):
    def __init__(self, config: PaliGemmaBackboneConfig):
        super().__init__()
        self.config = config
        gemma_config = PaliGemmaConfig(**self.config.paligemma_config)
        self.model = PaliGemmaForConditionalGeneration(
            config=gemma_config,
        )
        self.output_proj = nn.Identity()
        if self.config.output_projection_dim is not None:
            hidden_size = self.config.paligemma_config["hidden_size"]
            if hidden_size != self.config.output_projection_dim:
                self.output_proj = nn.Linear(
                    hidden_size,
                    self.config.output_projection_dim,
                )
                nn.init.xavier_uniform_(self.output_proj.weight)
                nn.init.zeros_(self.output_proj.bias)
        self.output_proj_dtype = next(self.output_proj.parameters()).dtype
        self.language_tokenizer = AutoTokenizer.from_pretrained(
            config.language_tokenizer
        )
        self.dropout = nn.Dropout(self.config.dropout)
        self.selected_params_to_bfloat16()
        self.set_trainable_parameters()

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.config.tune_llm:
            self.model.language_model.eval()
        if not self.config.tune_vision_encoder:
            self.model.vision_tower.eval()
            self.model.multi_modal_projector.eval()

    def set_trainable_parameters(self):
        # self.tune_llm = tune_llm
        # self.tune_visual = tune_visual
        # if not tune_llm:
        #     self.model.language_model.requires_grad_(False)
        for param in self.model.parameters():
            param.requires_grad = True
        if not self.config.tune_vision_encoder:
            logging.info("Freezing vision tower in PaliGemma.")
            self.model.vision_tower.eval()
            for params in self.model.vision_tower.parameters():
                params.requires_grad = False
            # TODO where should we put multi_modal_projector?
            self.model.multi_modal_projector.eval()
            for params in self.model.multi_modal_projector.parameters():
                params.requires_grad = False
        if not self.config.tune_llm:
            logging.info("Freezing language model in PaliGemma.")
            self.model.language_model.eval()
            for params in self.model.language_model.parameters():
                params.requires_grad = False

    # def selected_params_to_bfloat16(self):
    #     self.model = self.model.to(dtype=torch.bfloat16)

    #     # These are VLM parameters inside of self.model.
    #     params_to_change_dtype = [
    #         "language_model.model.layers",
    #         # "gemma_expert.model.layers",
    #         "vision_tower",
    #         "multi_modal_projector",
    #     ]
    #     for name, param in self.named_parameters():
    #         if any(selector in name for selector in params_to_change_dtype):
    #             param.data = param.data.to(dtype=torch.bfloat16)
    def selected_params_to_bfloat16(self):
        self.model = self.model.to(dtype=torch.bfloat16)

    def embed_languages(
        self,
        lang_list: List[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokenized_prompt = self.language_tokenizer(
            lang_list,
            padding="max_length",
            padding_side="right",
            max_length=self.config.tokenizer_max_length,
            return_tensors="pt",
        )
        lang_tokens = tokenized_prompt["input_ids"].to(device=self.device)
        lang_masks = tokenized_prompt["attention_mask"].to(
            device=self.device, dtype=torch.bool
        )
        return lang_tokens, lang_masks

    def embed_inputs(
        self,
        images: List[torch.Tensor],
        img_masks: List[torch.Tensor],
        lang_list: List[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        1. Embed images with SigLIP;
        2. Embed language tokens with embedding layer
        to prepare for PaliGemma transformer processing.

        inputs:
            images: list[torch.Tensor] [Size: (B, C, H, W), ...] length = num_cameras
            img_masks: list[torch.Tensor] [Size: (B,), ...] length = num_cameras
            lang_tokens: torch.Tensor Size: (B, L)
            lang_masks: torch.Tensor
        outputs:
            embs: (B, num_img_embs + num_lang_embs, dim)
            pad_masks: (B, num_img_embs + num_lang_embs) indicates if the emb is a padding token
            att_masks: (B, num_img_embs + num_lang_embs) attention mask
        """
        # TODO: avoid list in python and torch.cat ; prefer pre-allocation with torch.empty
        embs = []
        pad_masks = []
        att_masks = []

        # TODO: remove for loop
        # 1. Iterate over all available images from different cameras.
        for img, img_mask in zip(images, img_masks, strict=False):
            # 1.1 Run thru SigLIP
            img_emb = self.model.get_image_features(img)
            img_emb = img_emb.to(dtype=torch.bfloat16)
            # 1.2 Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(
                img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device
            )

            bsize, num_img_embs = img_emb.shape[:2]  # [bsize, num_img_embs, dim]
            img_mask = img_mask[:, None].expand(
                bsize, num_img_embs
            )  # [bsize, num_img_embs]
            embs.append(img_emb)
            pad_masks.append(img_mask)
            # 1.3. Create attention masks so that image tokens attend to each other
            att_masks += [0] * num_img_embs

        # 2. Embed language tokens
        lang_tokens, lang_masks = self.embed_languages(lang_list)
        lang_emb = self.model.language_model.model.embed_tokens(lang_tokens)
        # 2.1 Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]  # [bsize, num_lang_embs, dim]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)  # [bsize, num_lang_embs, dim]
        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        # 3. Concatenate image and language embeddings / att masks
        embs = torch.cat(embs, dim=1)  # [bsize, num_img_embs + num_lang_embs, dim]
        pad_masks = torch.cat(pad_masks, dim=1)  # [bsize, num_img_embs + num_lang_embs]
        att_masks = torch.tensor(
            att_masks, dtype=torch.bool, device=pad_masks.device
        )  # [num_img_embs + num_lang_embs]
        att_masks = att_masks[None, :].expand(
            bsize, len(att_masks)
        )  # [bsize, num_img_embs + num_lang_embs]
        return embs, pad_masks, att_masks

    def forward(
        self,
        batch: dict[str, Any],
        # images: List[torch.Tensor],
        # img_masks: List[torch.Tensor],
        # lang_list: List[str],
        fill_kv_cache: bool = False,  # For pi0
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        The forward pass for the PaliGemma model.

        Args:
            images: torch.Tensor [Size: (B, C, H, W), ...]
            img_masks: torch.Tensor [Size: (B,), ...]
            lang_tokens: torch.Tensor [Size: (B, L)]
            lang_masks: torch.Tensor

        Returns:
            output_emb: The output embeddings from the language model.
            past_key_values: The past qkv cache from the language model - for pi0.
        """
        images = batch["images"]
        img_masks = batch["img_masks"]
        lang_list = batch["lang_list"]
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_inputs(
            images, img_masks, lang_list
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        output_emb, _ = self.forward_language_model(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            input_embeds=prefix_embs,
            fill_kv_cache=fill_kv_cache,
        )
        if self.output_proj_dtype != output_emb.dtype:
            output_emb = output_emb.to(dtype=self.output_proj_dtype)
        output_emb = self.output_proj(output_emb)
        # TODO: how to handle past_key_values?
        return output_emb, None

    def forward_language_model(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        input_embeds: torch.FloatTensor | None = None,
        fill_kv_cache: bool = False,
    ):
        """
        The forward pass for the Paligemma model with an action expert.

        Args:
            attention_mask: The attention mask for the language model.
            position_ids: The position ids for the language model.
            input_embeds: image and language embeddings.
            use_cache: Whether to use cache for the language model.
            fill_kv_cache: Whether to fill the kv-cache for the language model.

        Returns:
            out_emb: The output embeddings for the language model.
            past_key_values: The past key values for the language model [image_lang_embed, state_action_time_embed].
        """
        language_model = self.model.language_model.model  # VLM backbone for image and language
        batch_size = input_embeds.shape[0]
        past_key_values = None
        # RMSNorm
        num_layers = self.model.config.text_config.num_hidden_layers
        head_dim = self.model.config.text_config.head_dim
        for layer_idx in range(num_layers):
            layer = language_model.layers[layer_idx]
            # normalizer = torch.tensor(models[i].config.hidden_size**0.5, dtype=hidden_states.dtype)
            # hidden_states = hidden_states * normalizer
            hidden_states = layer.input_layernorm(input_embeds)  # GemmaRMSNorm
            # Reshape according to number of attention heads
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (
                *input_shape,
                -1,
                layer.self_attn.head_dim,
            )  # [B, L, H, D]

            hidden_states = hidden_states.to(dtype=torch.bfloat16)
            query_states = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            key_states = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape)

            # query_states.append(query_state)
            # key_states.append(key_state)
            # value_states.append(value_state)

            # # B,L,H,D with L sequence length, H number of heads, D head dim
            # # concatenate on the number of embeddings/tokens
            # query_states = torch.cat(query_states, dim=1)  # [B, L*2, H, D]
            # key_states = torch.cat(key_states, dim=1)  # [B, L*2, H, D]
            # value_states = torch.cat(value_states, dim=1)  # [B, L*2, H, D]

            # Apply RoPE to the query and key states.
            query_states = apply_rope(query_states, position_ids)
            key_states = apply_rope(key_states, position_ids)

            # Initialize past_key_values if not provided.
            # if use_cache:
            #     if past_key_values is None:
            #         past_key_values = {}
            if fill_kv_cache:
                past_key_values = {}
                past_key_values[layer_idx] = {
                    "key_states": key_states,
                    "value_states": value_states,
                }
            # Apply the cross-attention.
            attention_interface = self.get_attention_interface()
            att_output = attention_interface(
                attention_mask,
                batch_size,
                head_dim,
                query_states,
                key_states,
                value_states,
            )
            att_output = att_output.to(dtype=torch.bfloat16)
            # first part of att_output is prefix (up to sequence length, [:, 0:prefix_seq_len])
            # outputs_embeds = []
            # start = 0

            # layer = language_model.layers[layer_idx]
            # Separate the output embeddings according to modality.

            if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
            out_emb = layer.self_attn.o_proj(att_output)

            # TODO(lerobot): first dropout (by default 0.0)
            out_emb = self.dropout(out_emb)
            # first residual
            out_emb += input_embeds
            after_first_residual = out_emb.clone()

            out_emb = layer.post_attention_layernorm(out_emb)
            out_emb = layer.mlp(out_emb)

            # TODO(lerobot): second dropout (by default 0.0)
            out_emb = self.dropout(out_emb)
            # second residual
            out_emb += after_first_residual

            input_embeds = out_emb

        out_emb = language_model.norm(input_embeds)
        return out_emb, past_key_values

    def get_attention_interface(self):
        if self.config.attention_implementation == "eager":
            return self.eager_attention_forward
        else:
            raise ValueError(f"Attention implementation {self.config.attention_implementation} not supported")

    def eager_attention_forward(
        self,
        attention_mask,
        batch_size,
        head_dim,
        query_states,
        key_states,
        value_states,
    ):
        num_att_heads = self.model.config.text_config.num_attention_heads
        num_key_value_heads = (
            self.model.config.text_config.num_key_value_heads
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

    @property
    def device(self):
        return next(iter(self.parameters())).device


if __name__ == "__main__":
    config = PaliGemmaBackboneConfig()
    model = PaliGemmaBackbone(config)
    model.train()
    print(model)

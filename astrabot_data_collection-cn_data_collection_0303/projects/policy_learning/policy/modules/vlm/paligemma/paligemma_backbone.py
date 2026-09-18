'''
Author: Si-Yuan Huang
Date: 2025-04-08 23:18:49
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-30 10:30:50
FilePath: /robot_learning/robot_learning/policy/modules/vlm/paligemma/paligemma_backbone.py
Description: 
PaliGemma VLM backbone for VLA.
'''
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Dict, List
from transformers.models.paligemma.modeling_paligemma import (
    PaliGemmaForConditionalGeneration,
)
from transformers.models.paligemma.configuration_paligemma import (
    PaliGemmaConfig
)
# from typing import List
import logging
from transformers import AutoTokenizer
from policy_learning.policy.modules.module_config import ModuleConfig


MODEL_NAME_TO_HIDDEN_SIZE = {
    "google/paligemma2-3b-pt-224": 2304,
}

MODEL_DTYPE_TO_TORCH_DTYPE = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


@ModuleConfig.register_subclass("vlm_paligemma")
@dataclass
class PaliGemmaBackboneConfig(ModuleConfig):
    model_type: str = field(default="google/paligemma2-3b-pt-224")

    output_projection_dim: int | None = None
    tune_llm: bool = True
    tune_vision_encoder: bool = True
    # tune_multi_modal_projector: bool = True

    select_layer: int = -1  # The layer of hidden states for the output projection.

    model_dtype: str = "bfloat16"

    def build(self, **kwargs) -> "PaliGemmaBackbone":
        if kwargs:
            self._update_config(**kwargs)
        return PaliGemmaBackbone(self)


class PaliGemmaBackbone(nn.Module):
    def __init__(self, config: PaliGemmaBackboneConfig):
        super().__init__()
        self.config = config

        # VLM model - init model structure only.
        paligemma_config = PaliGemmaConfig.from_pretrained(self.config.model_type)
        self.model = PaliGemmaForConditionalGeneration(
            config=paligemma_config,
        )

        # self.model = PaliGemmaForConditionalGeneration.from_pretrained(
        #     self.config.model_type,
        #     torch_dtype=self.config.model_dtype,
        # )

        self.num_image_tokens = self.model.config.vision_config.num_image_tokens

        # Output dimension projection layer.
        self.output_proj = nn.Identity()
        if self.config.output_projection_dim is not None:
            logging.info(f"Initializing output projection for {self.config.model_type} with hidden size {self.config.output_projection_dim}.")
            hidden_size = MODEL_NAME_TO_HIDDEN_SIZE[self.config.model_type]
            if hidden_size != self.config.output_projection_dim:
                self.output_proj = nn.Linear(
                    hidden_size,
                    self.config.output_projection_dim,
                )
        self.output_proj_dtype = next(self.output_proj.parameters()).dtype
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_type,
        )
        self.set_trainable_parameters()
        self.set_model_dtype()

    def init_weights(self):
        # Init a fresh model from pretrained weights.
        logging.info(f"Initializing PaliGemma model from pretrained weights.")
        self.model = PaliGemmaForConditionalGeneration.from_pretrained(
            self.config.model_type,
            torch_dtype=self.config.model_dtype,
        )
        if isinstance(self.output_proj, nn.Linear) or isinstance(self.output_proj, nn.Sequential):
            nn.init.xavier_uniform_(self.output_proj.weight)
            nn.init.zeros_(self.output_proj.bias)
        self.set_trainable_parameters()
        self.set_model_dtype()

    def set_model_dtype(self):
        dtype = MODEL_DTYPE_TO_TORCH_DTYPE[self.config.model_dtype] \
            if not isinstance(self.config.model_dtype, torch.dtype) else self.config.model_dtype
        self.model = self.model.to(
            dtype=dtype
        )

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

    def prepare_inputs(self, nbatch: Dict[str, torch.Tensor | List[str]]):
        pixel_values = nbatch["pixel_values"]  # [list of [B, 3, 224, 224]]
        lang_list = nbatch["lang_list"]

        num_images = len(pixel_values)
        for i, lang in enumerate(lang_list):
            if not lang.endswith("\n"):
                lang = lang + "\n"
            lang_list[i] = "<image>" * num_images * self.num_image_tokens + self.tokenizer.bos_token + lang
        # logging.info(f"lang_list: {lang_list}")
        tokenized_prompt = self.tokenizer.__call__(
            lang_list,
            padding=True,
            padding_side="right",
            return_tensors="pt",
        )
        input_ids = tokenized_prompt["input_ids"].to(device=self.device)
        attention_mask = tokenized_prompt["attention_mask"].to(device=self.device)  # [B, num_tokens]
        pixel_values = torch.stack(pixel_values, dim=1).flatten(start_dim=0, end_dim=1).contiguous()  # [B*num_image_tokens, 3, 224, 224]
        # logging.info(f"prepared input_ids: {input_ids.shape}")
        # logging.info(f"prepared attention_mask: {attention_mask.shape}")
        # logging.info(f"prepared pixel_values: {pixel_values.shape}")
        return input_ids, attention_mask, pixel_values

    def forward(
        self,
        nbatch: Dict[str, torch.Tensor | List[str]]
    ) -> tuple[torch.FloatTensor, torch.LongTensor]:
        """Forward pass of the PaliGemma backbone. Returns the selected layer's hidden states and the attention mask in int64.

        Args:
            nbatch (Dict[str, torch.Tensor  |  List[str]]): The input batch.

        Returns:
            tuple[torch.FloatTensor, torch.LongTensor]: The output hidden states and the attention mask in int64.
        """
        input_ids, attention_mask, pixel_values = self.prepare_inputs(nbatch)

        inputs_embeds: torch.Tensor = self.model.get_input_embeddings()(input_ids)
        cache_position = torch.arange(0, inputs_embeds.shape[1], device=self.device)  # [num_tokens] - non cache position.
        position_ids = cache_position.unsqueeze(0) + 1  # Paligemma positions are 1-indexed

        # logging.info(f"pixel_values: {pixel_values.shape}, {pixel_values.dtype}")
        image_features = self.model.get_image_features(pixel_values)  # [B*num_image_tokens, img_dim]
        # logging.info(f"image_features: {image_features.shape}")
        special_image_mask = (input_ids == self.model.config.image_token_index).unsqueeze(-1)  # [B, num_all_tokens, 1]
        special_image_mask = special_image_mask.expand_as(inputs_embeds).to(inputs_embeds.device)  # [B, num_all_tokens, hidden_size]

        # logging.info(f"inputs_embeds: {inputs_embeds.shape}, {inputs_embeds.dtype}")
        # logging.info(f"special_image_mask: {special_image_mask.shape}, {special_image_mask.dtype}")
        # logging.info(f"image_features: {image_features.shape}, {image_features.dtype}")

        inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        # # Check if the image features are correctly inserted.
        # print(f"inputs_embeds: {inputs_embeds.shape}")
        # first_batch_first_token = inputs_embeds[0, 0, :]
        # second_batch_first_token = inputs_embeds[1, 0, :]
        # print(f"first_batch_first_token: {first_batch_first_token}")
        # print(f"second_batch_first_token: {second_batch_first_token}")
        # assert torch.allclose(first_batch_first_token, second_batch_first_token)

        causal_mask = self.model._update_causal_mask(
            attention_mask=attention_mask,
            token_type_ids=None,
            past_key_values=None,
            cache_position=cache_position,
            input_tensor=inputs_embeds,
            is_training=False,  # if is_training is False the model will return non-causal mask.
        )  # We do not need causal mask, so this only masks out the padding tokens.

        outputs = self.model.language_model.model(
            attention_mask=causal_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            output_hidden_states=True,
            output_attentions=False,
            cache_position=cache_position,
        )
        hidden_states = outputs.hidden_states[self.config.select_layer]
        # last_hidden_state = outputs.last_hidden_state
        # assert torch.allclose(hidden_states, last_hidden_state), "hidden_states and last_hidden_state should be the same"
        # logging.info(f"self.output_proj_dtype: {self.output_proj_dtype}")
        if hidden_states.dtype != self.output_proj_dtype:
            hidden_states = hidden_states.to(dtype=self.output_proj_dtype)
        outputs_embeds = self.output_proj(hidden_states)
        # logging.info(f"outputs_embeds: {outputs_embeds.shape}, {outputs_embeds.dtype}")
        return outputs_embeds, attention_mask

    @property
    def device(self):
        return next(iter(self.parameters())).device


if __name__ == "__main__":
    config = PaliGemmaBackboneConfig()
    model = PaliGemmaBackbone(config)
    model.train()
    print(model)

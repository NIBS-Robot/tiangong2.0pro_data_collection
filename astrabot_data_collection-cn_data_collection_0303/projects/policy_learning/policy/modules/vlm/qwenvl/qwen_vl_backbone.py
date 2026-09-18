'''
Author: yin1.wang
Date: 2025-05-20 10:32:37
LastEditors: yin1.wang yin1.wang
LastEditTime: 2025-05-26 11:43:32
FilePath: /code_latest_2/projects/robot_learning/robot_learning/policy/modules/vlm/qwenvl/qwen_vl_backbone.py
Description: QwenVL backbone for VLA.
'''
import logging
import torch
import torch.nn as nn

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLConfig, AutoImageProcessor, AutoTokenizer
from policy_learning.policy.modules.module_config import ModuleConfig
from rich.console import Console


console = Console()


MODEL_NAME_TO_HIDDEN_SIZE = {
    "Qwen/Qwen2.5-VL-3B-Instruct": 2048,
}

MODEL_DTYPE_TO_TORCH_DTYPE = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


@ModuleConfig.register_subclass("vlm_qwenvl")
@dataclass
class QwenVLBackboneConfig(ModuleConfig):
    model_type: str = field(default="Qwen/Qwen2.5-VL-3B-Instruct")

    output_projection_dim: int | None = None
    tune_llm: bool = True
    tune_vision_encoder: bool = True
    # tune_multi_modal_projector: bool = True

    select_layer: int = -1  # The layer of hidden states for the output projection.

    model_dtype: str = "bfloat16"

    def build(self, **kwargs) -> "QwenVLBackbone":
        if kwargs:
            self._update_config(**kwargs)
        return QwenVLBackbone(self)


class QwenVLBackbone(nn.Module):
    def __init__(self, config: QwenVLBackboneConfig):
        super().__init__()
        self.config = config
        # VLM model - init model structure only.
        qwen_config = Qwen2_5_VLConfig.from_pretrained(self.config.model_type)
        self.model = Qwen2_5_VLForConditionalGeneration(
            config=qwen_config
        )

        self.processor = AutoImageProcessor.from_pretrained(self.config.model_type)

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
        
        self.image_grid_thw = None

    def init_weights(self):
        # Init a fresh model from pretrained weights.
        logging.info(f"Initializing QwenVL model from pretrained weights.")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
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
            self.model.model.eval()
        if not self.config.tune_vision_encoder:
            self.model.visual.eval()
            # self.model.merger.eval()

    def set_trainable_parameters(self):
        # self.tune_llm = tune_llm
        # self.tune_visual = tune_visual
        # if not tune_llm:
        #     self.model.language_model.requires_grad_(False)
        logging.info(f"Setting trainable parameters in QwenVL.")
        for param in self.model.parameters():
            param.requires_grad = True
        if not self.config.tune_vision_encoder:
            logging.info("Freezing vision tower in QwenVL.")
            self.model.visual.eval()
            for params in self.model.visual.parameters():
                params.requires_grad = False
            # TODO where should we put multi_modal_projector?
            # self.model.multi_modal_projector.eval()
            # for params in self.model.merger.parameters():
            #     params.requires_grad = False
        if not self.config.tune_llm:
            logging.info("Freezing language model in QwenVL.")
            self.model.model.eval()
            for params in self.model.model.parameters():
                params.requires_grad = False

    def prepare_inputs(
        self, 
        nbatch: Dict[str, torch.Tensor | List[str]]
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # console.rule("\n[bold blue]Prepare inputs")
        pixel_values = nbatch["pixel_values"]  # [list of [B, 3, 224, 224]]
        
        # 添加归一化处理
        normalized_pixel_values = []
        for batch_images in pixel_values:
            # Convert range from [-1, 1] to [0, 1] and ensure values are strictly within [0, 1]
            normalized_batch = torch.clamp((batch_images + 1.0) / 2.0, 0.0, 1.0)
            normalized_pixel_values.append(normalized_batch)
        
        pixel_values = normalized_pixel_values
        lang_list = nbatch["lang_list"]
        num_images = len(pixel_values)
        image_sizes = []
        
        for image_idx in range(num_images):
            batch_image_sizes = []
            # Images in a batch have the same size
            img = pixel_values[image_idx][0]
            h, w = img.shape[-2:]
            h_grid = h // 14  # Qwen uses 14x14 patch size
            w_grid = w // 14
            num_patches = (h_grid * w_grid) // 4  # Every 4 patches form one token
            batch_image_sizes.append(num_patches)
            image_sizes.append(batch_image_sizes)
        
        # console.print(f"len image sizes: {len(image_sizes)}")
        
        # Process text for each batch
        for i, lang in enumerate(lang_list):
            if not lang.endswith("\n"):
                lang = lang + "\n"
            image_tokens = ""
            for num_patches in image_sizes[i]:  # Use image_sizes for the corresponding batch
                image_tokens += "<image_pad>" * num_patches
            lang_list[i] = "<|im_start|>" + "<|vision_start|>" + image_tokens + "<|vision_end|>" + lang + "<|im_end|>"
        
        tokenized_prompt = self.tokenizer.__call__(
            lang_list,
            padding=True,
            padding_side="right",
            return_tensors="pt",
        )
        input_ids = tokenized_prompt["input_ids"].to(device=self.device)
        attention_mask = tokenized_prompt["attention_mask"].to(device=self.device)  # [B, num_tokens]

        pixel_values = self.processor(images=pixel_values, return_tensors="pt", do_rescale=False)
        # console.print(f"pixel_values_shape: {pixel_values['pixel_values'].shape}")
        # console.print(f"image_grid_thw_shape: {pixel_values['image_grid_thw'].shape}")
        # Move pixel_values to the same device as the model
        pixel_values = {
            k: v.to(device=self.device) for k, v in pixel_values.items()
        }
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

        # Convert input token IDs (input_ids) to word embeddings
        inputs_embeds: torch.Tensor = self.model.get_input_embeddings()(input_ids)
        cache_position = torch.arange(0, inputs_embeds.shape[1], device=self.device)  # [num_tokens] - non cache position.
        position_ids = cache_position.unsqueeze(0)  # Qwen2.5VL positions are [0, config.n_positions - 1]

        pixel_values_tensor = pixel_values["pixel_values"]
        image_grid_thw_tensor = pixel_values["image_grid_thw"]
        pixel_values_tensor = pixel_values_tensor.type(self.model.visual.dtype)
        image_features = self.model.visual(pixel_values_tensor, grid_thw=image_grid_thw_tensor)

        special_image_mask = (input_ids == self.model.config.image_token_id).unsqueeze(-1)  # [B, num_all_tokens, 1]
        special_image_mask = special_image_mask.expand_as(inputs_embeds).to(inputs_embeds.device)  # [B, num_all_tokens, hidden_size]
        inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        # # Check if the image features are correctly inserted.
        # print(f"inputs_embeds: {inputs_embeds.shape}")
        # first_batch_first_token = inputs_embeds[0, 0, :]
        # second_batch_first_token = inputs_embeds[1, 0, :]
        # print(f"first_batch_first_token: {first_batch_first_token}")
        # print(f"second_batch_first_token: {second_batch_first_token}")
        # assert torch.allclose(first_batch_first_token, second_batch_first_token)

        causal_mask = self.model.model._update_causal_mask(
            attention_mask=attention_mask,
            input_tensor=inputs_embeds,
            cache_position=cache_position,
            past_key_values=None,
            output_attentions=False,
        )  # We do not need causal mask, so this only masks out the padding tokens.

        outputs = self.model.model(
            attention_mask=causal_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            output_hidden_states=True,
            output_attentions=False,
            cache_position=cache_position,
        )
        hidden_states = outputs.hidden_states[self.config.select_layer]
        if hidden_states.dtype != self.output_proj_dtype:
            hidden_states = hidden_states.to(dtype=self.output_proj_dtype)
        outputs_embeds = self.output_proj(hidden_states)
        return outputs_embeds, attention_mask

    @property
    def device(self):
        return next(iter(self.parameters())).device


if __name__ == "__main__":
    config = QwenVLBackboneConfig(model_type="Qwen/Qwen2.5-VL-3B-Instruct", output_projection_dim=1536)
    model = QwenVLBackbone(config)
    model.train()
    print(model)
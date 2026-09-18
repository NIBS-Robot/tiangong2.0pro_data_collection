"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-29 14:06:17
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-04 15:17:49
FilePath: /code_cc/projects/robot_learning/robot_learning/vlm/interface/qwen.py
Description:
Qwen VLM interface (derived from VLMBase)

This module implements the Qwen VLM interface.
It uses the Qwen-VL model to generate responses.
"""

import os
from pathlib import Path
import torch
from typing import List
from PIL import Image
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    AutoTokenizer,
)
from qwen_vl_utils import process_vision_info
from .vlm_base import VLMBase


class QwenInterface(VLMBase):
    """Interface for local Qwen models (Qwen2-VL, Qwen2.5-VL)
    Qwen models have a specific chat format.
    """

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        image_resize_ratio: float = 1.0,
    ):
        super().__init__()
        self.model_path = model_path
        self.image_resize_ratio = image_resize_ratio

        self._load_model()

    def _get_model_class(self, model_path: str):
        model_path_lower = model_path.lower()
        if "qwen3" in model_path_lower:
            raise NotImplementedError(
                "Qwen3-VL is not supported by this class structure yet."
            )
        elif "qwen2.5-vl" in model_path_lower or "qwen-vl-chat" in model_path_lower:
            return Qwen2_5_VLForConditionalGeneration
        elif "qwen2-vl" in model_path_lower:
            return Qwen2VLForConditionalGeneration
        else:
            print(
                f"Warning: Could not determine specific Qwen model class for {model_path}. Defaulting to AutoModelForCausalLM. Ensure trust_remote_code=True if needed."
            )
            from transformers import AutoModelForCausalLM

            return AutoModelForCausalLM

    def _load_model(self):
        if bool(os.getenv("USE_MODELSCOPE_HUB") in ["True", "true"]):
            from modelscope import snapshot_download

            if not Path(self.model_path).exists():
                self.model_path = snapshot_download(self.model_path)

        attn_implementation = None
        try:
            import flash_attn

            print(f"Using flash attention version: {flash_attn.__version__}")
            attn_implementation = "flash_attention_2"
        except ImportError:
            print("Flash attention not found, using default attention")

        model_class = self._get_model_class(self.model_path)
        print(f"Loading {model_class.__name__} from {self.model_path}")

        self.model = model_class.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation=attn_implementation,
            trust_remote_code=True,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_path, trust_remote_code=True
            )
        except Exception as e:
            print(f"Could not load AutoProcessor, will rely on tokenizer: {e}")
            self.processor = None

    def start_chat_session(self) -> "QwenInterface":
        return self

    def reset_chat_session(self) -> "QwenInterface":
        self.chat_history = []
        return self

    def _prepare_message(self, images: List[Image.Image], prompt: str) -> list[dict]:
        """Form the message to be sent to the VLM.

        Args:
            images: List of images to be sent to the VLM.
            prompt: The prompt to be sent to the VLM.

        Returns:
            A list of dictionaries representing the message to be sent to the VLM.
        """
        messages = list(self.context) + list(self.chat_history)

        user_content = []
        user_content.append({"type": "text", "text": prompt})

        # Handle images
        for img in images:
            user_content.append({"type": "image", "image": img})

        messages.append({"role": "user", "content": user_content})
        return messages

    def _process_input(self, messages: list[dict]) -> dict:
        """Process the input to be sent to the VLM.

        Args:
            messages: A list of dictionaries representing the message to be sent to the VLM.

        Returns:
            A dictionary representing the processed input.
        """
        try:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")
        except Exception as e:
            print(f"Error during Qwen message processing: {e}")
            return None

        return inputs

    def _generate_response(self, inputs: dict) -> str:
        """Generate a response from the VLM.

        Args:
            inputs: A dictionary representing the processed input.

        Returns:
            A string representing the generated response.
        """
        generated_ids = self.model.generate(**inputs, max_new_tokens=1024)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return response_text

    def send_message(
        self, images: List[Image.Image], prompt: str, add_to_history: bool = True
    ) -> str:
        """Sends a message (text and images) to Qwen model and returns the raw text response.

        Args:
            images: List of images associated with the user message
            prompt: The user's message text
            add_to_history: Whether to add the message to the persistent history

        Returns:
            A string representing the generated response.
        """
        messages = self._prepare_message(images, prompt)
        inputs = self._process_input(messages)

        response_text = self._generate_response(inputs)

        if add_to_history:
            self.chat_history.append(messages[-1])
            self.chat_history.append({"role": "assistant", "content": response_text})

        return response_text

    def add_to_context(
        self, images: list[Image.Image] = None, user_message: str = None
    ) -> "QwenInterface":
        """Adds a user message to the chat context/history."""
        user_content = []
        if user_message:
            user_content.append({"type": "text", "text": user_message})

        if images:
            for img in images:
                user_content.append({"type": "image", "image": img})

        self.context.append({"role": "user", "content": user_content})
        return self

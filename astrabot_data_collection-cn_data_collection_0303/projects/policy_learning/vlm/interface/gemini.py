"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-29 15:14:23
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-04 15:16:57
FilePath: /code_cc/projects/robot_learning/robot_learning/vlm/interface/gemini.py
Description:

"""

import io
from google import genai
from google.genai import types
from PIL import Image
from typing import Optional, List

from .vlm_base import VLMBase


class GeminiInterface(VLMBase):
    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash-exp"):
        super().__init__()
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.chat: Optional[types.ChatSession] = None

    def start_chat_session(self) -> "GeminiInterface":
        """Starts a new chat session."""
        self.chat = self.client.chats.create(model=self.model_name)
        return self

    def reset_chat_session(self) -> "GeminiInterface":
        """Resets the current chat session."""
        self.start_chat_session()
        return self

    def send_message(
        self, images: List[Image.Image], prompt: str, add_to_history: bool = True
    ) -> str:
        """Sends a message (prompt and images) to the VLM and returns the raw response.

        Args:
            images: List of images associated with the user message
            prompt: The user's message text
            add_to_history: Whether to add the message to the persistent history

        Returns:
            A string representing the generated response.
        """
        if not self.chat:
            raise RuntimeError(
                "Chat session not initialized. Call start_chat_session first."
            )

        message_parts = []
        message_parts.append(types.Part.from_text(text=prompt))

        for image in images:
            buf = io.BytesIO()
            image.save(buf, format="JPEG")
            image_bytes = buf.getvalue()
            message_parts.append(
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
            )

        response = self.chat.send_message(message_parts)
        return response.text.strip()

    def add_to_context(
        self, images: List[Image.Image] = None, user_message: str = None
    ) -> "GeminiInterface":
        """Adds a user message to the chat context/history."""
        if not self.chat:
            raise RuntimeError(
                "Chat session not initialized. Call start_chat_session first."
            )

        # Add user message with images to context
        user_parts = []
        if user_message:
            user_parts = [types.Part.from_text(text=user_message)]

        if images:
            for image in images:
                buf = io.BytesIO()
                image.save(buf, format="JPEG")
            image_bytes = buf.getvalue()
            user_parts.append(
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
            )

        # Send user message to chat (this adds it to history)
        self.chat.send_message(user_parts)

        return self

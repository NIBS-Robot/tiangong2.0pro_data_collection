"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-30 15:00:02
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-04 15:15:54
FilePath: /code_cc/projects/robot_learning/robot_learning/vlm/interface/vlm_base.py
Description:

"""

from typing import List, Callable
from PIL import Image
from abc import abstractmethod, ABC


class VLMBase(ABC):
    """Base class for VLM interfaces"""

    def __init__(self):
        self.context: list[any] = []
        self.chat_history: list[any] = []

    @abstractmethod
    def start_chat_session(self) -> "VLMBase":
        """Starts a new chat session.

        To be implemented by subclasses.
        """
        raise NotImplementedError

    @abstractmethod
    def send_message(
        self, images: List[Image.Image], prompt: str, add_to_history: bool = True
    ) -> str:
        """Sends a message (prompt and images) to the VLM and returns the raw response.
        This method should add the message to the persistent history.
        To be implemented by subclasses.

        Args:
            images: List of images associated with the user message
            prompt: The user's message text
            add_to_history: Whether to add the message to the persistent history

        Returns:
            A string representing the generated response.
        """
        raise NotImplementedError

    def send_temp_message(self, images: List[Image.Image], prompt: str) -> str:
        """Sends a message (prompt and images) to the VLM and returns the raw response.
        This method does not add the message to the persistent chat history.

        Args:
            images: List of images associated with the user message
            prompt: The user's message text

        Returns:
            A string representing the generated response.
        """
        return self.send_message(images, prompt, add_to_history=False)

    @abstractmethod
    def add_to_context(
        self, images: List[Image.Image] = None, user_message: str = None
    ) -> "VLMBase":
        """Adds a user message to the chat context/history.

        Args:
            images: List of images associated with the user message. If None, the context is reset.
            user_message: The user's message text. If None, the context is reset.

        To be implemented by subclasses.
        """
        raise NotImplementedError

    def reset_chat_session(self) -> "VLMBase":
        """Reset the chat history.

        Note: This method does not reset the context.
        """
        self.chat_history = []
        return self

    def reset_context(self) -> "VLMBase":
        """Resets the context."""
        self.context = []
        return self

    def reset(self) -> "VLMBase":
        """Reset everything."""
        self.reset_chat_session()
        self.reset_context()
        return self

    def apply(self, functor: Callable[["VLMBase"], any]) -> any:
        """Apply a functor to the VLM instance."""
        return functor(self)

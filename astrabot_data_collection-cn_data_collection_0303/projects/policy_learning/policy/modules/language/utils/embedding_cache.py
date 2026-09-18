'''
Author: Si-Yuan Huang
Date: 2025-04-19 01:11:00
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-19 07:15:59
FilePath: /code/projects/robot_learning/robot_learning/policy/modules/language/utils/embedding_cache.py
Description: 
As language embedder is a large model, it is expensive to embed text every time.
The language embedding remains the same for the same prompt, so we can cache the embedding.
This file provides a cacher to cache tha dict of torch.Tensor embedding on the disk and load it when needed.
'''

import os
# import pickle
from safetensors.torch import save_file, load_file
from typing import Dict
import hashlib
import torch
from datetime import datetime


EMBED_CACHE_DIR = "embed_cache"


def get_unique_identifier(prompt: str) -> str:
    """
    Get a unique identifier for a prompt.
    """
    # hash the prompt
    return hashlib.sha256(prompt.encode()).hexdigest()


class EmbedCache:
    def __init__(self, cache_dir: str):
        self.cache_dir = os.path.join(
            cache_dir,
            f"{EMBED_CACHE_DIR}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        os.makedirs(self.cache_dir, exist_ok=True)

    def cache_embedding(
        self,
        prompt: str,
        **kwargs
    ):
        unique_id = get_unique_identifier(prompt)
        cache_path = os.path.join(self.cache_dir, f"{unique_id}.safetensors")
        contents: Dict[str, torch.Tensor] = {**kwargs}
        save_file(contents, cache_path)

    def load_embedding(
        self,
        prompt: str,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        unique_id = get_unique_identifier(prompt)
        cache_path = os.path.join(self.cache_dir, f"{unique_id}.safetensors")
        if not os.path.exists(cache_path):
            return None
        return load_file(cache_path)


# if __name__ == "__main__":
#     import time  # noqa: F401

#     cache = EmbedCache(cache_dir="outputs")
#     start_time = time.time()
#     cache.cache_embedding(prompt="Hello, world!", embedding=torch.randn(1, 10, device="cuda:0"))
#     end_time = time.time()
#     print(f"Time taken to cache embedding: {end_time - start_time} seconds")
#     start_time = time.time()
#     cache.cache_embedding(
#         prompt="Put the trash in the trash bin.",
#         embedding=torch.randn(1, 10, device="cuda:0"),
#         attention_mask=torch.ones(1, 10, device="cuda:0")
#     )
#     end_time = time.time()
#     print(f"Time taken to cache embedding: {end_time - start_time} seconds")
#     start_time = time.time()
#     print(cache.load_embedding(prompt="Hello, world!"))
#     end_time = time.time()
#     print(f"Time taken to load embedding: {end_time - start_time} seconds")
#     start_time = time.time()
#     print(cache.load_embedding(prompt="Put the trash in the trash bin."))
#     end_time = time.time()
#     print(f"Time taken to load embedding: {end_time - start_time} seconds")
#     start_time = time.time()
#     print(cache.load_embedding(prompt="Put the trash in the trash bin."))
#     end_time = time.time()
#     print(f"Time taken to load embedding: {end_time - start_time} seconds")
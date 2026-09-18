'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-05-01 18:29:07
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-16 17:31:46
FilePath: /code_new/projects/policy_learning/policy/modules/observation_encoders/siglip.py
Description: 

'''
from typing import Optional

import torch
import torch.nn as nn
from transformers import SiglipVisionModel

class SigLIPVisionEncoder(nn.Module):
    """Vision encoder from Google's SigLIP model."""
    
    def __init__(
        self,
        model_name: str = "google/siglip-so400m-patch14-384",
        device: Optional[str] = None,
    ):
        """Initialize the SigLIP vision encoder.
        
        Args:
            model_name: Name of the pre-trained model to load
            device: Device to load the model on. If None, will use CUDA if available
        """
        super().__init__()
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load the vision encoder directly
        self.model = SiglipVisionModel.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        
        # Load the image processor for correct preprocessing
        # self.processor = SiglipImageProcessor.from_pretrained(model_name)
        
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass through the vision encoder.
        
        Args:
            images: Batch of images of shape (B, C, H, W)
                   Expected to be normalized to [0, 1] and resized to 384x384
        
        Returns:
            Image embeddings of shape (B, D) where D is the embedding dimension
        """
        with torch.no_grad():
            # Preprocess the images
            processed_images = self.preprocess(images)
            
            # Get embeddings
            outputs = self.model(pixel_values=processed_images)
            embeddings = outputs.pooler_output
            
        return embeddings
    
    @property
    def embedding_dim(self) -> int:
        """Get the dimension of the output embeddings."""
        return self.model.config.hidden_size

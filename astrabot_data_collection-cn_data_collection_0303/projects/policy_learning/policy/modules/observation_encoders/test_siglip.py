import torch
import numpy as np
from policy_learning.policy.modules.observation_encoders.siglip import SigLIPVisionEncoder

def test_siglip():
    # Initialize encoder
    encoder = SigLIPVisionEncoder()
    
    # Create random uint8 image
    random_image = np.random.randint(0, 255, size=(1, 3, 384, 384), dtype=np.uint8)
    image_tensor = torch.from_numpy(random_image).float() / 255.0
    
    # Get embeddings and print intermediate shapes
    with torch.no_grad():
        outputs = encoder.model(encoder.preprocess(image_tensor))
        print(f"Hidden states shape: {outputs.hidden_states.shape}")  # Should be [1, 1152, D]
        print(f"Pooler output shape: {outputs.pooler_output.shape}")  # Should be [1, D]
        print(f"Device: {outputs.pooler_output.device}")
    
if __name__ == "__main__":
    test_siglip() 
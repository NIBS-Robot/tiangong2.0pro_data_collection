'''
Author: Si-Yuan Huang
Date: 2025-04-04 08:41:42
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-04 09:55:10
FilePath: /code/policy_learning_pipline/robot_learning/policy/common/test/load_safetensor.py
Description: 

'''
import torch
from safetensors.torch import load_file, save_file


def load_safetensor(path: str) -> dict[str, torch.Tensor]:
    """
    Load a safetensor file as a torch state dict.
    
    Args:
        path: Path to the safetensor file
        
    Returns:
        A dictionary mapping from parameter names to tensors
    """
    return load_file(path)


def save_safetensor(state_dict: dict[str, torch.Tensor], path: str) -> None:
    """
    Save a torch state dict as a safetensor file.
    
    Args:
        state_dict: A dictionary mapping from parameter names to tensors
        path: Path where to save the safetensor file
    """
    save_file(state_dict, path)


if __name__ == "__main__":
    # Example usage
    model = torch.nn.Linear(10, 5)
    state_dict = model.state_dict()
    
    # Save the state dict to a safetensor file
    save_safetensor(state_dict, "model.safetensors")
    
    # Load the state dict from the safetensor file
    loaded_state_dict = load_safetensor("model.safetensors")
    
    # Verify the loaded state dict matches the original
    for key in state_dict:
        assert torch.all(state_dict[key] == loaded_state_dict[key])
    
    print("Safetensor save and load test passed!")
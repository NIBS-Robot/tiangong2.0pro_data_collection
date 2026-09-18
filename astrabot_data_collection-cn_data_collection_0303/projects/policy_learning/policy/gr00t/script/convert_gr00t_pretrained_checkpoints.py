'''
Author: Si-Yuan Huang
Date: 2025-04-04 08:41:42
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-04 09:05:54
FilePath: /code/policy_learning_pipline/robot_learning/policy/gr00t/script/convert_gr00t_pretrained_checkpoints.py
Description: Convert the Isaac-GR00T pretrained checkpoints to the format used by our policy structure.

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
    
    # # Load the state dict from the safetensor file
    loaded_state_dict = load_safetensor("model.safetensors")

    # Create a new empty state dict
    new_state_dict = {}

    # add a new prefix "gr00t_model." to all keys in the loaded_state_dict
    for key, value in loaded_state_dict.items():
        new_key = f"gr00t_model.{key}"
        new_state_dict[new_key] = value

    # save the new state dict to a new safetensor file
    save_safetensor(new_state_dict, "gr00t_model.safetensors")

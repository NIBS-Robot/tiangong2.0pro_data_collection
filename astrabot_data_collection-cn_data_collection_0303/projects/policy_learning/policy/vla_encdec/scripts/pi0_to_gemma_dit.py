'''
Author: jinhong.yu yjh849625800@gmail.com
Date: 2025-04-20 17:11:01
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-04-20 21:41:25
FilePath: /robot_learning/robot_learning/policy/vla_encdec/scripts/pi0_to_gemma_dit.py
Description: 
'''

import torch
from safetensors.torch import load_file, save_file


def main():
    paligemma_dit_ckpt = "/home/hsy/temp_code/code/projects/robot_learning/outputs/paligemma_dit.safetensors"
    pi0_ckpt = "/media/hsy/t7-hsy/test_model/pi0_ckpt_updated/model.safetensors"
    
    # Read the paligemma checkpoint (safetensors format)
    state_dict = load_file(paligemma_dit_ckpt)
    

    # Read the pi0 checkpoint (PyTorch format)
    try:
        # Try loading as safetensors first
        pi0_state_dict = load_file(pi0_ckpt)
    except ValueError:
        # If that fails, load as PyTorch checkpoint
        pi0_state_dict = torch.load(pi0_ckpt, map_location='cpu')
        if 'state_dict' in pi0_state_dict:  # Handle common checkpoint format
            pi0_state_dict = pi0_state_dict['state_dict']
    
    # pi0_state_dict_changed = pi0_state_dict.copy()
    prefix_in_paligemma = "model.encoders.visual_language.model."
    prefix_in_pi0 = "model.paligemma_with_expert.paligemma."
    count_in_paligemma = 0
    for key, value in pi0_state_dict.items():
        if key.startswith(prefix_in_pi0):
            new_key = key.replace(prefix_in_pi0, prefix_in_paligemma)
            assert new_key in state_dict
            assert state_dict[new_key].shape == value.shape
            original_dtype = state_dict[new_key].dtype
            state_dict[new_key] = value.clone().to(original_dtype)  # important

    for key in list(state_dict.keys()):
        if "normalize" in key:
            state_dict.pop(key)
            print(f"pop normalize {key}")

    save_file(state_dict, "/home/hsy/temp_code/code/projects/robot_learning/outputs/paligemma_dit_pi0.safetensors")


if __name__ == "__main__":
    main()

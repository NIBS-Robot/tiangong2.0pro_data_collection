'''
Author: yin1.wang
Date: 2025-05-19 19:12:51
LastEditors: yin1.wang yin1.wang
LastEditTime: 2025-05-22 16:54:21
FilePath: /wangyin/code_latest/projects/robot_learning/robot_learning/policy/modules/vlm/qwenvl/test_hf_qwen.py
Description: 
'''
import torch

from policy_learning.policy.modules.vlm.qwenvl.qwen_vl_backbone import QwenVLBackboneConfig
from robot_common.utils.utils_fn import init_logging
from rich.console import Console


console = Console()


def test_hf_qwenvl_backbone():
    device = "cuda"
    # model_id = "google/paligemma2-3b-pt-224"
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    model = QwenVLBackboneConfig(
        model_type=model_id,
        model_dtype=torch.bfloat16,
        output_projection_dim=1536,
    ).build()

    model.to(device)
    images = [torch.ones(2, 3, 224, 224, dtype=torch.float32, device=device) * i * 10 for i in range(4)]

    # Create a batch of prompts
    prompts = [
        "Please put the red bowl on the left.",
        "Unstack the bowl and put the red bowl on the right.",
    ]
    
    nbatch = {
        "pixel_values": images,
        "lang_list": prompts,
    }


    # with torch.autocast(device_type=device, dtype=torch.bfloat16):
    outputs, attention_mask = model(nbatch)
    console.print(outputs.shape)
    console.print(attention_mask)


if __name__ == "__main__":
    init_logging()
    test_hf_qwenvl_backbone()

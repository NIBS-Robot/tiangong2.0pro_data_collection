# """
# π0: A Vision-Language-Action Flow Model for General Robot Control

# [Paper](https://www.physicalintelligence.company/download/pi0.pdf)
# [Jax code](https://github.com/Physical-Intelligence/openpi)

# Designed by Physical Intelligence. Ported from Jax by Hugging Face.

# Install pi0 extra dependencies:
# ```bash
# pip install -e ".[pi0]"
# ```

# Example of finetuning the pi0 pretrained model (`pi0_base` in `openpi`):
# ```bash
# python lerobot/scripts/train.py \
# --policy.path=lerobot/pi0 \
# --dataset.repo_id=danaaubakirova/koch_test
# ```

# Example of finetuning the pi0 neural network with PaliGemma and expert Gemma
# pretrained with VLM default parameters before pi0 finetuning:
# ```bash
# python lerobot/scripts/train.py \
# --policy.type=pi0 \
# --dataset.repo_id=danaaubakirova/koch_test
# ```

# Example of using the pi0 pretrained model outside LeRobot training framework:
# ```python
# policy = Pi0Policy.from_pretrained("lerobot/pi0")
# ```

# """
# from collections import deque
# from typing import Any
# import torch
# import torch.nn.functional as F  # noqa: N812
# from torch import Tensor, nn
# from transformers import AutoTokenizer

# from robot_common.constants import (
#     ACTION,
#     OBS_STATE_PREFIX,
#     PROMPT_PREFIX
# )
# # from policy_learning.common.normalize import Normalize, Unnormalize
# from policy_learning.pi0.pi0_config import PI0FastConfig
# from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
# from policy_learning.pi0.model.pi0_flow_model import PI0FlowMatching
# from policy_learning.pi0.utils import (
#     pad_vector,
#     resize_with_pad,
#     # aloha_gripper_from_angular,
#     # aloha_gripper_from_angular_inv,
#     # aloha_gripper_to_angular
# )
# from policy_learning.normalize.factory import make_normalizer


# class PI0FastPolicy(PreTrainedPolicy):
#     """
#     Wrapper class around PI0FlowMatching model to train and run inference within LeRobotDataset.
#     """
#     config_class = PI0FastConfig
#     name = "pi0_fast"

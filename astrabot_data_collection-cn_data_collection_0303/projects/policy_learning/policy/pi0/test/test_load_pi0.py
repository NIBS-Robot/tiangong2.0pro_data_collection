from policy_learning.pi0.pi0_flow_policy import PI0Policy
from robot_common.utils.utils_fn import get_safe_torch_device
from torch import nn
import argparse
import torch
import time


path = argparse.ArgumentParser()
path.add_argument("--path", type=str, default="/scratch/wty/lerobot/ckpts/pi0")
args = path.parse_args()



start_time = time.time()
device = get_safe_torch_device("cuda", log=True)
policy = PI0Policy.from_pretrained(
    pretrained_name_or_path=args.path
)
policy.to(device)
assert isinstance(policy, nn.Module)

print("Policy successfully loaded from checkpoint!")
print(f"Time taken: {time.time() - start_time} seconds")
# Print the gpu memory usage
print(torch.cuda.memory_summary(device=device))

print(policy.config)

print(policy.config.input_features)
print(policy.config.output_features)

print(policy.config.input_features.keys())
print(policy.config.output_features.keys())


from huggingface_hub import login
from lerobot.common.policies.pi0.modeling_pi0 import PI0Policy


login(token="your_token_here")
policy = PI0Policy.from_pretrained("lerobot/pi0")
# action = policy.select_action(batch)

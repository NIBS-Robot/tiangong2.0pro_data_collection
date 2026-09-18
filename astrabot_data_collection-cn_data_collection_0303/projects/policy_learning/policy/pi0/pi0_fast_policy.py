from policy_learning.pi0.pi0_config import PI0FastConfig
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy


class PI0FastPolicy(PreTrainedPolicy):
    """
    Wrapper class around PI0FlowMatching model to train and run inference within LeRobotDataset.
    """
    config_class = PI0FastConfig
    name = "pi0_fast"
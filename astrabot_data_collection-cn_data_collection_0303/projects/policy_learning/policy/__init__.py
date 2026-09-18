"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-18 12:18:49
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-18 22:00:47
FilePath: /rndcode/projects/policy_learning/policy/__init__.py
Description:

All the config should be imported here in order to register the config classes correctly.
"""

from policy_learning.policy.common.policy_configs import PreTrainedConfig

# from policy_learning.policy.diffpo.diffpo_config import (
#     DiffPoUnetConfig,
#     # DiffPoTransformerConfig,
#     # DiffPoGemmaExpertConfig,
# )
# from policy_learning.policy.pi0.pi0_config import (
#     PI0FlowConfig,
#     # PI0FastConfig,
# )
# from policy_learning.policy.gr00t.gr00t_config import (
#     GR00TN1Config,
# )
# from policy_learning.policy.gemma_dit.gemma_dit_config import (
#     GemmaDiTConfig,
# )
from policy_learning.policy.diffpo.dit_policy_config import (
    DiffPoDiTConfig,
    DiffPoViTDiTConfig,
    # VitLanguageDiTConfig,
)

# from policy_learning.policy.vla_encdec.vla_encdec_configs import (
#     PaliGemmaDiTConfig,
# )
# from policy_learning.policy.pi0_jax.pi0_jax_config import (
#     Pi0JaxConfig
# )
from policy_learning.policy.smolvla.smolvla_config import (
    SmolVLAConfig,
)
from policy_learning.policy.lbm.lbm_policy_config import (
    LBMPolicyConfig,
)

__all__ = [
    "PreTrainedConfig",
    # "DiffPoUnetConfig",
    # "DiffPoTransformerConfig",
    # "DiffPoGemmaExpertConfig",
    # "PI0FlowConfig",
    "DiffPoDiTConfig",
    "DiffPoViTDiTConfig",
    # "VitLanguageDiTConfig",
    # "GR00TN1Config",
    # "GemmaDiTConfig",
    # "PaliGemmaDiTConfig",
    # "Pi0JaxConfig",
    "SmolVLAConfig",
    "LBMPolicyConfig",
]

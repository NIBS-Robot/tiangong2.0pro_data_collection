'''
Author: Tianyou Wang
Date: 2025-03-31 09:39:29
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-05 14:38:46
FilePath: /rndcode/projects/policy_learning/policy/diffpo/archive/diffpo_gemma_policy.py
Description: 

'''
########################################################
# diffpo_gemma_policy.py TODO: This is not working for the time being.
########################################################

import torch
import logging
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from robot_common.constants import ACTION
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.diffpo.diffpo_config import DiffPoGemmaConfig
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.diffpo.model.diffpo_gemma_model import DiffPoGemmaModel


class DiffPoGemmaPolicy(PreTrainedPolicy):
    """
    Diffusion Policy using a GEMMA-based transformer model
    with a separate obs -> KV encoder and suffix expert
    in Pi0's partial-causal style.
    """
    config_class = DiffPoGemmaConfig
    name = "diffpo_gemma"

    def __init__(
        self,
        config: DiffPoGemmaConfig,
        dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.diffpo_model = DiffPoGemmaModel(
            shape_meta={**config.input_features, **config.output_features},
            config=config
        )

        self.normalizer = LinearNormalizer()
        self.queues = None

        logging.info("Input features to policy: {}".format(
            ", ".join(config.input_features.keys())
        ))
        logging.info("Output features from policy: {}".format(
            ", ".join(config.output_features.keys())
        ))

    def get_optim_params(self):
        return self.diffpo_model.parameters()

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, None]:
        batch = self.normalizer.normalize(batch)
        loss = self.diffpo_model.compute_loss(batch)
        return loss, None

    @torch.no_grad()
    def predict_action(
        self, batch: dict[str, torch.Tensor]
    ) -> ActionPredictionOutput:
        batch = self.normalizer.normalize(batch)
        naction = self.diffpo_model.predict_action(batch)
        action = self.normalizer[ACTION].unnormalize(naction)
        return ActionPredictionOutput(action=action)

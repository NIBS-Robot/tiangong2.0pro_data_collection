'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-06 17:02:47
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-26 11:55:30
FilePath: /rndcode/projects/policy_learning/script/eval.py
Description:
'''

import torch
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from pathlib import Path
from matplotlib import pyplot as plt
from robot_common.utils.wandb_utils import WandBLogger
from robot_common.utils.pytorch_util import dict_apply
from robot_common.constants import ACTION
from robot_common.utils.plot_utils import plot_2d_translation


def rollout():
    """
    Reserved for simulators.
    """
    return


@torch.no_grad
def eval_on_sampled_trajectory(
    step: int,
    policy: PreTrainedPolicy,
    sampled_batch: dict[str, torch.Tensor],
    device: torch.device,
    output_dir: Path | str,
    wandb_logger: WandBLogger | None = None,
    plot_trajectory: str | None = None,
):
    """
    Rollout with sampled batch and plot the translation of the action.
    TODO: This is a very naive implementation.
    """
    batch = dict_apply(
        sampled_batch,
        lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x,
    )
    gt_action = batch.pop(ACTION)

    result = policy.predict_action(batch)
    pred_action = result.action

    # Log the error of the rollout.
    # TODO: This is based on the assumption
    # that the first 3 dimensions are the translation.
    pos_err = (
        torch.sqrt(
            torch.sum(
                torch.nn.functional.mse_loss(
                    gt_action[..., :3], pred_action[..., :3], reduction="none"
                ),
                dim=-1,
            )
        )
        .mean()
        .item()
    )
    mse_err = torch.nn.functional.mse_loss(gt_action, pred_action).item()
    eval_result_dict = {
        "mse_err": mse_err,
        "position_err": pos_err,
    }
    if wandb_logger is not None:
        wandb_logger.log_dict(eval_result_dict, step, mode="eval")

    # Plot the action translation dimension scatter plot.
    match plot_trajectory:
        case '2d':
            fig, _ = plot_2d_translation(
                pred_action, gt_action, output_dir=output_dir, step=step
            )
            if wandb_logger is not None:
                wandb_logger.log_image(fig, step, mode="eval", tag="rollout")
            plt.close(fig)
        case '3d':
            raise NotImplementedError("3D trajectory plot is not implemented yet.")
        case None:
            return


EVAL_FN_MAP = {
    "sample_trajectory": eval_on_sampled_trajectory,
}
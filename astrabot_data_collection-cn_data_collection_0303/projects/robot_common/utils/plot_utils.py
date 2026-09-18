"""
Author: Si-Yuan Huang
Date: 2024-12-05 14:10:17
LastEditors: Si-Yuan Huang
LastEditTime: 2024-12-10 19:55:41
FilePath: /dp_learning/dp_learning/common/plot_utils.py
Description: Plotting prediction
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import torch
from pathlib import Path


def plot_2d_translation(
    pred_action: np.ndarray | torch.Tensor,
    gt_action: np.ndarray | torch.Tensor,
    output_dir: Path | str | None = None,
    step: int = -1,
    fig: plt.Figure | None = None,
    axs: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    TODO: Make this function more general.
    """
    if fig is None or axs is None:
        fig, axs = plt.subplots(1, 3, figsize=(10, 4))
    # Assuming gt_action and pred_action have shape [B, T, Da]
    # and we are plotting the first sample in the batch
    if isinstance(gt_action, torch.Tensor):
        gt_action_sample = gt_action[0].detach().cpu().numpy()
        # print(f"ngt_action_sample: {gt_action_sample}")
    else:
        gt_action_sample = gt_action
    if isinstance(pred_action, torch.Tensor):
        pred_action_sample = pred_action[0].detach().cpu().numpy()
    else:
        pred_action_sample = pred_action
    # x-y scatter plot
    axs[0].scatter(
        gt_action_sample[:, 0], gt_action_sample[:, 1], label="GT", alpha=0.5
    )
    axs[0].scatter(
        pred_action_sample[:, 0], pred_action_sample[:, 1], label="Pred", alpha=0.5
    )
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("y")
    axs[0].legend()
    axs[0].set_title("Traj on x-y plane {}".format(step))
    # y-z scatter plot
    axs[1].scatter(
        gt_action_sample[:, 1], gt_action_sample[:, 2], label="GT", alpha=0.5
    )
    axs[1].scatter(
        pred_action_sample[:, 1], pred_action_sample[:, 2], label="Pred", alpha=0.5
    )
    axs[1].set_xlabel("y")
    axs[1].set_ylabel("z")
    axs[1].legend()
    axs[1].set_title("Traj on y-z plane {}".format(step))
    # z-x scatter plot
    axs[2].scatter(
        gt_action_sample[:, 2], gt_action_sample[:, 0], label="GT", alpha=0.5
    )
    axs[2].scatter(
        pred_action_sample[:, 2], pred_action_sample[:, 0], label="Pred", alpha=0.5
    )
    axs[2].set_xlabel("z")
    axs[2].set_ylabel("x")
    axs[2].legend()
    axs[2].set_title("Traj on z-x plane {}".format(step))
    fig.tight_layout()
    if output_dir is not None:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        fig.savefig(os.path.join(output_dir, "plot_sampled_traj_{}.jpg".format(step)))
    return fig, axs


def plot_quad(pred_action, gt_action, plot_dir, idx=0, To=2):
    print(pred_action.shape)
    print(gt_action.shape)
    gt_action_sample = gt_action.detach().cpu().numpy()
    pred_action_sample = pred_action.detach().cpu().numpy()
    for i in range(pred_action.shape[1]):
        plt.plot(
            np.arange(pred_action_sample.shape[0]),
            pred_action_sample[:, i],
            label=f"dim {i}",
            c="blue",
        )
        plt.plot(
            np.arange(gt_action_sample.shape[0]),
            gt_action_sample[:, i],
            label=f"gt dim {i}",
            c="orange",
        )
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "quad_plot_{}.png".format(idx)))
    print("saving plot at: ", os.path.join(plot_dir, "quad_plot_{}.png".format(idx)))
    # close fig:
    plt.close()

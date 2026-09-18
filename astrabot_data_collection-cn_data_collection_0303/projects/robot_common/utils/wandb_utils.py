import logging
import os
import re
from glob import glob
from pathlib import Path
from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from termcolor import colored
from robot_common.constants import PRETRAINED_MODEL_DIR
from policy_learning.training.train_configs import TrainPipelineConfig
import wandb
import numpy as np
import collections
# from accelerate import Accelerator


os.environ["WANDB_SILENT"] = "True"


def cfg_to_group(
    cfg: TrainPipelineConfig, return_list: bool = False
) -> list[str] | str:
    """Return a group name for logging. Optionally returns group name as list."""
    lst = [
        f"policy:{cfg.policy.type}",
        # f"dataset:{cfg.dataset.repo_id}",
        f"seed:{cfg.seed}",
    ]
    # if cfg.env is not None:
    #     lst.append(f"env:{cfg.env.type}")
    return lst if return_list else "-".join(lst)


def get_wandb_run_id_from_filesystem(log_dir: Path) -> str:
    # Get the WandB run ID.
    paths = glob(str(log_dir / "wandb/latest-run/run-*"))
    if len(paths) != 1:
        raise RuntimeError("Couldn't get the previous WandB run ID for run resumption.")
        # return None
    match = re.search(r"run-([^\.]+).wandb", paths[0].split("/")[-1])
    if match is None:
        raise RuntimeError("Couldn't get the previous WandB run ID for run resumption.")
        # return None
    wandb_run_id = match.groups(0)[0]
    return wandb_run_id


def get_safe_wandb_artifact_name(name: str):
    """WandB artifacts don't accept ":" or "/" in their name."""
    return name.replace(":", "_").replace("/", "_")


class WandBLogger:
    """A helper class to log object using wandb."""

    # These two classmethods is for accelerate parallel training.
    # @classmethod
    # def _get_init_kwargs(cls, cfg: TrainPipelineConfig):
    #     """Get the init kwargs for wandb.init."""
    #     wandb_run_id = (
    #         cfg.wandb.run_id
    #         if cfg.wandb.run_id
    #         else get_wandb_run_id_from_filesystem(cfg.output_dir) if cfg.resume else None
    #     )
    #     return {
    #         "id": wandb_run_id,
    #         "dir": str(cfg.output_dir),
    #         # "project": cfg.wandb.project,
    #         "entity": cfg.wandb.entity,
    #         "name": cfg.job_name,
    #         "notes": cfg.wandb.notes,
    #         "tags": cfg_to_group(cfg, return_list=True),
    #         "config": cfg.to_dict(),
    #         # TODO(lerobot): try set to True
    #         "save_code": False,
    #         # TODO(lerobot): split train and eval, and run async eval with job_type="eval"
    #         "job_type": "train_eval",
    #         "resume": "must" if cfg.resume else None,
    #     }

    # @classmethod
    # def init_accelerate(cls, accelerator: Accelerator, wandb_kwargs: dict):
    #     """
    #     This should only be called by the main process.
    #     """
    #     cls.cfg = wandb_kwargs["config"]
    #     cls.log_dir = wandb_kwargs["dir"]
    #     cls.job_name = wandb_kwargs["name"]
    #     # self.env_fps = cfg.env.fps if cfg.env else None
    #     cls._group = "-".join(wandb_kwargs["tags"])

    #     os.makedirs(cls.log_dir, exist_ok=True)
    #     logging.info(colored("Logs will be synced with wandb.", "blue", attrs=["bold"]))
    #     logging.info(
    #         f"Track this run --> {colored(wandb.run.get_url(), 'yellow', attrs=['bold'])}"
    #     )
    #     cls._wandb = accelerator
    #     return cls


    def __init__(self, cfg: TrainPipelineConfig, output_dir: str | None = None):
        self.cfg = cfg.wandb
        self.log_dir = output_dir if output_dir is not None else cfg.output_dir
        self.job_name = cfg.job_name
        # self.env_fps = cfg.env.fps if cfg.env else None
        self._group = cfg_to_group(cfg)

        # Important to ensure that the log_dir exists.
        # Or the wandb will not be able to log the artifacts.
        os.makedirs(self.log_dir, exist_ok=True)

        # Set up WandB.
        wandb_run_id = (
            cfg.wandb.run_id
            if cfg.wandb.run_id
            else get_wandb_run_id_from_filesystem(self.log_dir) if cfg.resume else None
        )

        wandb_run = wandb.init(
            id=wandb_run_id,
            dir=str(self.log_dir),
            project=self.cfg.project,
            entity=self.cfg.entity,
            name=self.job_name,
            notes=self.cfg.notes,
            tags=cfg_to_group(cfg, return_list=True),
            config=cfg.to_dict(),
            # TODO(lerobot): try set to True
            save_code=False,
            # TODO(lerobot): split train and eval, and run async eval with job_type="eval"
            job_type="train_eval",
            resume="allow" if cfg.resume else None,
        )
        wandb.config.update(
            {
                "output_dir": str(self.log_dir),
            },
            allow_val_change=True
        )
        logging.info(colored("Logs will be synced with wandb.", "blue", attrs=["bold"]))
        logging.info(
            f"Track this run --> {colored(wandb.run.get_url(), 'yellow', attrs=['bold'])}"
        )
        self._wandb = wandb_run

        # update the run_id in the config
        cfg.wandb.run_id = wandb.run.id

    def log_policy(self, checkpoint_dir: Path):
        """Checkpoints the policy to wandb."""
        if self.cfg.disable_artifact:
            return

        step_id = checkpoint_dir.name
        artifact_name = f"{self._group}-{step_id}"
        artifact_name = get_safe_wandb_artifact_name(artifact_name)
        artifact = self._wandb.Artifact(artifact_name, type="model")
        artifact.add_file(
            checkpoint_dir / PRETRAINED_MODEL_DIR / SAFETENSORS_SINGLE_FILE
        )
        self._wandb.log_artifact(artifact)

    def log_dict(self, d: dict, step: int, mode: str = "train"):
        if mode not in {"train", "eval"}:
            raise ValueError(mode)

        for k, v in d.items():
            if not isinstance(v, (int, float, str)):
                logging.warning(
                    f'WandB logging of key "{k}" was ignored as its type is not handled by this wrapper.'
                )
                continue
            self._wandb.log({f"{mode}/{k}": v}, step=step)

    def log_video(self, video_path: str, step: int, mode: str = "train"):
        if mode not in {"train", "eval"}:
            raise ValueError(mode)

        wandb_video = wandb.Video(video_path, fps=self.env_fps, format="mp4")
        self._wandb.log({f"{mode}/video": wandb_video}, step=step)

    def log_image(self, image: str, step: int, mode: str = "train", tag: str = "image"):
        if mode not in {"train", "eval"}:
            raise ValueError(mode)

        wandb_image = wandb.Image(image)
        self._wandb.log({f"{mode}/{tag}": wandb_image}, step=step)


    def log_rollout(self, log_data: dict, step: int, env_name: str):
        """Log rollout results to wandb.
        
        Args:
            log_data: Dictionary containing metrics and videos to be logged
            step: Current training step
        """
        # if mode not in {"train", "test"}:
        #     raise ValueError(mode)
        
        for k, v in log_data.items():
            if isinstance(v, wandb.Video):
                self._wandb.log({f"rollout/{env_name}/{k}": v}, step=step)
            else:
                self._wandb.log({f"rollout/{env_name}/{k}": v}, step=step)
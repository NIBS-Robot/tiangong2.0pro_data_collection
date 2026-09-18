"""
Author: junhao.tu junhao.tu@umich.edu
Date: 2025-07-09 18:19:27
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-14 16:05:52
FilePath: /code/projects/robot_learning/robot_learning/script/train_jax_sim.py
Description: Training script with JAX with simulation data

# H100 server: the gpu supported rollout is not supported.
MUJOCO_GL=osmesa \
PYOPENGL_PLATFORM=osmesa \
CUDA_VISIBLE_DEVICES=1,2,3 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 \
uv run robot_learning/script/train_jax_sim.py \
  --env.type=mimic_test \
  --steps=1600 \
  --dataset.type=lerobot \
  --dataset.video_backend=decord \
  --dataset.root=/nas/datasets/simulation_datasets/robomimic/test/merge_test \
  --dataset.load_additional_info=true \
  --dataset.load_prompt_keys=true \
  --dataloader.collate_fn=jax_prompt_collator \
  --policy.type=pi0_jax \
  --policy.freq=10 \
  --robot_setup.type=mimic_singlearm_pi0_jax \
  --wandb.project=pi0_jax_merge_datasets \
  --job_name=mimic_singlearm_pi0_jax \
  --dataloader.batch_size=32 \
  --dataloader.num_workers=4 \
  --save_freq=200

# 4090 and 5090 workstation are not supported, due to the limited memory.
"""

import os
import torch
from tqdm import tqdm
import multiprocessing
import copy
from typing import Any, Tuple
import dataclasses
import functools
import platform
import numpy as np
import matplotlib.pyplot as plt
import logging
from pathlib import Path
from termcolor import colored
import shutil
import json

# JAX imports
import jax
import jax.numpy as jnp
import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import optax

# Local imports
from policy_learning.training.train_configs import TrainPipelineConfig
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.dataset.factory import make_training_dataset
from policy_learning.training.sampler.dataset_sampler import TaskLabeledSegmentSampler
from policy_learning.config import parser
from robot_common.constants import PROMPT_PREFIX
from robot_common.utils.wandb_utils import WandBLogger
import policy_learning.training.collate.jax_dataset_collate_fn  # noqa: F401

# Pi0-JAX imports
import policy_learning.policy.pi0_jax.models.model as _model
import policy_learning.policy.pi0_jax.shared.nnx_utils as nnx_utils
import policy_learning.policy.pi0_jax.shared.array_typing as at
import policy_learning.policy.pi0_jax.training.checkpoints as _checkpoints
import policy_learning.policy.pi0_jax.training.optimizer as _optimizers
import policy_learning.policy.pi0_jax.shared.download as _download
import policy_learning.policy.pi0_jax.models.tokenizer as _tokenizer
import policy_learning.policy.pi0_jax.training.sharding as sharding
import policy_learning.policy.pi0_jax.training.utils as training_utils
import policy_learning.policy.pi0_jax.training.weight_loaders as _weight_loaders
from policy_learning.policy.pi0_jax.models.pi0_transforms import pad_to_dim

# Initialize the model and its parameters
from policy_learning.policy.pi0_jax.pi0_base_policy import Pi0JaxPolicy
from policy_learning.policy.pi0_jax.pi0_jax_config import Pi0JaxConfig

# Simulation imports
from simulation.env.robomimic.robomimic_image_runner import RobomimicImageRunner
from simulation.env.robomimic.robomimic_task_configs import MimicSingleArmPI0JaxTaskConfig
from simulation.env.robomimic.robomimic_data_configs import MimicSingleArmPI0JaxDataConfig
from simulation.env.robomimic.utils.utils import get_sim_meta

# Register numpy types for draccus serialization
import draccus
draccus.encode.register(np.bool_, lambda x: bool(x))
draccus.encode.register(np.integer, lambda x: int(x))
draccus.encode.register(np.floating, lambda x: float(x))
draccus.encode.register(np.ndarray, lambda x: x.tolist())

# Set these BEFORE any other imports!
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"
os.environ["DISPLAY"] = ":0"
os.environ['JAX_TRACEBACK_FILTERING'] = 'off'

def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {
        "DEBUG": "D",
        "INFO": "I",
        "WARNING": "W",
        "ERROR": "E",
        "CRITICAL": "C",
    }

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)

def _load_weights_and_validate(
    loader: _weight_loaders.WeightLoader, params_shape: at.Params
) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(
        expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True
    )

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {
            k: v
            for k, v in traverse_util.flatten_dict(loaded_params).items()
            if not isinstance(v, jax.ShapeDtypeStruct)
        }
    )

def init_train_state(
    config: PreTrainedConfig,
    init_rng: at.KeyArrayLike,
    mesh: jax.sharding.Mesh,
    resume: bool,
) -> Tuple[training_utils.TrainState, Any]:
    """Initialize the training state for the Pi0-JAX model"""
    optimizer = config.get_optimizer_preset()
    lr_schedule = config.get_scheduler_preset()
    # Create optimizer
    tx = _optimizers.create_optimizer(optimizer, lr_schedule, weight_decay_mask=None)

    # create pi0 policy
    # TODO (Jihai): need refactor this part. In pi0-jax, they have model/model config.
    # I combine everything in policy which is not good.
    pi0_config = Pi0JaxConfig()
    pi0_policy = Pi0JaxPolicy(
        model=None,
        config=pi0_config,
        rng=jax.random.key(0),  # use a fixed key
    )

    def init(
        rng: at.KeyArrayLike, partial_params: at.Params | None = None
    ) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)

        # use the created pi0_policy
        model = pi0_policy.create(rng=model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)

        # no freeze filter for now
        filter_value = nnx.Nothing()

        params = nnx_utils.state_map(
            params, filter_value, lambda p: p.replace(p.value.astype(jnp.bfloat16))
        )

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(pi0_policy.trainable_filter)),
            ema_decay=pi0_config.ema_decay,
            ema_params=None if pi0_config.ema_decay is None else params,
        )

    try:
        with at.disable_typechecking():
            train_state_shape = jax.eval_shape(init, init_rng)
        state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

        if resume:
            return train_state_shape, state_sharding

        # use pi0_policy.weight_loader
        partial_params = _load_weights_and_validate(
            pi0_policy.weight_loader, train_state_shape.params.to_pure_dict()
        )
        replicated_sharding = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec()
        )

        with at.disable_typechecking():
            train_state = jax.jit(
                init,
                donate_argnums=(1,),
                in_shardings=replicated_sharding,
                out_shardings=state_sharding,
            )(init_rng, partial_params)

        return train_state, state_sharding

    except Exception as e:
        logging.error(f"Error in init_train_state: {e}")
        logging.error("TrainState initialization failed. Checking TrainState fields...")

        # Print the expected fields of TrainState
        for field in dataclasses.fields(training_utils.TrainState):
            logging.error(f"Field {field.name}: {field.type}")

        raise

def train_step(
    cfg: PreTrainedConfig,
    rng: at.KeyArrayLike,
    train_state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    """Perform a single training step."""
    observation, actions = batch

    model = nnx.merge(train_state.model_def, train_state.params)
    model.train()
    
    # create pi0 policy
    pi0_config = Pi0JaxConfig()
    pi0_policy = Pi0JaxPolicy(
        model=None,
        config=pi0_config,
        rng=jax.random.key(0)  # use a fixed key
    )

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
    ):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)

        return jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, train_state.step)

    # Log batch information
    logging.info(f"Batch observation shape: {jax.tree_map(lambda x: x.shape, observation)}")
    logging.info(f"Batch actions shape: {jax.tree_map(lambda x: x.shape, actions)}")

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, pi0_policy.trainable_filter)
    
    try:
        loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(
            model, train_rng, observation, actions
        )
    except Exception:
        logging.error("Error in forward/backward pass:", exc_info=True)
        raise
    params = train_state.params.filter(pi0_policy.trainable_filter)
    updates, new_opt_state = train_state.tx.update(grads, train_state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)
    
    with at.disable_typechecking():
        new_state = dataclasses.replace(
            train_state,
            step=train_state.step + 1,
            params=new_params,
            opt_state=new_opt_state,
        )
    if train_state.ema_decay is not None:
        with at.disable_typechecking():
            new_state = dataclasses.replace(
                new_state,
                ema_params=jax.tree.map(
                    lambda old, new: train_state.ema_decay * old
                    + (1 - train_state.ema_decay) * new,
                    train_state.ema_params,
                    new_params,
                ),
            )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    return new_state, info

@at.typecheck
def plot_action_scatter(gt_actions: np.ndarray, pred_actions: np.ndarray, step: int, plot_dir: str, wandb_logger: WandBLogger):
    """Create scatter plots comparing ground truth and predicted actions."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot first trajectory in batch
    gt_sample = gt_actions[0].reshape(-1, gt_actions.shape[-1])
    pred_sample = pred_actions[0].reshape(-1, pred_actions.shape[-1])

    # x-y scatter plot
    axs[0].scatter(gt_sample[:, 0], gt_sample[:, 1], label='Ground Truth', alpha=0.5)
    axs[0].scatter(pred_sample[:, 0], pred_sample[:, 1], label='Prediction', alpha=0.5)
    axs[0].set_xlabel('x')
    axs[0].set_ylabel('y')
    axs[0].legend()
    axs[0].set_title(f'x-y Scatter Plot (Step {step})')

    # y-z scatter plot
    axs[1].scatter(gt_sample[:, 1], gt_sample[:, 2], label='Ground Truth', alpha=0.5)
    axs[1].scatter(pred_sample[:, 1], pred_sample[:, 2], label='Prediction', alpha=0.5)
    axs[1].set_xlabel('y')
    axs[1].set_ylabel('z')
    axs[1].legend()
    axs[1].set_title(f'y-z Scatter Plot (Step {step})')

    # z-x scatter plot
    axs[2].scatter(gt_sample[:, 2], gt_sample[:, 0], label='Ground Truth', alpha=0.5)
    axs[2].scatter(pred_sample[:, 2], pred_sample[:, 0], label='Prediction', alpha=0.5)
    axs[2].set_xlabel('z')
    axs[2].set_ylabel('x')
    axs[2].legend()
    axs[2].set_title(f'z-x Scatter Plot (Step {step})')

    plt.tight_layout()
    plot_path = os.path.join(plot_dir, f'action_scatter_plot_{step}.jpg')
    plt.savefig(plot_path)
    wandb_logger.log_image(plot_path, step, mode="train", tag="action_scatter_plots")
    plt.close()

@parser.wrap()
def main(cfg: TrainPipelineConfig):
    # Basic setup
    cfg.validate()
    os.makedirs(cfg.output_dir, exist_ok=True)
    print(colored(f"cfg.policy.use_relative_action: {cfg.policy.use_relative_action}", "red"))
    # Create dataset
    logging.info("Creating training dataset")
    dataset = make_training_dataset(cfg)

    # Create the tokenizer to use later in the dataloader
    tokenizer = _tokenizer.PaligemmaTokenizer(48)

    logging.info(f"Dataset type: {type(dataset)}")
    for key in dataset[0].keys():
        print(f"Dataset key: {key}")
        print(f"Dataset value type: {type(dataset[0][key])}")
        if isinstance(dataset[0][key], dict):
            print(
                f"Dataset value '{key}' is a dict with keys: {list(dataset[0][key].keys())}"
            )
            for sub_key, value in dataset[0][key].items():
                if hasattr(value, "shape"):
                    print(f"  - Sub-key '{sub_key}' shape: {value.shape}")
                else:
                    print(f"  - Sub-key '{sub_key}' type: {type(value)}")
        elif hasattr(dataset[0][key], "shape"):
            print(f"Dataset value '{key}' shape: {dataset[0][key].shape}")
        else:
            print(f"Dataset value '{key}' type: {type(dataset[0][key])}")

    # Update states.json with new action statistics from action_states.json
    # new action_states.json file generated by make_training_dataset
    action_states_path = Path(cfg.dataset.root) / "meta" / "action_stats.json"
    states_path = (
        Path(cfg.dataset.root) / "rel_pose" / "stats.json"
    )  # original states.json file
    meta_states_path = (
        Path(cfg.dataset.root) / "meta" / "stats.json"
    )  # fallback states.json file

    # If rel_pose/states.json doesn't exist, copy from meta/states.json
    if not states_path.exists() and meta_states_path.exists():
        logging.info(
            f"states.json not found in rel_pose directory, copying from meta directory"
        )
        # Ensure the rel_pose directory exists
        states_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(meta_states_path, states_path)
        logging.info(
            f"Successfully copied states.json from {meta_states_path} to {states_path}"
        )

    if action_states_path.exists() and states_path.exists():
        logging.info(
            "Updating states.json with new action statistics from action_states.json"
        )

        # read new action_states.json
        with open(action_states_path, "r") as f:
            new_action_stats = json.load(f)

        # read original states.json
        with open(states_path, "r") as f:
            existing_states = json.load(f)

        # Process both action_left and action_right
        action_keys = ["action_left", "action_right"]
        updated_keys = []

        for action_key in action_keys:
            if action_key in new_action_stats:
                new_action_data = new_action_stats[action_key]
                # extract stats from new action_states.json
                if isinstance(new_action_data, list) and len(new_action_data) > 0:
                    new_stats = new_action_data[0].get("stats", {})
                    if new_stats:
                        # directly replace action stats in states.json with new stats
                        existing_states[action_key] = new_stats
                        updated_keys.append(action_key)
                        logging.info(f"Successfully updated {action_key} stats")
                        print(f"New {action_key} stats: {new_stats}")
                    else:
                        logging.warning(f"No stats found in new {action_key} data")
                else:
                    logging.warning(f"New {action_key} data format is not as expected")
            else:
                logging.warning(f"No {action_key} found in action_states.json")

        # Save updated states.json if any keys were updated
        if updated_keys:
            with open(states_path, "w") as f:
                json.dump(existing_states, f, indent=4)
            logging.info(
                f"Successfully updated states.json with {updated_keys} statistics"
            )
        else:
            logging.warning("No action statistics were updated")
    else:
        if not action_states_path.exists():
            logging.warning(f"action_states.json not found at {action_states_path}")
        if not states_path.exists():
            logging.warning(f"states.json not found at {states_path}")
            if not meta_states_path.exists():
                logging.warning(
                    f"Fallback states.json also not found at {meta_states_path}"
                )

    # Setup JAX
    logging.info(f"Running on: {platform.node()}")
    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))
    
    # Create JAX RNG keys
    if cfg.seed is None:
        raise ValueError("seed cannot be None")
    rng = jax.random.key(cfg.seed)
    train_rng, init_rng = jax.random.split(rng)
    
    # FSDP configuration
    # TODO (junhao): need to change this to the number of devices in the cluster
    fsdp_devices = jax.local_device_count() 

    # Create JAX mesh for distributed training
    mesh = sharding.make_mesh(fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize checkpoint manager
    try:
        checkpoint_dir = str(Path(cfg.output_dir) / "checkpoints")
        logging.info(f"Checkpoint directory: {checkpoint_dir}")
        checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
            checkpoint_dir,
            keep_period=cfg.save_freq,
            overwrite=cfg.overwrite,
            resume=cfg.resume,
        )
        logging.info(f"Checkpoint manager initialized. Resuming: {resuming}")
    except Exception as e:
        logging.error(f"Error initializing checkpoint manager: {e}")
        logging.warning("Continuing without checkpoint functionality")
        checkpoint_manager = None
        resuming = False
    
    print("checkpoint_manager type:", type(checkpoint_manager))

    # Create RobomimicImageRunner for rollout
    runners = []
    # if cfg.env.type == "mimic_test":
    try:
        shape_meta, env_meta, task_runners = get_sim_meta(cfg.dataset.root)

        # init a runner for each task
        for runner_task_name in task_runners:
            runner_env_meta = copy.deepcopy(env_meta)
            runner_env_meta['env_name'] = runner_task_name

            logging.info(f"Setting up runner for task {runner_task_name}")
            runner = RobomimicImageRunner(
                output_dir=cfg.output_dir,
                dataset_path=cfg.dataset.root,
                env_meta=runner_env_meta,
                shape_meta=shape_meta,
                data_cfg=MimicSingleArmPI0JaxDataConfig(),
                task_cfg=MimicSingleArmPI0JaxTaskConfig(),
                n_obs_steps=cfg.env.n_obs_steps,
                n_action_steps=cfg.env.n_action_steps,
                n_train=cfg.env.n_train,
                n_train_vis=cfg.env.n_train_vis,
                n_test=cfg.env.n_test,
                n_test_vis=cfg.env.n_test_vis,
                max_steps=cfg.env.max_steps,
                render_obs_key=cfg.env.render_obs_key,
                fps=cfg.env.fps,
                crf=cfg.env.crf,
                abs_action=cfg.env.abs_action,
                device_num=cfg.env.device_num,
            )
            runners.append(runner)
            logging.info(f"Initialized runner for task {runner_task_name}")
        logging.info(f"Initialized {len(runners)} runners for simulation")
    except Exception as e:
        logging.error(f"Error initializing RobomimicImageRunner: {e}")
        logging.warning("Continuing without rollout functionality")
        runners = []

    # Initialize wandb logger for rollout logging
    wandb_logger = None
    if cfg.wandb.enable:
        wandb_logger = WandBLogger(cfg)

    # Initialize the training state
    train_state, train_state_sharding = init_train_state(
        config=cfg.policy,
        init_rng=init_rng,
        mesh=mesh,
        resume=resuming,
    )

    jax.block_until_ready(train_state)
    logging.info("Initialized train state")
    
    # Resume training if needed
    if cfg.resume:
        logging.info("Resuming from checkpoint is not yet implemented for JAX model")
    
    if cfg.dataloader.num_workers > 0:
        mp_context = multiprocessing.get_context("spawn")
    else:
        mp_context = None
    
    print("dataset keys: ", dataset[0].keys())
    if "task" in dataset[0].keys():
        print("prompt: ", dataset[0]["task"])

    sampler = TaskLabeledSegmentSampler(
        dataset=dataset,
        breakpoint_key="breakpoints",
        status_key="task_status",
        acceptable_statuses=["success", "recovered"],
    )

    # dataset.cache_video()
    data_loader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.dataloader.num_workers,
        batch_size=cfg.dataloader.batch_size // jax.process_count(),
        shuffle=False,
        sampler=sampler,
        pin_memory=False,
        multiprocessing_context=mp_context,
        drop_last=True,
        persistent_workers=cfg.dataloader.num_workers > 0,
        collate_fn=cfg.dataloader.collate_fn,
    )
    model_preprocessor = cfg.robot_setup.data_transform.model_preprocessor

    # TODO (Jihai): need refactor this part.
    # This part is used to load the normalization stats.
    # This part need to convert to our pipeline's implementation.
    import robot_learning.policy.pi0_jax.shared.normalize as _normalize
    from robot_learning.policy.pi0_jax.transforms import Normalize

    data_assets_dir = str(Path(cfg.dataset.root) / "rel_pose")
    norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
    print("norm_stats: ", norm_stats)
    # pi0_config = Pi0JaxConfig()
    # input_features, output_features = cfg.robot_setup.policy_features
    # logging.info(colored(f"Policy input features: {input_features}", "blue"))
    # logging.info(colored(f"Policy output features: {output_features}", "blue"))
    # kwargs = {}
    # kwargs["dataset_stats"] = dataset.meta.stats
    # pi0_config.output_features = output_features
    # pi0_config.input_features = input_features
    # pi0_policy = Pi0JaxPolicy(
    #     model=None,
    #     config=pi0_config,
    #     rng=jax.random.key(0)  # use a fixed key
    # )
    # pi0_policy.set_normalizer(pi0_policy.get_normalizer(dataset.meta.stats))

    # TODO (Jihai): probably need refactor this part.
    # This part is used to pad state and actions to the desired dimension which is 32 
    # and Yield observation and actions with appropriate sharding
    # This part also reponsible for tokenizing the prompt and convert to jax array.
    # Normalization is also applied here. (still using pi0-jax implementation of normalization)
    class DataLoaderImpl:
        def __init__(self, data_loader, sharding=None, norm_stats=None):
            self.data_loader = data_loader
            self._sharding = sharding
            self.norm_stats = norm_stats  # Store norm_stats for use in __iter__
        
        def __iter__(self):
            """Create an iterator that automatically resets when the dataset is exhausted."""
            while True:  # This creates an infinite loop
                data_iter = iter(self.data_loader)
                while True:
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        break  # We've exhausted the dataset. Create a new iterator and start over.

                    # print("======= before processing batch =======")
                    # for key in batch:
                    #     print(f"Batch key: {key}")
                    #     print(f"Batch value type: {type(batch[key])}")
                    #     if hasattr(batch[key], 'shape'):
                    #         print(f"Batch value shape: {batch[key].shape}")
                    #         # Add check for numeric dtype before calling np.min/np.max
                    #         if isinstance(batch[key], np.ndarray) and np.issubdtype(batch[key].dtype, np.number):
                    #             print(f"Batch value min: {np.min(batch[key])}")
                    #             print(f"Batch value max: {np.max(batch[key])}")
                    #         else:
                    #             print(f"Batch value (non-numeric or not ndarray): {batch[key]}")
                    #     else:
                    #         print(f"Batch value type: {type(batch[key])}")
                    # Process prompt data if available
                    if PROMPT_PREFIX in batch:
                        print(f"Processing prompt from {PROMPT_PREFIX}:", batch[PROMPT_PREFIX][0])
                        
                        # Get batch size
                        batch_size = len(batch[PROMPT_PREFIX])
                        
                        # Process each prompt in the batch
                        all_tokens = []
                        all_masks = []
                        
                        for i in range(batch_size):
                            # Get prompt for this batch item
                            prompt = batch[PROMPT_PREFIX][i]
                            if not isinstance(prompt, str):
                                if hasattr(prompt, 'item'):
                                    prompt = prompt.item()  # Convert to string if needed
                                else:
                                    prompt = str(prompt)
                        
                            # Tokenize the prompt
                            tokens, masks = tokenizer.tokenize(prompt)
                            # print("tokens shape: ", tokens.shape)
                            # print("masks shape: ", masks.shape)
                            all_tokens.append(tokens)
                            all_masks.append(masks)
                        
                        # Stack into batch tensors and ensure correct data types
                        batch["tokenized_prompt"] = jnp.array(
                            np.stack(all_tokens), dtype=jnp.int32
                        )
                        batch["tokenized_prompt_mask"] = jnp.array(
                            np.stack(all_masks), dtype=jnp.bool_
                        )
                        
                        # print(f"Created tokenized prompt with shape {batch['tokenized_prompt'].shape} and dtype {batch['tokenized_prompt'].dtype}")
                        # print(f"Created tokenized prompt mask with shape {batch['tokenized_prompt_mask'].shape} and dtype {batch['tokenized_prompt_mask'].dtype}")
                        
                        # Clean up to avoid duplication
                        del batch[PROMPT_PREFIX]

                    # Apply normalization
                    normalizer = Normalize(self.norm_stats, use_quantiles=False)
                    batch = normalizer(batch)
                    # pi0_policy.normalizer.normalize(batch)
                    
                    # Apply model preprocessing
                    batch = model_preprocessor(batch)

                    # Remove extra dimensions from state if needed
                    if "state" in batch:
                        batch["state"] = batch["state"].squeeze(axis=1)                    

                    jax_batch = jax.tree.map(
                        lambda x: jax.make_array_from_process_local_data(
                            self._sharding, x
                        ),
                        batch,
                    )
                    
                    # Process images - ensure correct format
                    if "image" in jax_batch:
                        for key in jax_batch["image"]:
                            jax_batch["image"][key] = jax_batch["image"][key].squeeze(
                                axis=1
                            )
                            # Check the shape of the image
                            img = jax_batch["image"][key]
                            if (
                                len(img.shape) == 4 and img.shape[1] == 3
                            ):  # (B, C, H, W)
                                jax_batch["image"][key] = jnp.transpose(
                                    img, (0, 2, 3, 1)
                                )
                                # print(f"Transposed JAX image {key} from {img.shape} to {jax_batch['image'][key].shape}")

                    # Pad the actions to required dimension
                    if "actions" in jax_batch:
                        jax_batch["actions"] = pad_to_dim(jax_batch["actions"], 32)
                        actions = jax_batch["actions"]
                        
                    # Pad the state to required dimension
                    if "state" in jax_batch:
                        state = jax_batch["state"]
                        jax_batch["state"] = pad_to_dim(state, 32)

                    # Create observation from batch dictionary
                    with at.disable_typechecking():
                        observation = _model.Observation.from_dict(jax_batch)

                    # Print min/max AFTER normalization
                    print("===== AFTER NORMALIZATION =====")
                    if "state" in jax_batch:
                        print(f"State shape: {jax_batch['state'].shape}, min: {np.min(jax_batch['state'])}, max: {np.max(jax_batch['state'])}")
                    if "action" in jax_batch:
                        print(f"Actions shape: {jax_batch['action'].shape}, min: {np.min(jax_batch['action'])}, max: {np.max(jax_batch['action'])}")
                    if "image" in jax_batch:
                        for key in jax_batch["image"]:
                            print(f"Image {key} shape: {jax_batch['image'][key].shape}, min: {np.min(jax_batch['image'][key])}, max: {np.max(jax_batch['image'][key])}")
                    if "image_mask" in jax_batch:
                        for key in jax_batch["image_mask"]:
                            print(f"Image Mask {key} shape: {jax_batch['image_mask'][key].shape}, min: {np.min(jax_batch['image_mask'][key])}, max: {np.max(jax_batch['image_mask'][key])}")
                    if "tokenized_prompt" in jax_batch:
                        print(f"Tokenized Prompt shape: {jax_batch['tokenized_prompt'].shape}, min: {np.min(jax_batch['tokenized_prompt'])}, max: {np.max(jax_batch['tokenized_prompt'])}")
                    if "tokenized_prompt_mask" in jax_batch:
                        print(f"Tokenized Prompt Mask shape: {jax_batch['tokenized_prompt_mask'].shape}, min: {np.min(jax_batch['tokenized_prompt_mask'])}, max: {np.max(jax_batch['tokenized_prompt_mask'])}")
                    print("================================")
                    
                    # Yield observation and actions with appropriate sharding
                    if self._sharding is not None:
                        yield jax.tree.map(
                            lambda x: jax.make_array_from_process_local_data(
                                self._sharding, x
                            ),
                            (observation, actions),
                        )
                    else:
                        yield observation, actions

    # Create the DataLoaderImpl with norm_stats
    dataloader = DataLoaderImpl(data_loader, sharding=data_sharding, norm_stats=norm_stats)
    
    print("data_loader type: ", type(dataloader))
    dl_iter = iter(dataloader)  # No need for cycle anymore
    batch = next(dl_iter)

    observation, actions = batch
 
    print(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # Print batch value ranges
    def print_value_range(x):
        if hasattr(x, "shape"):
            return {
                "min": float(jnp.min(x)),
                "max": float(jnp.max(x)),
                "mean": float(jnp.mean(x)),
                "shape": x.shape,
            }
        return None
    
    print(f"Observation value ranges: {jax.tree.map(print_value_range, observation)}")
    print(f"Actions value ranges: {jax.tree.map(print_value_range, actions)}")

    step = 0

    # JIT-compile the training step function
    ptrain_step = jax.jit(
        functools.partial(train_step, cfg.policy),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    # Training loop
    pbar = tqdm(
        range(step, cfg.steps),
        desc="Training",
        total=cfg.steps,
        dynamic_ncols=True,
    )
    
    # Create plot directory
    plot_dir = os.path.join(cfg.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # Rollout tracking variables
    last_rollout_step = -1

    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            with at.disable_typechecking():
                train_state, info = ptrain_step(train_rng, train_state, batch)
            
            infos.append(info)
            
            if step % cfg.log_freq == 0:
                stacked_infos = common_utils.stack_forest(infos)
                reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
                info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
                pbar.write(f"Step {step}: {info_str}")
                wandb_logger.log_dict(reduced_info, step=step, mode="train")
                infos = []

                logging.info("Starting evaluation plotting")
                # Try to free some memory
                jax.clear_caches()
                import gc
                gc.collect()
                
                with jax.disable_jit():
                    logging.info("Sampling for evaluation")
                    model = nnx.merge(train_state.model_def, train_state.params)
                    
                    # Get the observation and actions from the batch tuple
                    observation, actions = batch
                    
                    # Take just first item from batch for plotting
                    plot_observation = jax.tree.map(lambda x: x[0:1], observation)
                    
                    pred_actions = model.sample_actions(
                        rng=train_rng,
                        observation=plot_observation,
                        num_steps=1
                    )

                    # Extract actions for denormalization
                    actions_for_denorm = pred_actions[...,:10]
                    
                    # Get ground truth actions (first batch item, first 20 dimensions)
                    gt_actions = actions[...,:10]
                    
                    # Apply denormalization to both predicted and ground truth actions
                    from robot_learning.policy.pi0_jax.transforms import Unnormalize
                    denormalizer = Unnormalize(norm_stats, use_quantiles=False)
                    
                    # Create dictionaries for both sets of actions
                    pred_dict = {"actions": actions_for_denorm}
                    gt_dict = {"actions": gt_actions}
                    
                    # Unnormalize both
                    denorm_pred_dict = denormalizer(pred_dict)
                    denorm_gt_dict = denormalizer(gt_dict)
                    
                    # Extract unnormalized actions
                    denorm_pred_actions = denorm_pred_dict["actions"]
                    denorm_gt_actions = denorm_gt_dict["actions"]
                    
                    # Convert to numpy for plotting
                    gt_actions_np = jax.device_get(denorm_gt_actions)
                    pred_actions_np = jax.device_get(denorm_pred_actions)
                    
                    # Plot the actions
                    plot_action_scatter(gt_actions_np, pred_actions_np, step, plot_dir, wandb_logger)
                    
                    # Free memory again after plotting
                    jax.clear_caches()
                    del model
                    del plot_observation
                    del pred_actions
                    del gt_actions_np
                    del pred_actions_np
                    gc.collect()

        # Load next batch
        batch = next(dl_iter)
        
        if cfg.save_checkpoint:
            if (step % cfg.save_freq == 0 and step > 0) or step == cfg.steps - 1:
                _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step, norm_stats)

        # Rollout
        is_rollout_step = (cfg.env.rollout_every > 0 and (step + 1) % cfg.env.rollout_every == 0) and\
             last_rollout_step != step
        if is_rollout_step and len(runners) > 0:
            last_rollout_step = step
            logging.info("Starting rollout")
            
            # Create a wrapper policy for JAX model to be compatible with RobomimicImageRunner
            class JaxPolicyWrapper:
                def __init__(self, jax_model, device="cpu"):
                    self.jax_model = jax_model
                    self.device = device
                
                def predict_action(self, obs_dict):
                    # Convert torch tensors to numpy, then to JAX arrays recursively
                    def to_jax(x):
                        if isinstance(x, torch.Tensor):
                            return jnp.array(x.cpu().numpy())
                        elif isinstance(x, np.ndarray):
                            return jnp.array(x)
                        elif isinstance(x, dict):
                            return {k: to_jax(v) for k, v in x.items()}
                        else:
                            return x

                    jax_obs = to_jax(obs_dict)

                    # === Debug: print image and mask shapes/types in red ===
                    from termcolor import colored
                    import logging
                    logging.info(colored("[DEBUG][rollout] Entered predict_action", "red"))
                    logging.info(colored(f"[DEBUG][rollout] jax_obs keys: {list(jax_obs.keys())}", "red"))
                    if "image" in jax_obs:
                        for k, v in jax_obs["image"].items():
                            logging.info(colored(f"[DEBUG][rollout] images['{k}'] shape: {getattr(v, 'shape', type(v))}", "red"))
                    if "image_mask" in jax_obs:
                        for k, v in jax_obs["image_mask"].items():
                            logging.info(colored(f"[DEBUG][rollout] image_masks['{k}'] type: {type(v)}, value: {v}", "red"))
                    # === End debug ===

                    # Create observation from dict
                    with at.disable_typechecking():
                        observation = _model.Observation.from_dict(jax_obs)

                    # Sample actions from JAX model
                    pred_actions = self.jax_model.sample_actions(
                        rng=jax.random.key(0),  # Use fixed key for evaluation
                        observation=observation,
                        num_steps=cfg.env.n_action_steps
                    )

                    # Convert back to torch tensor
                    pred_actions_np = jax.device_get(pred_actions)
                    pred_actions_torch = torch.from_numpy(pred_actions_np).to(self.device)

                    # Return in expected format
                    class ActionResult:
                        def __init__(self, action):
                            self.action = action

                    return ActionResult(pred_actions_torch)
            
            # Create wrapped policy
            jax_model = nnx.merge(train_state.model_def, train_state.params)
            wrapped_policy = JaxPolicyWrapper(jax_model, device="cpu")
            
            try:
                # Use parallel rollout instead of sequential
                logging.info(f"Starting parallel rollout for {len(runners)} tasks")
                all_rollout_results = RobomimicImageRunner.run_parallel_rollout(
                    runners=runners,
                    policy=wrapped_policy,
                    max_workers=getattr(cfg.env, 'parallel_workers', None),
                    use_process_pool=getattr(cfg.env, 'use_process_pool', False)
                )
                
                # Log results for each task
                if wandb_logger is not None:
                    for env_name, rollout_results in all_rollout_results.items():
                        logging.info(f"Logging rollout results for task {env_name}")
                        wandb_logger.log_rollout(rollout_results, step, env_name)
                
                # Free memory after rollout
                jax.clear_caches()
                del jax_model
                del wrapped_policy
                gc.collect()
                
            except Exception as e:
                logging.error(f"Error during rollout: {e}")
                logging.warning("Continuing training without rollout results")
            


    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    init_logging()
    main() 
"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-30 14:36:14
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-07-30 15:52:50
FilePath: /rndcode/projects/robot_policy_deploy/common/deploy_policy_pi0.py
Description: Pi0 JAX-based policy deployment wrapper for robot control.
This module provides a wrapper class for deploying Pi0 JAX policies in robot control scenarios.
It handles observation preprocessing, action prediction, and coordinate transformations.
"""

from robot_common.data_types import FeatureType
import policy_learning.policy.pi0_jax.models.model as _model
import policy_learning.policy.pi0_jax.pi0_jax_config as _pi0_jax_config
from policy_learning.policy.pi0_jax.training import checkpoints as _checkpoints
from policy_learning.policy.pi0_jax.pi0_base_policy import Pi0JaxPolicy
from policy_learning.policy.pi0_jax import transforms
from policy_learning.policy.pi0_jax.models import tokenizer as _tokenizer
from policy_learning.policy.pi0_jax.pi0_jax_config import Pi0JaxConfig
from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig
import jax.numpy as jnp
import numpy as np
from robot_common.utils.transform_util import Transform


# Helper functions
def pad_to_dim(array, target_dim):
    """
    Pad or truncate array to target dimension along the last axis.

    Args:
        array: Input array to pad/truncate
        target_dim: Target dimension for the last axis

    Returns:
        Padded or truncated array with shape matching target_dim
    """
    current_dim = array.shape[-1]
    if current_dim >= target_dim:
        return array[..., :target_dim]
    padding = np.zeros(
        array.shape[:-1] + (target_dim - current_dim,), dtype=array.dtype
    )
    return np.concatenate([array, padding], axis=-1)


class Pi0DeployPolicyWrapper:
    """
    Wrapper class for Pi0 JAX-based policy to be used in deployment.
    Handles observation preprocessing, tokenization, and action prediction for robot control.
    """

    def __init__(
        self,
        cfg: Pi0JaxConfig,
        checkpoint_dir: str,
        robot_setup_config: RobotSetupConfig,
        default_prompt: str,
    ):
        """
        Initialize the Pi0 deployment policy wrapper.

        Args:
            cfg: Pi0 JAX configuration object
            checkpoint_dir: Directory containing model checkpoints
            robot_setup_config: Robot setup configuration
            default_prompt: Default prompt for the policy
        """
        self.cfg = cfg

        # Initialize policy with model parameters
        policy = Pi0JaxPolicy(model=None, config=cfg)
        model_instance = policy.load(
            _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
        )
        self.default_prompt = default_prompt

        # Load normalization statistics for data preprocessing
        self.norm_stats = _checkpoints.load_norm_stats(
            checkpoint_dir / "assets", "assets"
        )

        # Initialize tokenizer for prompt processing
        self.tokenizer = _tokenizer.PaligemmaTokenizer(48)

        # Initialize policy with output transforms and configuration
        self.policy = Pi0JaxPolicy(
            model_instance,
            output_transforms=[
                transforms.Unnormalize(self.norm_stats, use_quantiles=False),
            ],
            config=_pi0_jax_config.Pi0JaxConfig(),
            task=robot_setup_config,  # Pass the instantiated task config object
        )

        # Set up data processing pipeline components
        self.sensor_preprocessor = robot_setup_config.data_transform.sensor_preprocessor
        self.dataset_postprocessor = (
            robot_setup_config.data_transform.dataset_postprocessor
        )
        self.model_preprocessor = robot_setup_config.data_transform.model_preprocessor
        self.features = robot_setup_config.robot._obs_features
        print(f"features: {self.features}")

    def _preprocess_obs(self, batch: dict[str,]):
        """
        Preprocess observation data for the model.
        Handles image normalization and reshaping for visual features.

        Args:
            batch: Dictionary containing observation data

        Returns:
            Preprocessed batch with normalized and reshaped data
        """
        for key, value in batch.items():
            this_shape = self.features[key].shape
            if (
                self.features[key].dtype == FeatureType.VISUAL
                or self.features[key].dtype == FeatureType.IMAGE
                or self.features[key].dtype == FeatureType.VIDEO
            ):
                if this_shape[2] == 3:
                    # Reshape tensor to (c, h, w) format for image processing
                    this_shape = (this_shape[2], this_shape[1], this_shape[0])
                batch[key] = np.array(value).reshape(*this_shape) / 255.0

        return batch

    def predict_action(self, batch: dict[str,], prompt: str):
        """
        Predict robot actions based on current observations and prompt.

        Args:
            batch: Dictionary containing observation data
            prompt: Text prompt for the policy

        Returns:
            Predicted action in Euler angle format
        """
        # Preprocess observation data
        batch = self._preprocess_obs(batch)

        # Extract current end-effector poses for coordinate transformations
        pose_left_tf = Transform.from_rep(
            batch["observation_states_ee_pose_left"][..., :], from_rep="rotation_6d"
        )
        pose_right_tf = Transform.from_rep(
            batch["observation_states_ee_pose_right"][..., :], from_rep="rotation_6d"
        )

        # Add prompt to batch if provided
        if prompt:
            batch["prompt"] = prompt

        # Handle pose data format conversion if needed
        if np.array(batch["observation_states_ee_pose_left"]).shape == (6,):
            # Convert from Euler angles to rotation_6d format
            batch["observation_states_ee_pose_left"] = Transform.convert(
                batch["observation_states_ee_pose_left"],
                from_rep="euler",
                to_rep="rotation_6d",
                seq="ZYX",
                degrees=False,
                euler_in_rpy=True,
            )
            batch["observation_states_ee_pose_right"] = Transform.convert(
                batch["observation_states_ee_pose_right"],
                from_rep="euler",
                to_rep="rotation_6d",
                seq="ZYX",
                degrees=False,
                euler_in_rpy=True,
            )

        # Set default prompt if none provided
        if "prompt" not in batch:
            batch["prompt"] = self.default_prompt

        # Tokenize prompt for model processing
        if "prompt" in batch:
            print(f"prompt: {batch['prompt']}")
            print(f"prompt type: {type(batch['prompt'])}")
            # Tokenize the prompt for the model
            tokens, masks = self.tokenizer.tokenize(batch["prompt"])
            print(f"tokens: {tokens}")
            print(f"masks: {masks}")
            print(f"tokens shape: {tokens.shape}")
            print(f"tokens min/max: {tokens.min()}/{tokens.max()}")

            # Remove the original prompt key to avoid JAX processing string data
            del batch["prompt"]

        # Apply data normalization and preprocessing
        normalizer = transforms.Normalize(self.norm_stats, use_quantiles=False)
        batch = normalizer(batch)
        batch = self.dataset_postprocessor(batch)
        batch = self.model_preprocessor(batch)

        # Process images - ensure correct format for JAX
        if "image" in batch:
            for key in batch["image"]:
                # Check the shape of the image
                img = batch["image"][key]
                print("img shape: ", img.shape)
                if len(img.shape) == 3 and img.shape[0] == 3:  # (C, H, W) -> (H, W, C)
                    batch["image"][key] = jnp.transpose(img, (1, 2, 0))

        # Pad state data to required dimension
        if "state" in batch:
            batch["state"] = pad_to_dim(batch["state"], 32)

        # Add tokenized prompt to batch
        batch["tokenized_prompt"] = tokens
        batch["tokenized_prompt_mask"] = masks

        print(f"batch tokenized_prompt: {batch['tokenized_prompt']}")
        print(f"batch tokenized_prompt_mask: {batch['tokenized_prompt_mask']}")

        # Run inference to get action predictions
        result, _ = self.policy.infer(batch)

        # Split action predictions for left and right end-effectors
        action_pred_left = result["actions"][..., :10]
        action_pred_right = result["actions"][..., 10:]

        # Convert predictions to Transform objects
        pose_tf_left = Transform.from_rep(
            action_pred_left[..., :9],
            from_rep="rotation_6d",
        )
        pose_tf_right = Transform.from_rep(
            action_pred_right[..., :9],
            from_rep="rotation_6d",
        )

        # Convert relative actions to absolute poses if configured
        if self.cfg.use_relative_action:
            print("use relative action")
            pose_tf_left = pose_tf_left.to_absolute(pose_left_tf)
            pose_tf_right = pose_tf_right.to_absolute(pose_right_tf)

        # Convert to Euler angle representation for robot control
        target_pose_left = pose_tf_left.to_rep(
            "euler", seq="ZYX", degrees=False, euler_in_rpy=True
        )
        target_pose_right = pose_tf_right.to_rep(
            "euler", seq="ZYX", degrees=False, euler_in_rpy=True
        )

        # Combine left and right end-effector actions
        action_pred_euler = np.hstack(
            [
                target_pose_left,
                action_pred_left[..., -1:],
                target_pose_right,
                action_pred_right[..., -1:],
            ]
        )
        return action_pred_euler

"""
Author: Jihai Zhao
Date: 2025-04-29 10:03:12
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-06-24 18:38:56
FilePath: /code/projects/robot_learning/robot_learning/policy/pi0_jax/pi0_base_policy.py
Description: PI0-JAX policy base class
"""

from collections.abc import Sequence
from typing import Any, TypeAlias

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
from policy_learning.policy.pi0_jax import transforms as _transforms
from policy_learning.policy.pi0_jax.models import model as _model
from policy_learning.policy.pi0_jax.shared import array_typing as at
from policy_learning.policy.pi0_jax.shared import nnx_utils
from policy_learning.policy.pi0_jax.training import weight_loaders
from robot_common.robot_setups import RobotSetupConfig
import policy_learning.policy.pi0_jax.pi0_jax_config as _pi0_jax_config
import orbax.checkpoint as ocp

Filter: TypeAlias = nnx.filterlib.Filter
# class BasePolicy(abc.ABC):
#     @abc.abstractmethod
#     def infer(self, obs: Dict) -> Dict:
#         """Infer actions from observations."""

#     def reset(self) -> None:
#         """Reset the policy to its initial state."""
#         pass


class Pi0JaxPolicy(PreTrainedPolicy):
    config_class = _pi0_jax_config.Pi0JaxConfig
    name = "pi0_jax"

    freeze_filter: Filter = nnx.Nothing
    weight_loader: weight_loaders.WeightLoader = weight_loaders.CheckpointWeightLoader(
        "s3://openpi-assets/checkpoints/pi0_base/params"
    )

    def __init__(
        self,
        model: _model.BaseModel,
        config: _pi0_jax_config.Pi0JaxConfig,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        # Task setup config.
        task: RobotSetupConfig | None = None,
    ):
        super().__init__(config)
        if model is not None:
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._sample_actions_rtc = nnx_utils.module_jit(model.sample_actions_rtc)
            # Note: Using separate functions instead of unified to avoid JAX tracing issues
            self._input_transform = _transforms.compose(transforms)
            self._output_transform = _transforms.compose(output_transforms)
            self._rng = rng or jax.random.key(0)
            self._sample_kwargs = sample_kwargs or {}
            self._metadata = metadata or {}
            self.dataset_postprocessor = task.data_transform.dataset_postprocessor
            self.model_preprocessor = task.data_transform.model_preprocessor

        self._config = config
        self.normalizer = LinearNormalizer()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    @property
    def model_type(self) -> _model.ModelType:
        """The model type."""
        return _model.ModelType.PI0

    def create(self, rng: at.KeyArrayLike):
        # Use a dynamic import to avoid circular dependency
        from policy_learning.policy.pi0_jax.models.pi0_jax_rtc import Pi0

        return Pi0(self, nnx.Rngs(rng))

    def load(self, params: at.Params, *, remove_extra_params: bool = True):
        """Create a model with the given parameters."""
        model = nnx.eval_shape(self.create, jax.random.key(0))
        graphdef, state = nnx.split(model)
        if remove_extra_params:
            params = ocp.transform_utils.intersect_trees(state.to_pure_dict(), params)
        at.check_pytree_equality(
            expected=state.to_pure_dict(),
            got=params,
            check_shapes=True,
            check_dtypes=False,
        )
        state.replace_by_pure_dict(params)
        return nnx.merge(graphdef, state)

    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)

        # Print details of the inputs, handling nested dictionaries
        def print_shape_dtype(key, value):
            if isinstance(value, dict):
                print(f"inputs[{key}] is a dictionary with keys: {list(value.keys())}")
                for sub_key, sub_value in value.items():
                    print_shape_dtype(f"{key}[{sub_key}]", sub_value)
            elif hasattr(value, "max"):
                print(f"inputs[{key}] max: {value.max()}, min: {value.min()}")
                print(f"inputs[{key}] shape: {value.shape}")
                print(f"inputs[{key}] dtype: {value.dtype}")

        for key, value in inputs.items():
            print_shape_dtype(key, value)

        # Apply input transforms
        print("After model preprocessor")
        inputs = self._input_transform(inputs)
        inputs["state"] = np.concatenate(
            [
                inputs["observation_states_ee_pose_left"],
                inputs["observation_states_gripper_position_left"],
                inputs["observation_states_ee_pose_right"],
                inputs["observation_states_gripper_position_right"],
            ]
        )
        inputs["state"] = _transforms.pad_to_dim(inputs["state"], 32)

        # for key, value in inputs.items():
        #     print_shape_dtype(key, value)

        # Make a batch and convert to jax.Array.
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)

        self._rng, sample_rng = jax.random.split(self._rng)
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(
                sample_rng, _model.Observation.from_dict(inputs), **self._sample_kwargs
            ),
        }
        print(f"outputs['actions'] shape: {outputs['actions'].shape}")
        print(f"outputs['actions']: {outputs['actions'][0]}")
        outputs["action_left"] = outputs["actions"][..., :10]
        outputs["action_right"] = outputs["actions"][..., 10:20]
        # Unbatch and convert to np.ndarray.
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        action_without_normalization = np.concatenate(
            [outputs["action_left"], outputs["action_right"]], axis=-1
        )

        # Apply output transforms
        final_outputs = self._output_transform(outputs)
        final_outputs["actions"] = np.concatenate(
            [final_outputs["action_left"], final_outputs["action_right"]], axis=-1
        )
        # unnormalize = _transforms.Unnormalize(norm_stats, use_quantiles=False)
        # final_outputs = unnormalize(outputs)

        return final_outputs, action_without_normalization

    def infer_rtc(
        self,
        obs: dict,
        past_action_chunk: jax.Array,
        num_steps: int,
        inference_delay: int,
        prefix_attention_horizon: int,
        prefix_attention_schedule: str,
        max_guidance_weight: float,  # Changed from int to float
    ) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)

        # Print details of the inputs, handling nested dictionaries
        def print_shape_dtype(key, value):
            if isinstance(value, dict):
                print(f"inputs[{key}] is a dictionary with keys: {list(value.keys())}")
                for sub_key, sub_value in value.items():
                    print_shape_dtype(f"{key}[{sub_key}]", sub_value)
            elif hasattr(value, "max"):
                print(f"inputs[{key}] max: {value.max()}, min: {value.min()}")
                print(f"inputs[{key}] shape: {value.shape}")
                print(f"inputs[{key}] dtype: {value.dtype}")

        # for key, value in inputs.items():
        #     print_shape_dtype(key, value)

        # print("After model preprocessor")
        # Apply input transforms
        inputs = self._input_transform(inputs)
        inputs["state"] = np.concatenate(
            [
                inputs["observation_states_ee_pose_left"],
                inputs["observation_states_gripper_position_left"],
                inputs["observation_states_ee_pose_right"],
                inputs["observation_states_gripper_position_right"],
            ]
        )
        inputs["state"] = _transforms.pad_to_dim(inputs["state"], 32)

        # for key, value in inputs.items():
        #     print_shape_dtype(key, value)

        # Make a batch and convert to jax.Array.
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)

        # Convert string schedule to integer for JAX JIT compatibility
        schedule_map = {"linear": 0, "exp": 1, "ones": 2, "zeros": 3}
        schedule_int = schedule_map.get(prefix_attention_schedule, 1)  # Default to exp

        self._rng, sample_rng = jax.random.split(self._rng)
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions_rtc(
                sample_rng,
                _model.Observation.from_dict(inputs),
                past_action_chunk,
                num_steps,  # Use parameter instead of hardcoded value
                inference_delay,
                prefix_attention_horizon,
                schedule_int,  # Pass integer instead of string
                max_guidance_weight,
            ),
        }
        # print(f"outputs['actions'] shape: {outputs['actions'].shape}")
        # print(f"outputs['actions']: {outputs['actions'][0]}")
        outputs["action_left"] = outputs["actions"][..., :10]
        outputs["action_right"] = outputs["actions"][..., 10:20]
        # Unbatch and convert to np.ndarray.
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        action_without_normalization = np.concatenate(
            [outputs["action_left"], outputs["action_right"]], axis=-1
        )
        # Apply output transforms
        final_outputs = self._output_transform(outputs)
        final_outputs["actions"] = np.concatenate(
            [final_outputs["action_left"], final_outputs["action_right"]], axis=-1
        )
        # unnormalize = _transforms.Unnormalize(norm_stats, use_quantiles=False)
        # final_outputs = unnormalize(outputs)

        return final_outputs, action_without_normalization

    def infer_unified(
        self,
        obs: dict,
        past_action_chunk: jax.Array,
        num_steps: int,
        inference_delay: int,
        prefix_attention_horizon: int,
        prefix_attention_schedule: str,
        max_guidance_weight: float,  # Changed from int to float
        use_rtc: bool,
        warm_up: bool,
    ) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)

        # Print details of the inputs, handling nested dictionaries
        def print_shape_dtype(key, value):
            if isinstance(value, dict):
                print(f"inputs[{key}] is a dictionary with keys: {list(value.keys())}")
                for sub_key, sub_value in value.items():
                    print_shape_dtype(f"{key}[{sub_key}]", sub_value)
            elif hasattr(value, "max"):
                print(f"inputs[{key}] max: {value.max()}, min: {value.min()}")
                print(f"inputs[{key}] shape: {value.shape}")
                print(f"inputs[{key}] dtype: {value.dtype}")

        # for key, value in inputs.items():
        #     print_shape_dtype(key, value)

        # print("After model preprocessor")
        # Apply input transforms
        inputs = self._input_transform(inputs)
        inputs["state"] = np.concatenate(
            [
                inputs["observation_states_ee_pose_left"],
                inputs["observation_states_gripper_position_left"],
                inputs["observation_states_ee_pose_right"],
                inputs["observation_states_gripper_position_right"],
            ]
        )
        inputs["state"] = _transforms.pad_to_dim(inputs["state"], 32)

        # for key, value in inputs.items():
        #     print_shape_dtype(key, value)

        # Make a batch and convert to jax.Array.
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)

        # Convert string schedule to integer for JAX JIT compatibility
        schedule_map = {"linear": 0, "exp": 1, "ones": 2, "zeros": 3}
        schedule_int = schedule_map.get(prefix_attention_schedule, 1)  # Default to exp

        self._rng, sample_rng = jax.random.split(self._rng)

        # Preemptive warmup on first call to ensure fast mode switching
        if warm_up and not hasattr(self, "_unified_both_warmed"):
            print("🔥 First unified call detected - warming up BOTH sampling modes...")

            # Prepare dummy data for RTC warmup
            batch_size = inputs["state"].shape[0]
            dummy_past_actions = jnp.zeros(
                (batch_size, 50, 32)
            )  # Match expected action shape

            # Warmup standard sampling
            print("   Warming up standard sampling...")
            _ = self._sample_actions(
                sample_rng, _model.Observation.from_dict(inputs), num_steps=num_steps
            )
            print("   ✅ Standard sampling compiled!")

            # Warmup RTC sampling
            print("   Warming up RTC sampling...")
            _ = self._sample_actions_rtc(
                sample_rng,
                _model.Observation.from_dict(inputs),
                dummy_past_actions,
                num_steps,
                inference_delay,
                prefix_attention_horizon,
                schedule_int,
                max_guidance_weight,
            )
            print("   ✅ RTC sampling compiled!")

            # Mark as warmed up
            self._unified_both_warmed = True
            print(
                "🎉 Both sampling modes compiled! Mode switching will now be fast (~0.25s)."
            )

        # Decide which sampling method to use at Python level
        effective_use_rtc = use_rtc and (past_action_chunk is not None)

        if effective_use_rtc:
            # Use RTC sampling with the dedicated JIT function
            actions = self._sample_actions_rtc(
                sample_rng,
                _model.Observation.from_dict(inputs),
                past_action_chunk,
                num_steps,
                inference_delay,
                prefix_attention_horizon,
                schedule_int,
                max_guidance_weight,
            )
        else:
            # Use standard sampling with the dedicated JIT function
            actions = self._sample_actions(
                sample_rng, _model.Observation.from_dict(inputs), num_steps=num_steps
            )

        outputs = {
            "state": inputs["state"],
            "actions": actions,
        }
        # print(f"outputs['actions'] shape: {outputs['actions'].shape}")
        # print(f"outputs['actions']: {outputs['actions'][0]}")
        outputs["action_left"] = outputs["actions"][..., :10]
        outputs["action_right"] = outputs["actions"][..., 10:20]
        # Unbatch and convert to np.ndarray.
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        action_without_normalization = np.concatenate(
            [outputs["action_left"], outputs["action_right"]], axis=-1
        )
        # Apply output transforms
        final_outputs = self._output_transform(outputs)
        final_outputs["actions"] = np.concatenate(
            [final_outputs["action_left"], final_outputs["action_right"]], axis=-1
        )
        # unnormalize = _transforms.Unnormalize(norm_stats, use_quantiles=False)
        # final_outputs = unnormalize(outputs)

        return final_outputs, action_without_normalization

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def image_keys(self) -> list[str]:
        """Get image keys from config."""
        return self._config.image_keys

    def inputs_spec(
        self, *, batch_size: int = 1
    ) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct(
            [batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32
        )
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        # Use image_keys from config instead of hardcoded values
        images = {key: image_spec for key in self.image_keys}
        image_masks = {key: image_mask_spec for key in self.image_keys}

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images=images,
                image_masks=image_masks,
                state=jax.ShapeDtypeStruct(
                    [batch_size, self._config.action_dim], jnp.float32
                ),
                tokenized_prompt=jax.ShapeDtypeStruct(
                    [batch_size, self._config.max_token_len], jnp.int32
                ),
                tokenized_prompt_mask=jax.ShapeDtypeStruct(
                    [batch_size, self._config.max_token_len], bool
                ),
            )
        action_spec = jax.ShapeDtypeStruct(
            [batch_size, self._config.action_horizon, self._config.action_dim],
            jnp.float32,
        )

        return observation_spec, action_spec

    def fake_obs(self, batch_size: int = 1) -> _model.Observation:
        observation_spec, _ = self.inputs_spec(batch_size=batch_size)
        return jax.tree.map(lambda x: jnp.ones(x.shape, x.dtype), observation_spec)

    def fake_act(self, batch_size: int = 1) -> _model.Actions:
        _, action_spec = self.inputs_spec(batch_size=batch_size)
        return jax.tree.map(lambda x: jnp.ones(x.shape, x.dtype), action_spec)

    def forward(self, batch):
        # implementation here
        pass

    def get_optim_params(self):
        # implementation here
        pass

    def predict_action(self, batch):
        # implementation here
        pass

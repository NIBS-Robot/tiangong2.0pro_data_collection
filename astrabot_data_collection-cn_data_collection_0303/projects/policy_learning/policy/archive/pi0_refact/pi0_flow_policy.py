"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-11 11:59:14
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-20 16:39:39
FilePath: /code/policy_learning_pipline/robot_learning/policy/pi0/pi0_flow_policy.py
Description:

"""

from collections import deque
from typing import Any
import torch

# import torch.nn.functional as F  # noqa: N812
from torch import Tensor
from transformers import AutoTokenizer
from robot_common.constants import ACTION, OBS_STATE_PREFIX, PROMPT_PREFIX

# from policy_learning.common.normalize import Normalize, Unnormalize
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.pi0.utils import pad_vector
from policy_learning.policy.modules.normalize.factory import make_normalizer
from policy_learning.pi0.pi0_config import PI0FlowConfig
from policy_learning.pi0.model.pi0_flow_model import PI0FlowMatching
from policy_learning.pi0.pi0_config import PI0FlowLoRAConfig
from policy_learning.pi0.model.pi0_flow_model_lora import PI0FlowMatchingLoRA
from robot_common.data_structs import ActionPredictionOutput
from policy_learning.policy.modules.normalize.normalizer import LinearNormalizer
import logging


class PI0Policy(PreTrainedPolicy):
    """
    Wrapper class around PI0FlowMatching model to train and run inference within LeRobotDataset.
    """

    config_class = PI0FlowConfig
    name = "pi0"

    def __init__(
        self,
        config: PI0FlowConfig,
        dataset_stats: dict[str, dict[str, Tensor]] | None = None,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                    the configuration class is used.
            dataset_stats: Dataset statistics to be used for normalization. If not passed here, it is expected
                that they will be passed with a call to `load_state_dict` before the policy is used.
        """
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.normalizer = LinearNormalizer()

        self.language_tokenizer = AutoTokenizer.from_pretrained(
            "google/paligemma-3b-pt-224"
        )
        self.model = PI0FlowMatching(config)

        # self.reset()
        logging.info(
            f"[Pi0] Model Params: {sum(p.numel() for p in self.model.parameters())}"
        )

    # def set_normalizer(self, normalizer):
    #     self.normalizer = normalizer

    # def get_normalizer(self, dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None):
    #     self.normalizer = make_normalizer(
    #         self.config.input_features,
    #         self.config.output_features,
    #         dataset_stats,
    #         self.config.use_relative_action
    #     )

    def reset(self):
        """This should be called whenever the environment is reset."""
        self._action_queue = deque([], maxlen=self.config.n_action_steps)

    def get_optim_params(self) -> dict:
        return self.parameters()

    # @torch.no_grad
    # def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
    #     """Select a single action given environment observations.

    #     This method wraps `select_actions` in order to return one action at a time for execution in the
    #     environment. It works by managing the actions in a queue and only calling `select_actions` when the
    #     queue is empty.
    #     """
    #     self.eval()

    #     if self.config.adapt_to_pi_aloha:
    #         batch[OBS_ROBOT] = self._pi_aloha_decode_state(batch[OBS_ROBOT])

    #     batch = self.normalize_inputs(batch)

    #     # Action queue logic for n_action_steps > 1. When the action_queue is depleted, populate it by
    #     # querying the policy.
    #     if len(self._action_queue) == 0:
    #         images, img_masks = self.prepare_images(batch)
    #         state = self.prepare_state(batch)
    #         lang_tokens, lang_masks = self.prepare_language(batch)

    #         actions = self.model.sample_actions(
    #             images, img_masks, lang_tokens, lang_masks, state, noise=noise
    #         )

    #         # Unpad actions
    #         original_action_dim = self.config.action_feature.shape[0]
    #         actions = actions[:, :, :original_action_dim]

    #         actions = self.unnormalize_outputs({"action": actions})["action"]

    #         if self.config.adapt_to_pi_aloha:
    #             actions = self._pi_aloha_encode_actions(actions)

    #         # `self.model.forward` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
    #         # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
    #         self._action_queue.extend(actions.transpose(0, 1))
    #     return self._action_queue.popleft()

    @torch.no_grad
    def predict_action(
        self, batch: dict[str, Tensor], noise: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """
        self.eval()
        # if self.config.adapt_to_pi_aloha:
        #     batch[OBS_ROBOT] = self._pi_aloha_decode_state(batch[OBS_ROBOT])
        batch = self.normalizer(batch)

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens, lang_masks = self.prepare_language(batch)

        nactions = self.model.predict_action(
            images, img_masks, lang_tokens, lang_masks, state, noise=noise
        )

        # Unpad actions
        original_action_dim = self.config.action_feature[ACTION].shape[0]
        nactions = nactions[:, :, :original_action_dim]

        actions = self.normalizer[ACTION].unnormalize(nactions)

        # if self.config.adapt_to_pi_aloha:
        #     actions = self._pi_aloha_encode_actions(actions)

        # # `self.model.forward` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
        # # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
        # self._action_queue.extend(actions.transpose(0, 1))
        return ActionPredictionOutput(action=actions, action_meta=None)

    def forward(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Do a full training forward pass to compute the loss"""
        # if self.config.adapt_to_pi_aloha:
        #     # TODO(pi0): Check what this is doing.
        #     batch[OBS_ROBOT] = self._pi_aloha_decode_state(batch[OBS_ROBOT])
        #     batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])

        # 1. Prepare the inputs.
        nbatch = self.normalizer.normalize(batch)  # Changed: normalize here.
        # for key, value in batch.items():
        #     try:
        #         logging.info(f"{key}: {value.shape}")
        #     except:
        #         logging.info(f"{key}: {value}")
        images, img_masks = self.prepare_images(nbatch)
        state = self.prepare_state(nbatch)
        lang_tokens, lang_masks = self.prepare_language(nbatch)
        actions = self.prepare_action(nbatch)
        action_is_pad = nbatch.get("action_is_pad")

        # 2. Forward pass
        losses = self.model.forward(
            images=images,
            img_masks=img_masks,
            lang_tokens=lang_tokens,
            lang_masks=lang_masks,
            state=state,
            actions=actions,
            noise=noise,
            time=time,
        )

        # 3. Log losses
        loss_dict = {}
        loss_dict["losses_after_forward"] = losses.mean().item()
        if action_is_pad is not None:
            # Exclude padded actions from loss computation.
            # This happens at the beginning and end of an episode.
            in_episode_bound = ~action_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.mean().item()
        # Remove padding
        losses = losses[:, :, : self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.mean().item()
        # For backward pass
        loss = losses.mean()
        # For logging
        loss_dict["l2_loss"] = loss.item()
        return loss, loss_dict

    def prepare_images(
        self, batch: dict[str, Tensor]
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Apply Pi0 preprocessing to the images,
        like resizing to 224x224 and padding to keep aspect ratio, and
        convert pixel range from [0.0, 1.0] to [-1.0, 1.0] as requested by SigLIP.

        Returns:
            images: list of images
            img_masks: list of masks indicating if the image is valid.
        """
        images = []
        img_masks = []

        present_img_keys = [key for key in self.config.visual_features if key in batch]
        missing_img_keys = [
            key for key in self.config.visual_features if key not in batch
        ]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch.\
                    At least one expected. (batch: {batch.keys()}) (image_features:{self.config.visual_features})"
            )

        # Preprocess image features present in the batch
        for key in present_img_keys:
            img = batch[key]
            # HACK: Remove the observation step dimension if it is only 1.
            if img.ndim == 5 and img.shape[1] == 1:
                img = img[:, 0, ...]
            # TODO: Do not need to do this here, already done in data config.
            # if self.config.resize_imgs_with_padding is not None:
            #     img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)
            # Normalize from range [0,1] to [-1,1] as expacted by siglip
            # TODO: Already done in self.normalizer.
            # img = img * 2.0 - 1.0
            bsize = img.shape[0]
            device = img.device
            mask = torch.ones(bsize, dtype=torch.bool, device=device)
            images.append(img)
            img_masks.append(mask)
        # Create image features not present in the batch
        # as fully 0 padded images.
        for num_empty_cameras in range(len(missing_img_keys)):
            if num_empty_cameras >= self.config.empty_cameras:
                break
            img = torch.ones_like(img) * -1
            mask = torch.zeros_like(mask)
            images.append(img)
            img_masks.append(mask)
        return images, img_masks

    def prepare_language(
        self, batch: dict[str, list[str] | Any]
    ) -> tuple[Tensor, Tensor]:
        """
        Tokenize the text input
        """
        device = next(iter(batch.values())).device
        # TODO(pi0): Set the prompt key here; dataset should support the task key.
        tasks = batch[PROMPT_PREFIX]

        # PaliGemma prompt has to end with a new line
        tasks = [task if task.endswith("\n") else f"{task}\n" for task in tasks]

        tokenized_prompt = self.language_tokenizer.__call__(
            tasks,
            padding="max_length",
            padding_side="right",
            max_length=self.config.tokenizer_max_length,
            return_tensors="pt",
        )
        lang_tokens = tokenized_prompt["input_ids"].to(device=device)
        lang_masks = tokenized_prompt["attention_mask"].to(
            device=device, dtype=torch.bool
        )
        return lang_tokens, lang_masks

    def prepare_state(self, batch: dict[str, Tensor]) -> Tensor:
        """
        All the states are concatenated together and padded to the max state dimension.
        """
        if batch[OBS_STATE_PREFIX].ndim == 3 and batch[OBS_STATE_PREFIX].shape[-2] == 1:
            state = batch[OBS_STATE_PREFIX][:, 0, :]
        else:
            state = batch[OBS_STATE_PREFIX]
        state = pad_vector(state, self.config.max_state_dim)
        return state

    def prepare_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Pad action"""
        if batch[ACTION].ndim == 3 and batch[ACTION].shape[-2] == 1:
            actions = batch[ACTION][:, 0, :]
        else:
            actions = batch[ACTION]
        actions = pad_vector(actions, self.config.max_action_dim)
        return actions

    # TODO(pi0): Do we need these functions?
    # def _pi_aloha_decode_state(self, state):
    #     # Flip the joints.
    #     for motor_idx in [1, 2, 8, 9]:
    #         state[:, motor_idx] *= -1
    #     # Reverse the gripper transformation that is being applied by the Aloha runtime.
    #     for motor_idx in [6, 13]:
    #         state[:, motor_idx] = aloha_gripper_to_angular(state[:, motor_idx])
    #     return state

    # def _pi_aloha_encode_actions(self, actions):
    #     # Flip the joints.
    #     for motor_idx in [1, 2, 8, 9]:
    #         actions[:, :, motor_idx] *= -1
    #     # Reverse the gripper transformation that is being applied by the Aloha runtime.
    #     for motor_idx in [6, 13]:
    #         actions[:, :, motor_idx] = aloha_gripper_from_angular(actions[:, :, motor_idx])
    #     return actions

    # def _pi_aloha_encode_actions_inv(self, actions):
    #     # Flip the joints again.
    #     for motor_idx in [1, 2, 8, 9]:
    #         actions[:, :, motor_idx] *= -1
    #     # Reverse the gripper transformation that is being applied by the Aloha runtime.
    #     for motor_idx in [6, 13]:
    #         actions[:, :, motor_idx] = aloha_gripper_from_angular_inv(actions[:, :, motor_idx])
    #     return actions


class PI0PolicyLoRA(PreTrainedPolicy):
    config_class = PI0FlowLoRAConfig
    name = "pi0_lora"

    def __init__(
        self,
        config: PI0FlowLoRAConfig,
        dataset_stats: dict[str, dict[str, Tensor]] | None = None,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                    the configuration class is used.
            dataset_stats: Dataset statistics to be used for normalization. If not passed here, it is expected
                that they will be passed with a call to `load_state_dict` before the policy is used.
        """
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.normalizer = make_normalizer(
            self.config.input_features,
            self.config.output_features,
            dataset_stats,
            self.config.use_relative_action,
        )

        self.language_tokenizer = AutoTokenizer.from_pretrained(
            "google/paligemma-3b-pt-224"
        )
        self.model = PI0FlowMatchingLoRA(config)

        # self.reset()
        logging.info(f"Params: {sum(p.numel() for p in self.model.parameters())}")
        logging.info(
            f"Trainable Params: {sum(p.numel() for p in self.model.parameters() if p.requires_grad)}"
        )

    def set_normalizer(self, normalizer):
        self.normalizer = normalizer

    def get_normalizer(
        self, dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None
    ):
        self.normalizer = make_normalizer(
            self.config.input_features,
            self.config.output_features,
            dataset_stats,
            self.config.use_relative_action,
        )

    def reset(self):
        """This should be called whenever the environment is reset."""
        self._action_queue = deque([], maxlen=self.config.n_action_steps)

    def get_optim_params(self) -> dict:
        return self.parameters()

    # @torch.no_grad
    # def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
    #     """Select a single action given environment observations.

    #     This method wraps `select_actions` in order to return one action at a time for execution in the
    #     environment. It works by managing the actions in a queue and only calling `select_actions` when the
    #     queue is empty.
    #     """
    #     self.eval()

    #     if self.config.adapt_to_pi_aloha:
    #         batch[OBS_ROBOT] = self._pi_aloha_decode_state(batch[OBS_ROBOT])

    #     batch = self.normalize_inputs(batch)

    #     # Action queue logic for n_action_steps > 1. When the action_queue is depleted, populate it by
    #     # querying the policy.
    #     if len(self._action_queue) == 0:
    #         images, img_masks = self.prepare_images(batch)
    #         state = self.prepare_state(batch)
    #         lang_tokens, lang_masks = self.prepare_language(batch)

    #         actions = self.model.sample_actions(
    #             images, img_masks, lang_tokens, lang_masks, state, noise=noise
    #         )

    #         # Unpad actions
    #         original_action_dim = self.config.action_feature.shape[0]
    #         actions = actions[:, :, :original_action_dim]

    #         actions = self.unnormalize_outputs({"action": actions})["action"]

    #         if self.config.adapt_to_pi_aloha:
    #             actions = self._pi_aloha_encode_actions(actions)

    #         # `self.model.forward` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
    #         # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
    #         self._action_queue.extend(actions.transpose(0, 1))
    #     return self._action_queue.popleft()

    @torch.no_grad
    def predict_action(
        self, batch: dict[str, Tensor], noise: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """
        self.eval()
        # if self.config.adapt_to_pi_aloha:
        #     batch[OBS_ROBOT] = self._pi_aloha_decode_state(batch[OBS_ROBOT])
        batch = self.normalizer(batch)

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens, lang_masks = self.prepare_language(batch)

        nactions = self.model.predict_action(
            images, img_masks, lang_tokens, lang_masks, state, noise=noise
        )

        # Unpad actions
        original_action_dim = self.config.action_feature[ACTION].shape[0]
        nactions = nactions[:, :, :original_action_dim]

        actions = self.normalizer[ACTION].unnormalize(nactions)

        # if self.config.adapt_to_pi_aloha:
        #     actions = self._pi_aloha_encode_actions(actions)

        # # `self.model.forward` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
        # # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
        # self._action_queue.extend(actions.transpose(0, 1))
        return ActionPredictionOutput(action=actions, action_meta=None)

    def forward(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Do a full training forward pass to compute the loss"""
        # if self.config.adapt_to_pi_aloha:
        #     # TODO(pi0): Check what this is doing.
        #     batch[OBS_ROBOT] = self._pi_aloha_decode_state(batch[OBS_ROBOT])
        #     batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])

        # 1. Prepare the inputs.
        nbatch = self.normalizer.normalize(batch)  # Changed: normalize here.
        # for key, value in batch.items():
        #     try:
        #         logging.info(f"{key}: {value.shape}")
        #     except:
        #         logging.info(f"{key}: {value}")
        images, img_masks = self.prepare_images(nbatch)
        state = self.prepare_state(nbatch)
        lang_tokens, lang_masks = self.prepare_language(nbatch)
        actions = self.prepare_action(nbatch)
        action_is_pad = nbatch.get("action_is_pad")

        # 2. Forward pass
        losses = self.model.forward(
            images=images,
            img_masks=img_masks,
            lang_tokens=lang_tokens,
            lang_masks=lang_masks,
            state=state,
            actions=actions,
            noise=noise,
            time=time,
        )

        # 3. Log losses
        loss_dict = {}
        loss_dict["losses_after_forward"] = losses.mean().item()
        if action_is_pad is not None:
            # Exclude padded actions from loss computation.
            # This happens at the beginning and end of an episode.
            in_episode_bound = ~action_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.mean().item()
        # Remove padding
        losses = losses[:, :, : self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.mean().item()
        # For backward pass
        loss = losses.mean()
        # For logging
        loss_dict["l2_loss"] = loss.item()
        return loss, loss_dict

    def prepare_images(
        self, batch: dict[str, Tensor]
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Apply Pi0 preprocessing to the images,
        like resizing to 224x224 and padding to keep aspect ratio, and
        convert pixel range from [0.0, 1.0] to [-1.0, 1.0] as requested by SigLIP.

        Returns:
            images: list of images
            img_masks: list of masks indicating if the image is valid.
        """
        images = []
        img_masks = []

        present_img_keys = [key for key in self.config.visual_features if key in batch]
        missing_img_keys = [
            key for key in self.config.visual_features if key not in batch
        ]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch.\
                    At least one expected. (batch: {batch.keys()}) (image_features:{self.config.visual_features})"
            )

        # Preprocess image features present in the batch
        for key in present_img_keys:
            img = batch[key]
            # HACK: Remove the observation step dimension if it is only 1.
            if img.ndim == 5 and img.shape[1] == 1:
                img = img[:, 0, ...]
            # TODO: Do not need to do this here, already done in data config.
            # if self.config.resize_imgs_with_padding is not None:
            #     img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)
            # Normalize from range [0,1] to [-1,1] as expacted by siglip
            # TODO: Already done in self.normalizer.
            # img = img * 2.0 - 1.0
            bsize = img.shape[0]
            device = img.device
            mask = torch.ones(bsize, dtype=torch.bool, device=device)
            images.append(img)
            img_masks.append(mask)
        # Create image features not present in the batch
        # as fully 0 padded images.
        for num_empty_cameras in range(len(missing_img_keys)):
            if num_empty_cameras >= self.config.empty_cameras:
                break
            img = torch.ones_like(img) * -1
            mask = torch.zeros_like(mask)
            images.append(img)
            img_masks.append(mask)
        return images, img_masks

    def prepare_language(
        self, batch: dict[str, list[str] | Any]
    ) -> tuple[Tensor, Tensor]:
        """
        Tokenize the text input
        """
        device = next(iter(batch.values())).device
        # TODO(pi0): Set the prompt key here; dataset should support the task key.
        tasks = batch[PROMPT_PREFIX]

        # PaliGemma prompt has to end with a new line
        tasks = [task if task.endswith("\n") else f"{task}\n" for task in tasks]

        tokenized_prompt = self.language_tokenizer.__call__(
            tasks,
            padding="max_length",
            padding_side="right",
            max_length=self.config.tokenizer_max_length,
            return_tensors="pt",
        )
        lang_tokens = tokenized_prompt["input_ids"].to(device=device)
        lang_masks = tokenized_prompt["attention_mask"].to(
            device=device, dtype=torch.bool
        )
        return lang_tokens, lang_masks

    def prepare_state(self, batch: dict[str, Tensor]) -> Tensor:
        """
        All the states are concatenated together and padded to the max state dimension.
        """
        if batch[OBS_STATE_PREFIX].ndim == 3 and batch[OBS_STATE_PREFIX].shape[-2] == 1:
            state = batch[OBS_STATE_PREFIX][:, 0, :]
        else:
            state = batch[OBS_STATE_PREFIX]
        state = pad_vector(state, self.config.max_state_dim)
        return state

    def prepare_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Pad action"""
        if batch[ACTION].ndim == 3 and batch[ACTION].shape[-2] == 1:
            actions = batch[ACTION][:, 0, :]
        else:
            actions = batch[ACTION]
        actions = pad_vector(actions, self.config.max_action_dim)
        return actions

    # TODO(pi0): Do we need these functions?
    # def _pi_aloha_decode_state(self, state):
    #     # Flip the joints.
    #     for motor_idx in [1, 2, 8, 9]:
    #         state[:, motor_idx] *= -1
    #     # Reverse the gripper transformation that is being applied by the Aloha runtime.
    #     for motor_idx in [6, 13]:
    #         state[:, motor_idx] = aloha_gripper_to_angular(state[:, motor_idx])
    #     return state

    # def _pi_aloha_encode_actions(self, actions):
    #     # Flip the joints.
    #     for motor_idx in [1, 2, 8, 9]:
    #         actions[:, :, motor_idx] *= -1
    #     # Reverse the gripper transformation that is being applied by the Aloha runtime.
    #     for motor_idx in [6, 13]:
    #         actions[:, :, motor_idx] = aloha_gripper_from_angular(actions[:, :, motor_idx])
    #     return actions

    # def _pi_aloha_encode_actions_inv(self, actions):
    #     # Flip the joints again.
    #     for motor_idx in [1, 2, 8, 9]:
    #         actions[:, :, motor_idx] *= -1
    #     # Reverse the gripper transformation that is being applied by the Aloha runtime.
    #     for motor_idx in [6, 13]:
    #         actions[:, :, motor_idx] = aloha_gripper_from_angular_inv(actions[:, :, motor_idx])
    #     return actions

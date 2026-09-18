'''
Author: Si-Yuan Huang
Date: 2025-04-04 10:03:12
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-16 17:25:47
FilePath: /code_new/projects/policy_learning/policy/gr00t/model/gr00t_transforms.py
Description: GR00T batch pre-processing transform
following the Isaac-GR00T pipeline and our data transform interface.
'''
from dataclasses import dataclass, field
from typing import Dict, List, Any
from policy_learning.policy.modules.vlm.eagle.eagle_backbone import EagleProcessor
from robot_common.data_transform_fn import DataTransform
import random
import numpy as np
from robot_common.constants import (
    PROMPT_PREFIX,
)
import torch
import logging
# import time


vlm_processor: EagleProcessor = EagleProcessor()
_LANGUAGE_KEY: str = PROMPT_PREFIX
_VIDEO_KEY: str = "video"
_EMBODIMENT_TAG_MAPPING = {
    "gr1": 24,
    "xarm_dual": 31,  # use the last projector for new embodiment,
}
DEFAULT_SYSTEM_MESSAGE = "You are a helpful assistant."
EAGLE_KEYS = ["pixel_values", "input_ids", "attention_mask"]


def collate_gr00t(features: List[dict], processor: EagleProcessor | Any) -> dict:
    batch = {}
    keys = features[0].keys()
    assert all(
        all(key in feature for key in keys) for feature in features
    ), "All features must have the same keys."

    for key in keys:
        values = [elem[key] for elem in features]
        if key not in EAGLE_KEYS:
            # state, state_mask, action and action_mask.
            # Stack to form the batch dimension.
            batch[key] = torch.from_numpy(np.stack(values))
            # print(f"Key: {key}, Value: {batch[key].shape}, min: {batch[key].min()}, max: {batch[key].max()}")

    vlm_batch = processor.collate_fn(features)
    # merge vlm_batch with batch
    for key in vlm_batch.keys():
        assert key not in batch, f"Key {key} already exists in batch."
        batch[key] = vlm_batch[key]

    return batch


@DataTransform.register_subclass("gr00t_vlm_preprocessing")
@dataclass(frozen=True)
class GR00TVLMPreprocessingTransform(DataTransform):
    language_dropout_prob: float = field(
        default=0.0,
    )
    _language_key: str = field(default=_LANGUAGE_KEY)
    default_instruction: str = field(default="Perform the default behavior.")
    video_concat_order: List[str] = field(default_factory=lambda: [])
    embodiment_tag: str = field(default=lambda: "xarm_dual")

    def _preporcess_video_and_batch_check(self, data: dict) -> dict:
        if len(self.video_concat_order) > 0:
            video_data_list = []
            for key in self.video_concat_order:
                if key not in data:
                    raise ValueError(f"Video key {key} not found in data.")
                this_video_data: np.ndarray = data.pop(key)  
                if isinstance(this_video_data, torch.Tensor):
                    if this_video_data.ndim == 4:
                        is_batched = False
                        batch_size = None
                        # logging.info(f"Original video shape: {this_video_data.shape}")
                        this_video_data = this_video_data.permute(0, 2, 3, 1).numpy()  # [T, H, W, C]
                    elif this_video_data.ndim == 5:
                        is_batched = True
                        batch_size = this_video_data.shape[0]
                        logging.info(f"Original batched video shape: {this_video_data.shape}")
                        this_video_data = this_video_data.permute(0, 1, 3, 4, 2).numpy()  # [B, T, H, W, C]
                    else:
                        raise ValueError(f"Unsupported video number of dimensions: {this_video_data.ndim}")
                    # logging.info(f"Processed video shape: {this_video_data.shape}")
                this_video_data = this_video_data[..., None, :, :, :]  # [T, 1, H, W, C] or [B, T, 1, H, W, C]
                video_data_list.append(this_video_data)
            data[_VIDEO_KEY] = np.concatenate(video_data_list, axis=-4)
            # print(f"Final Processed video shape: {data['video'].shape}")
        return data, is_batched, batch_size

    def _get_embodiment_tag(self) -> int:
        """Get the embodiment tag from the data."""
        assert (
            self.embodiment_tag is not None
        ), "Embodiment tag not set. Please call set_metadata first."
        return _EMBODIMENT_TAG_MAPPING[self.embodiment_tag]

    def _prepare_video(self, data: Dict[str, torch.Tensor | List[str] | np.ndarray]) -> dict:
        """
        Convert our data format to GR00T required format.

        video should be torch.Tensor with shape [T, H, W, C] or [B, T, H, W, C]
        """
        # Prepare the videos - concat to the video key.
        assert _VIDEO_KEY in data, "video key not found in data"
        return data.pop(_VIDEO_KEY)

    def _prepare_language(self, data: dict, eval_mode: bool):
        """Tokenize data['language'] (or default_instruction if missing)."""
        # if self._language_key is not None:
        raw_language = data.pop(_LANGUAGE_KEY, None)
        if raw_language is None:
            return self.default_instruction
        if isinstance(raw_language, list):
            raw_language = raw_language[0]

        # Language dropout
        if not eval_mode and self.language_dropout_prob > 1e-9:
            if random.random() < self.language_dropout_prob:
                raw_language = self.default_instruction

        return raw_language

    def apply_single(
        self,
        data: Dict[str, torch.Tensor | List[str] | np.ndarray],
        eval_mode: bool,
    ) -> Dict[str, torch.Tensor | int]:
        """
        Args:
            data: Dict[str, torch.Tensor | List[str] | np.ndarray] unbatched data, called in dataset class.
                List[str] is for language key; np.ndarray is for video key. torch
        """
        # for key in data.keys():
        #     try:
        #         print(f"Key: {key}, type: {type(data[key])}, Value: {data[key].shape}")
        #     except:
        #         print(f"Key: {key}, type: {type(data[key])}, Value: {data[key]}")
        # transformed_data = {}

        # 1) Prepare video and language with vlm processing.
        # TODO: This is super inefficient.
        images = self._prepare_video(data)  # Will pop the video key from data.
        images = images.astype(np.uint8)

        language = self._prepare_language(data, eval_mode)  # Will pop the language key from data.

        vlm_batch = {"images": images, "language": language}
        vlm_outputs = self._apply_gr00t_processing(vlm_batch)
        data = {**data, **vlm_outputs}
        data["embodiment_id"] = self._get_embodiment_tag()  # Int
        return data

    def apply_batch(self, data: dict, batch_size: int, eval_mode: bool) -> dict:
        """
        Args:
            data: {
                "video": [B, T, V, H, W, C],
                "language": str,
                STATE: [...],  # should be untouched
            }
        """
        assert batch_size == 1, "batch size must be 1. This is for deployment use only."
        data[_VIDEO_KEY] = data[_VIDEO_KEY][0]
        # data[_LANGUAGE_KEY] = data[_LANGUAGE_KEY]
        images = self._prepare_video(data)  # Will pop the video key from data.
        images = images.astype(np.uint8)

        language = self._prepare_language(data, eval_mode)  # Will pop the language key from data.
        print(f"Language: {language}")
        vlm_batch = {"images": images, "language": language}
        vlm_outputs = self._apply_gr00t_processing(vlm_batch)
        vlm_outputs = {k: v.unsqueeze(0) for k, v in vlm_outputs.items()}
        data = {**data, **vlm_outputs}
        data["embodiment_id"] = [self._get_embodiment_tag()]
        return data

    def _apply_gr00t_processing(self, vlm_batch: dict) -> dict:
        """
        Args:
            batch:
                video: [T, V, H, W, C]

        Returns:
            vlm_outputs: {
                "pixel_values": [1, 3, 224, 224],
                "input_ids": [1, 512],
                "attention_mask": [1, 512],
            }
        """
        images = vlm_batch["images"]  # [T, V, H, W, C], T = 1.
        assert images.shape[0] == 1, "double check formatting when doing multi-time step"
        # Remove the singleton time dimension.
        images = images[0]  # [V, H, W, C]
        images = [{"np_array": images[idx]} for idx in range(len(images))]
        if "language" in vlm_batch:
            lang = vlm_batch["language"]
            if isinstance(lang, list):
                lang = lang[0]
        else:
            lang = self.default_instruction
            raise ValueError(f"Language not found for {self.embodiment_tag}")

        prompt = [
            {"role": "system", "content": DEFAULT_SYSTEM_MESSAGE},
            {
                "role": "user",
                "content": lang,
                "image": images,
            },
        ]
        inputs = vlm_processor.prepare_input(params={"prompt": prompt})
        return inputs

    def __call__(self, data: dict, eval_mode: bool = False) -> dict:
        return self.apply(data, eval_mode)

    def apply(self, data: dict, eval_mode: bool) -> dict:
        # start_time = time.time()
        data, is_batched, batch_size = self._preporcess_video_and_batch_check(data)
        if is_batched:
            result = self.apply_batch(data, batch_size, eval_mode)
        else:
            result = self.apply_single(data, eval_mode)
        # logging.info(f"Time taken to process video and language: {time.time() - start_time} seconds")
        return result


if __name__ == "__main__":
    from robot_common.utils.utils_fn import init_logging
    init_logging()
    data = {
        "observation_images_1": torch.randint(0, 255, (1, 3, 224, 224), dtype=torch.uint8),
        "observation_images_2": torch.randint(0, 255, (1, 3, 224, 224), dtype=torch.uint8),
        "action": torch.randint(0, 5, (1, 5), dtype=torch.int32),
        "state": torch.randint(0, 5, (1, 5), dtype=torch.int32),
        "task": "This is a test.",
    }
    transform = GR00TVLMPreprocessingTransform(
        video_concat_order=["observation_images_1", "observation_images_2"],
    )
    data = transform(data, eval_mode=False)
    for key in data.keys():
        try:
            print(f"Key: {key}, type: {type(data[key])}, Value: {data[key].shape}")
        except Exception:
            print(f"Key: {key}, type: {type(data[key])}, Value: {data[key]}")
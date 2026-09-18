"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-09 16:42:47
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-09 17:02:23
FilePath: /code/policy_learning_pipline/robot_learning/policy/observation/timm_obs_encoder.py
Description: Timm-based observation encoder, with unified interface that handles different observation shape requirements.
modified verison for combine image and mask
"""

import copy
import timm
import math
import numpy as np
import torch
import torch.nn as nn
# import torch.nn.functional as F
# import torchvision
import logging
from typing import Optional, List

# import torchvision.transforms.v2
# Model utilities
from policy_learning.policy.modules.observation_encoders.base_obs_encoder import BaseObsEncoder
from policy_learning.policy.modules.observation_encoders.state_action_encoders import StateMlpEncoder
from robot_common.utils.pytorch_util import replace_submodules
from policy_learning.policy.modules.observation_encoders.timm_obs_encoder import AttentionPool2d
from robot_common.constants import OBS_PREFIX

logger = logging.getLogger(__name__)


class TimmObsEncoder(BaseObsEncoder):
    def __init__(
        self,
        shape_meta: dict,
        n_obs_steps: int,
        model_name: str,
        pretrained: bool,
        global_pool: str = "",
        legacy_shape_meta: bool = False,
        transforms: list = None,  # Currently not used; transforms done in dataset.
        frozen: bool = False,
        # replace BatchNorm with GroupNorm
        use_group_norm: bool = False,
        # use single rgb model for all rgb inputs
        share_rgb_model: bool = False,
        vision_aggregation: str = "attention_pool_2d",
        feature_aggregation: str = "all",  # "all, token, feature"
        downsample_ratio: int = 32,
        position_encording: str = "learnable",
        # For transformer-based models, project the feature to n_emb
        lowdim_embed_dims: Optional[List[int]] = None,
        n_emb: int = 768,
        feature_projection: bool = False,
        **kwargs,
    ):
        """
        Assumes rgb input: B,To,C,H,W
        Assumes low_dim input: B,To,D


        Args:
            shape_meta: dict, shape meta for observation and action
            model_name: str, name of the timm model
            pretrained: bool, whether to use pretrained model
            frozen: bool, whether to freeze the vision encoder
            global_pool: '' means no pooling - we use self-defined vision_aggregation
            transforms: list, custom transforms for images additional to the default crop and resize.
                Currently not used; transforms done in dataset.
            frozen: bool, whether to freeze the vision encoder
            use_group_norm: bool, whether to use group normalization, ignored if pretrained is True
            share_rgb_model: bool, whether to share the rgb model for all rgb inputs
            vision_aggregation: ['attention_pool_2d', 'avg', 'cls', etc.], Note cls is only for ViT.
            feature_aggregation: ['all', 'token', 'feature'], how to aggregate the final output
            downsample_ratio: Downsample ratio that affects ResNet's final feature map size. 32: 7*7, 16: 14*14.
            position_encording: str, position encoding method only for transformer based aggregation.
            n_emb: int, embedding dimension, works if feature_projection is True.
            feature_projection: bool, whether to project the feature to n_emb.
        """
        super().__init__()
        # ============Parse shape meta============
        rgb_keys = list()
        low_dim_keys = list()
        # ============Model dicts to initialize============
        key_model_map = nn.ModuleDict()  # Models for each key
        # key_transform_map = nn.ModuleDict() # Preprocessing for each key
        if feature_projection:
            key_projection_map = (
                nn.ModuleDict()
            )  # Feature dim Linear Projection for each key
        key_shape_map = dict()  # TODO: Use unified function.
        # ============Model Creation============
        assert (
            global_pool == ""
        )  # '' means no pooling - we use self-defined vision aggregation
        model = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            global_pool=global_pool,  # '' means no pooling
            num_classes=0,  # remove classification layer
        )
        self.model_name = model_name
        # ============Detach model if frozen============
        if frozen:
            # freeze all parameters for observation encoder
            logger.info("[TimmObsEncoder] Freezing model parameters")
            assert pretrained
            for param in model.parameters():
                param.requires_grad = False
        # ============Model Modifications============
        feature_dim = None
        if model_name.startswith("resnet"):
            # ============ResNet Modifications============
            # the last layer is nn.Identity() because num_classes is 0
            # second last layer is AdaptivePool2d, which is also identity because global_pool is empty
            if downsample_ratio == 32:
                modules = list(model.children())[:-2]
                model = torch.nn.Sequential(*modules)
                feature_dim = 512
            elif downsample_ratio == 16:
                modules = list(model.children())[:-3]
                model = torch.nn.Sequential(*modules)
                feature_dim = 256
            else:
                raise NotImplementedError(
                    f"Unsupported downsample_ratio: {downsample_ratio}"
                )
        elif model_name.startswith("convnext"):
            # ============ConvNext Modifications============
            # TODO: This is not tested.
            # the last layer is nn.Identity() because num_classes is 0
            # second last layer is AdaptivePool2d, which is also identity because global_pool is empty
            if downsample_ratio == 32:
                modules = list(model.children())[:-2]
                model = torch.nn.Sequential(*modules)
                feature_dim = 1024
            else:
                raise NotImplementedError(
                    f"Unsupported downsample_ratio: {downsample_ratio}"
                )

        # TODO: This hierarchy is not clear.
        if use_group_norm and not pretrained:
            logger.info("[TimmObsEncoder] Replacing BatchNorm with GroupNorm")
            model = replace_submodules(
                root_module=model,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=(
                        (x.num_features // 16)
                        if (x.num_features % 16 == 0)
                        else (x.num_features // 8)
                    ),
                    num_channels=x.num_features,
                ),
            )

        image_shape = None
        if legacy_shape_meta:
            # TODO(siyuan): Remove this after conversion.
            obs_shape_meta = shape_meta["obs"]
            for key, attr in obs_shape_meta.items():
                shape = tuple(attr["shape"])
                type = attr.get("type", "low_dim")
                if type == "rgb":
                    assert image_shape is None or image_shape == shape[1:]
                    image_shape = shape[1:]
        else:
            obs_shape_meta = {}
            for key, attr in shape_meta.items():
                if key.startswith(OBS_PREFIX):
                    type = attr.get("dtype")
                    shape = tuple(attr["shape"])
                    obs_shape_meta[key] = attr
                    if type == "video" or type == "image":
                        assert image_shape is None or image_shape == shape[1:]
                        image_shape = shape[1:]

        # ============vision backbone's raw featuremap aggregation============
        # This includes the postprocess of the high-dim feature map from resnet
        # or Select output token from ViT
        self.vision_aggregation = vision_aggregation
        if model_name.startswith("vit"):
            # assert self.vision_aggregation is None # vit uses the CLS token
            if self.vision_aggregation == "all_tokens":
                # Use all tokens from ViT
                logger.info("[TimmObsEncoder] ViT will use all tokens.")
            elif self.vision_aggregation == "cls":
                logger.info("[TimmObsEncoder] ViT will use the CLS token.")
            else:
                raise NotImplementedError(
                    f"Unsupported vision_aggregation for ViT: {self.vision_aggregation}"
                )
        else:
            feature_map_shape = [
                int(math.ceil(x / downsample_ratio)) for x in image_shape
            ]
            # print("Feature map shape:", feature_map_shape)
            # ResNet-based models
            if self.vision_aggregation == "attention_pool_2d":
                self.attention_pool_2d = AttentionPool2d(
                    spacial_dim=feature_map_shape,
                    embed_dim=feature_dim,
                    num_heads=feature_dim // 64,
                    output_dim=feature_dim,
                )
            elif self.vision_aggregation == "soft_attention":
                self.attention = nn.Sequential(
                    nn.Linear(feature_dim, 1, bias=False), nn.Softmax(dim=1)
                )
            elif self.vision_aggregation == "spatial_embedding":
                self.spatial_embedding = torch.nn.Parameter(
                    torch.randn(
                        feature_map_shape[0] * feature_map_shape[1], feature_dim
                    )
                )
            elif self.vision_aggregation == "transformer":
                if position_encording == "learnable":
                    self.position_embedding = torch.nn.Parameter(
                        torch.randn(
                            feature_map_shape[0] * feature_map_shape[1] + 1, feature_dim
                        )
                    )
                elif position_encording == "sinusoidal":
                    num_features = feature_map_shape[0] * feature_map_shape[1] + 1
                    self.position_embedding = torch.zeros(num_features, feature_dim)
                    position = torch.arange(
                        0, num_features, dtype=torch.float
                    ).unsqueeze(1)
                    div_term = torch.exp(
                        torch.arange(0, feature_dim, 2).float() * (-math.log(2 * num_features) / feature_dim)
                    )
                    self.position_embedding[:, 0::2] = torch.sin(position * div_term)
                    self.position_embedding[:, 1::2] = torch.cos(position * div_term)
                self.aggregation_transformer = nn.TransformerEncoder(
                    encoder_layer=nn.TransformerEncoderLayer(
                        d_model=feature_dim, nhead=4
                    ),
                    num_layers=4,
                )

        # ============Image Transformations============
        # if transforms is not None and not isinstance(transforms[0], torch.nn.Module):
        #     assert transforms[0].type == 'RandomCrop'
        #     ratio = transforms[0].ratio
        #     # Must-have random crop and resize, and customizable transforms
        #     transforms = [
        #         torchvision.transforms.v2.RandomCrop(
        #             size=(int(image_shape[0] * ratio), int(image_shape[1] * ratio))
        #         ),
        #         torchvision.transforms.v2.Resize(size=tuple(image_shape), antialias=True)
        #     ] + transforms[1:]
        # image_transform = nn.Identity() if transforms is None else torch.nn.Sequential(*transforms)

        # ============Prepare model for all the keys============
        for key, attr in obs_shape_meta.items():
            # TODO(siyuan): Conversion to new feature format.
            shape = tuple(attr["shape"])
            key_shape_map[key] = shape

            type = attr.get("dtype")
            if legacy_shape_meta:  # TODO: Remove this after conversion.
                type = attr.get("type", "low_dim")

            if type == "video" or type == "image" or type == "rgb":
                if key == "observation_images_head_mask":
                    continue

                # Determine if rgb model is shared
                this_model = model if share_rgb_model else copy.deepcopy(model)
                # Check if input shape has 6 channels and modify first conv layer if needed
                if key == "observation_images_head":
                    # print(f"key: {key}, shape: {shape}")

                    shape = (6,) + shape[1:]
                    key_shape_map[key] = shape

                    # print(f"key: {key}, shape: {shape}")

                    first_conv = list(this_model.children())[0]
                    # print(first_conv)

                    # Create new conv layer with 6 input channels but same other params
                    new_conv = nn.Conv2d(
                        in_channels=6,
                        out_channels=first_conv.out_channels,
                        kernel_size=first_conv.kernel_size,
                        stride=first_conv.stride,
                        padding=first_conv.padding,
                        bias=first_conv.bias is not None,
                    )

                    # Initialize new weights - repeat original weights for extra channels
                    with torch.no_grad():
                        new_conv.weight[:, :3] = first_conv.weight
                        new_conv.weight[:, 3:] = first_conv.weight
                        if first_conv.bias is not None:
                            new_conv.bias = first_conv.bias

                    # replace the first conv layer
                    this_model[0] = new_conv

                rgb_keys.append(key)

                key_model_map[key] = this_model
                # ============Handle feature projection============
                if feature_projection:
                    with torch.no_grad():
                        example_img = torch.zeros((2,) + tuple(shape))  # (1, C, H, W)
                        example_feature_map = this_model(
                            example_img
                        )  # (1, n_tokens, feature_dim) or (1, C', H', W')
                        example_features = self.aggregate_feature(example_feature_map)
                        logger.info(
                            "[TimmObsEncoder] key:{}, shape from model:{}, After aggregation:{}".format(
                                key, example_feature_map.shape, example_features.shape
                            )
                        )
                        feature_shape = example_features.shape
                        feature_size = feature_shape[-1]
                    if feature_size != n_emb:
                        # If feature size is not the same as n_emb, we need to project it to n_emb.
                        proj = nn.Linear(in_features=feature_size, out_features=n_emb)
                    else:
                        proj = nn.Identity()
                    key_projection_map[key] = proj
                # this_transform = image_transform
                # key_transform_map[key] = this_transform
            elif type == "float32" or type == "low_dim":
                # TODO(siyuan): StateMLP for state features.
                # TODO(siyuan): This should be either using feature projection or specified mlp shape.
                # ============Handle low_dim projection============
                if lowdim_embed_dims is not None:
                    # This function will override the feature projection if it exists.
                    key_model_map[key] = StateMlpEncoder(
                        lowdim_embed_dims=lowdim_embed_dims, input_shape=shape[0]
                    )
                    shape = lowdim_embed_dims[-1]  # Prepare for feature projection
                if feature_projection:
                    dim = np.prod(shape)  # theoretically, this is simply the input dim
                    # proj = nn.Identity()
                    if dim != n_emb:
                        proj = nn.Linear(in_features=dim, out_features=n_emb)
                    else:
                        proj = nn.Identity()
                    key_projection_map[key] = proj
                    # print("Projection keys:  ",key)
                low_dim_keys.append(key)
            else:
                raise RuntimeError(f"Unsupported obs type: {type}")

        # =============== Vision Aggregation ===============
        # The raw list of features we got from  the model is like
        # - (B, To, n_tokens, feature_dim)
        # We want to aggregate in different ways for different backbones.
        # - all: (B, To, n_tokens, feature_dim) -> (B, To*n_tokens*feature_dim)
        # - token: (B, To, n_tokens, feature_dim) -> (B, To*n_tokens, feature_dim)
        # - feature: (B, To, n_tokens, feature_dim) -> (B, To, n_tokens*feature_dim)
        if feature_aggregation == "all":
            self.feature_aggregation_dimensions = [1, -1]
        elif feature_aggregation == "token":
            self.feature_aggregation_dimensions = [1, 2]
        elif feature_aggregation == "feature":
            # This is for old transformer diffusion policy
            self.feature_aggregation_dimensions = [2, 3]
        # ============Log keys============
        rgb_keys = sorted(rgb_keys)
        low_dim_keys = sorted(low_dim_keys)
        logger.info("[TimmObsEncoder] image keys: {}".format(rgb_keys))
        logger.info("[TimmObsEncoder] state keys: {}".format(low_dim_keys))
        # print('Projection keys:  ', key_projection_map.keys())
        # ============Update shape meta============
        keys_to_process = list(obs_shape_meta.keys())

        for key in keys_to_process:
            # Special handling for d455 image - combine with mask
            if key == "observation_images_head":
                # Create a copy of the attribute and update the shape
                new_attr = obs_shape_meta[key].copy()
                new_attr["shape"] = [6, 224, 224]  # Update to 6 channels
                obs_shape_meta[key] = new_attr
            elif key == "observation_images_head_mask":
                # Remove the mask entry
                obs_shape_meta.pop(key)

        # print(f"obs_shape_meta_after_conversion: {obs_shape_meta}")

        self.obs_shape_meta = obs_shape_meta
        self.feature_aggregation = feature_aggregation
        self.embed_states = lowdim_embed_dims is not None
        self.key_model_map = key_model_map
        # self.key_transform_map = key_transform_map
        self.feature_projection = feature_projection
        if feature_projection:
            self.key_projection_map = key_projection_map
            self.n_emb = n_emb
        self.share_rgb_model = share_rgb_model
        self.rgb_keys = rgb_keys
        self.low_dim_keys = low_dim_keys
        self.key_shape_map = key_shape_map
        self._output_shape = None
        self.n_obs_steps = n_obs_steps
        self.kwargs = kwargs  # TODO: remove this
        # logger.info(
        #     "number of parameters: %e", sum(p.numel() for p in self.parameters())
        # )
        # print(key_shape_map)

    def aggregate_feature(self, feature):
        """
        Input:  (B*To, n_tokens, feature_dim) from ViT
                (B*To, C, H, W) from ResNet

        Output: (B*To, n or 1, feature_dim)
        """
        # ===========ViT token selection============
        if self.model_name.startswith("vit"):
            # vit uses the CLS token
            if self.vision_aggregation == "cls":
                return feature[:, [0], :]  # (B*T,1,n_emb)
            # or use all tokens
            elif self.vision_aggregation == "all_tokens":
                return feature  # (B*T, num_vit_tokens, n_emb)
            else:
                raise NotImplementedError(
                    f"Unsupported vision_aggregation for ViT: {self.vision_aggregation}"
                )

        # ===========resnet ============
        # Input: (B*T, Channel, feature_map[0], feature_map[1])
        assert len(feature.shape) == 4
        if self.vision_aggregation == "attention_pool_2d":
            return self.attention_pool_2d(feature).unsqueeze(1)  # (B*T, 1, n_emb)

        # TODO: possible bug here, but not used or tested
        feature = torch.flatten(feature, start_dim=-2)  # (B*T, 512, 7*7)
        feature = torch.transpose(feature, 1, 2)  # (B*T, 7*7, 512)

        # To (B*T, 1, 512)
        if self.vision_aggregation == "avg":
            return torch.mean(feature, dim=[1], keepdim=True)
        elif self.vision_aggregation == "max":
            return torch.amax(feature, dim=[1], keepdim=True)
        elif self.vision_aggregation == "soft_attention":
            weight = self.attention(feature)
            return torch.sum(feature * weight, dim=1, keepdim=True)
        elif self.vision_aggregation == "spatial_embedding":
            return torch.mean(feature * self.spatial_embedding, dim=1, keepdim=True)
        # ============TODO: untested modules Transformer============
        elif self.vision_aggregation == "transformer":
            zero_feature = torch.zeros(
                feature.shape[0], 1, feature.shape[-1], device=feature.device
            )
            if self.position_embedding.device != feature.device:
                self.position_embedding = self.position_embedding.to(feature.device)
            feature_with_pos_embedding = (
                torch.concat([zero_feature, feature], dim=1) + self.position_embedding
            )
            feature_output = self.aggregation_transformer(feature_with_pos_embedding)
            return feature_output[:, 0]
        else:
            assert self.vision_aggregation is None
            return feature

    def forward(self, obs_dict):
        """
        Assume image input shape is (B,To,C,H,W)
        Assume low_dim input shape is (B,To,D)

        """
        features = list()
        batch_size = next(iter(obs_dict.values())).shape[0]

        # process rgb input
        for key in self.rgb_keys:
            img = obs_dict[key]
            B, To = img.shape[:2]
            assert B == batch_size
            assert img.shape[2:] == self.key_shape_map[key]
            img = img.reshape(B * To, *img.shape[2:])  # (B*To, C, H, W)
            # img = self.key_transform_map[key](img)
            raw_feature = self.key_model_map[key](img)  # Pass thru encoder
            feature = self.aggregate_feature(raw_feature)  # (B*To, 1, feature_dim)
            # TODO: remove this sanity check
            assert (
                len(feature.shape) == 3 and feature.shape[0] == B * To
            )  # ideally (B*To, n_tokens, feature_dim)
            # ===========Handle feature projection============
            if self.feature_projection and key in self.key_projection_map:
                # This is for transformer-based models that requires projection to n_emb
                feature = self.key_projection_map[key](
                    feature
                )  # (B*To, n_tokens, n_emb)
                # TODO: comment out this sanity check
                assert feature.shape[-1] == self.n_emb
                # feature = emb.reshape(B, -1, self.n_emb) # (B, To, n_emb)
            # Reshape to (B, To, n_tokens, n_emb)
            feature = feature.reshape(B, To, *feature.shape[1:])
            # Aggregate features according to feature_aggregation
            feature = torch.flatten(
                feature,
                start_dim=self.feature_aggregation_dimensions[0],
                end_dim=self.feature_aggregation_dimensions[1],
            )
            features.append(feature)

        # process lowdim input
        for key in self.low_dim_keys:
            data = obs_dict[key]  # (B, To, D)
            B, To = data.shape[:2]
            assert B == batch_size
            assert data.shape[2:] == self.key_shape_map[key]
            if self.embed_states:
                data = self.key_model_map[key](data)
            # ===========Handle feature projection============
            if self.feature_projection and key in self.key_projection_map:
                data = self.key_projection_map[key](data)  # (B, To, n_emb)
                assert data.shape[-1] == self.n_emb
            if self.feature_aggregation == "all":
                data = data.reshape(B, -1)  # (B, To*n_emb)
            features.append(data)
        # print("Single feature shape:")
        # for feature in features:
        #     print(feature.shape)
        # concatenate all features

        if self.feature_aggregation == "feature":
            result = torch.cat(features, dim=-1)
        else:
            result = torch.cat(features, dim=1)
        return result

    @property
    def feature_dim(self):
        if self._output_shape is None:
            with torch.no_grad():
                example_obs_dict = dict()
                obs_shape_meta = self.obs_shape_meta
                # print(f"obs_shape_meta: {obs_shape_meta}")
                for key, attr in obs_shape_meta.items():
                    shape = tuple(attr["shape"])
                    this_obs = torch.zeros(
                        (1, self.n_obs_steps) + shape,
                        dtype=self.dtype,
                        device=self.device,
                    )
                    # print(f"key: {key}, shape: {this_obs.shape}")
                    example_obs_dict[key] = this_obs
                example_output = self.forward(example_obs_dict)
            self._output_shape = example_output.shape
        return self._output_shape


def test():

    shape_meta = {
        "obs": {
            "observation_images_gopro": {
                "shape": [3, 224, 224],  # Shape fed into the encoder
                "raw_shape": [480, 640, 3],  # Shape from raw sensor
                "type": "rgb",
                "hz": 30,
            },
            "observation_images_d455": {
                "shape": [3, 224, 224],
                "raw_shape": [480, 640, 3],
                "type": "rgb",
                "hz": 30,
            },
            "observation_states_ee_pose": {
                "shape": [9],  # 3D position + 6D orientation
                "raw_shape": [6],  # 3D position + 3D ZYX
                "type": "low_dim",
                "hz": 200,
            },
            "observation_states_joint_angle": {
                "shape": [7],  # 7 joint angles
                "raw_shape": [7],  # 7 joint angles
                "type": "low_dim",
                "hz": 200,
            },
            "observation_states_gripper_position": {
                "shape": [1],
                "raw_shape": [1],
                "type": "low_dim",
                "hz": 200,
            },
        },
        "action": {"shape": [10]},  # 3D position + 6D orientation + 1d gripper
    }
    # Test ViT
    encoder = TimmObsEncoder(
        shape_meta,
        legacy_shape_meta=True,
        model_name="vit_base_patch16_clip_224.openai",
        n_obs_steps=2,
        pretrained=True,
        global_pool="",
        transforms=None,
        frozen=False,
        share_rgb_model=False,
        vision_aggregation="cls",
        feature_aggregation="token",
        imagenet_norm=False,
        n_emb=768,
        feature_projection=True,
        lowdim_embed_dims=[128],
    )

    test_obs_dict = {
        "observation_images_gopro": torch.randn(5, 2, 3, 224, 224),
        "observation_images_d455": torch.randn(5, 2, 3, 224, 224),
        "observation_states_ee_pose": torch.randn(5, 2, 9),
        "observation_states_joint_angle": torch.randn(5, 2, 7),
        "observation_states_gripper_position": torch.randn(5, 2, 1),
    }
    output = encoder(test_obs_dict)
    assert output.shape == (5, 10, 768)
    print("Output feature dim:", output.shape)
    print("Feature dim from property:", encoder.feature_dim)
    print("Output feature dim:", output.shape)


if __name__ == "__main__":
    test()

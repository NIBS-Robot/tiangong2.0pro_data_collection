"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-09 16:42:47
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2026-01-22 16:23:43
FilePath: /policy_learning/src/policy_learning/policy/diffpo/timm_obs_encoder.py
Description:
1. Timm observation encoder; supporting resnet, vit, etc.
2. with optional state mlp encoder for low-dim observations.
"""
from typing import Tuple
import torch.nn.functional as F
import copy
import timm
import math
import torch
import logging
import numpy as np
import torch.nn as nn
from dataclasses import dataclass

from typing import Optional, Callable

from policy_learning.policy.modules.observation_encoders.base_obs_encoder import BaseObsEncoder
from policy_learning.policy.modules.observation_encoders.state_action_encoders import StateMlpEncoder

# from robot_common.utils.pytorch_util import replace_submodules
# from policy_learning.policy.modules.observation_encoders.vision_modules import AttentionPool2d
from robot_common.constants import OBS_PREFIX


def replace_submodules(
    root_module: nn.Module,
    predicate: Callable[[nn.Module], bool],
    func: Callable[[nn.Module], nn.Module],
) -> nn.Module:
    """
    predicate: Return true if the module is to be replaced.
    func: Return new module to use.
    """
    if predicate(root_module):
        return func(root_module)

    bn_list = [
        k.split(".")
        for k, m in root_module.named_modules(remove_duplicate=True)
        if predicate(m)
    ]
    for *parent, k in bn_list:
        parent_module = root_module
        if len(parent) > 0:
            parent_module = root_module.get_submodule(".".join(parent))
        if isinstance(parent_module, nn.Sequential):
            src_module = parent_module[int(k)]
        else:
            src_module = getattr(parent_module, k)
        tgt_module = func(src_module)
        if isinstance(parent_module, nn.Sequential):
            parent_module[int(k)] = tgt_module
        else:
            setattr(parent_module, k, tgt_module)
    # verify that all BN are replaced
    bn_list = [
        k.split(".")
        for k, m in root_module.named_modules(remove_duplicate=True)
        if predicate(m)
    ]
    assert len(bn_list) == 0
    return root_module


@dataclass
class TimmObsEncoderConfig:
    """
    Configuration for TimmObsEncoder.
    """
    model_name: str
    pretrained: bool = False
    global_pool: str = ""
    legacy_shape_meta: bool = False
    transforms: list | None = None
    frozen: bool = False
    use_group_norm: bool = False
    share_rgb_model: bool = False
    vision_aggregation: str = "attention_pool_2d"
    spatial_softmax_num_keypoints: int = 512
    feature_aggregation: str = "all"  # "all, token, feature"
    downsample_ratio: int = 32
    position_encording: str = "learnable"
    lowdim_embed_dims: Optional[Tuple[int, ...]] = None
    lowdim_activation_fn: str = "relu"
    lowdim_out_activation: bool = True
    n_emb: int = 768
    feature_projection: bool = False
    encode_image_only: bool = False
    # image_embed_dims: Optional[int] = None


class AttentionPool2d(nn.Module):
    def __init__(
        self,
        spacial_dim: Tuple[int, int],
        embed_dim: int,
        num_heads: int,
        output_dim: int = None,
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(
            torch.randn(spacial_dim[0] * spacial_dim[1] + 1, embed_dim) / embed_dim**0.5
        )
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x):
        x = x.flatten(start_dim=2).permute(2, 0, 1)  # NCHW -> (HW)NC
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x[:1],
            key=x,
            value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat(
                [self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]
            ),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False,
        )
        return x.squeeze(0)


class SpatialSoftmax(nn.Module):
    """
    Spatial Soft Argmax operation described in "Deep Spatial Autoencoders for Visuomotor Learning" by Finn et al.
    (https://arxiv.org/pdf/1509.06113). A minimal port of the robomimic implementation.

    At a high level, this takes 2D feature maps (from a convnet/ViT) and returns the "center of mass"
    of activations of each channel, i.e., keypoints in the image space for the policy to focus on.

    Example: take feature maps of size (512x10x12). We generate a grid of normalized coordinates (10x12x2):
    -----------------------------------------------------
    | (-1., -1.)   | (-0.82, -1.)   | ... | (1., -1.)   |
    | (-1., -0.78) | (-0.82, -0.78) | ... | (1., -0.78) |
    | ...          | ...            | ... | ...         |
    | (-1., 1.)    | (-0.82, 1.)    | ... | (1., 1.)    |
    -----------------------------------------------------
    This is achieved by applying channel-wise softmax over the activations (512x120) and computing the dot
    product with the coordinates (120x2) to get expected points of maximal activation (512x2).

    The example above results in 512 keypoints (corresponding to the 512 input channels). We can optionally
    provide num_kp != None to control the number of keypoints. This is achieved by a first applying a learnable
    linear mapping (in_channels, H, W) -> (num_kp, H, W).
    """

    def __init__(self, input_shape, num_kp=None):
        """
        Args:
            input_shape (list): (C, H, W) input feature map shape.
            num_kp (int): number of keypoints in output. If None, output will have the same number of channels as input.
        """
        super().__init__()

        assert len(input_shape) == 3
        self._in_c, self._in_h, self._in_w = input_shape

        if num_kp is not None and self._in_c != num_kp:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        # we could use torch.linspace directly but that seems to behave slightly differently than numpy
        # and causes a small degradation in pc_success of pre-trained models.
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        # register as buffer so it's moved to the correct device.
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, C, H, W) input feature maps.
        Returns:
            (B, K, 2) image-space coordinates of keypoints.
        """
        if self.nets is not None:
            features = self.nets(features)

        # [B, K, H, W] -> [B * K, H * W] where K is number of keypoints
        features = features.reshape(-1, self._in_h * self._in_w)
        # 2d softmax normalization
        attention = F.softmax(features, dim=-1)
        # [B * K, H * W] x [H * W, 2] -> [B * K, 2] for spatial coordinate mean in x and y dimensions
        expected_xy = attention @ self.pos_grid
        # reshape to [B, K, 2]
        feature_keypoints = expected_xy.view(-1, self._out_c, 2)

        return feature_keypoints

class TimmObsEncoder(BaseObsEncoder):
    def __init__(
        self,
        shape_meta: dict,
        n_obs_steps: int,
        model_name: str,
        pretrained: bool,
        global_pool: str = "",
        legacy_shape_meta: bool = False,
        # transforms: list = None,  # Currently not used; transforms done in dataset.
        frozen: bool = False,
        # replace BatchNorm with GroupNorm
        use_group_norm: bool = False,
        # use single rgb model for all rgb inputs
        share_rgb_model: bool = False,  # TODO(UMI): Define a group of keys sharing the same model.
        vision_aggregation: str = "attention_pool_2d",
        spatial_softmax_num_keypoints: int = 512,
        feature_aggregation: str = "all",  # "all, token, feature"
        downsample_ratio: int = 32,
        position_encording: str = "learnable",
        # For transformer-based models, project the feature to n_emb
        lowdim_embed_dims: Optional[Tuple[int, ...]] = None,
        lowdim_activation_fn: str = "relu",
        lowdim_out_activation: bool = True,
        n_emb: int = 768,
        feature_projection: bool = False,
        encode_image_only: bool = False,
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
        key_model_map = nn.ModuleDict()  # Models for each key
        # key_transform_map = nn.ModuleDict() # Preprocessing for each key
        if feature_projection:
            key_projection_map = (
                nn.ModuleDict()
            )  # Feature dim Linear Projection for each key
        key_shape_map = dict()  # TODO: Use unified function.

        assert global_pool == ""
        model: nn.Module = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            global_pool=global_pool,  # '' means no pooling
            num_classes=0,  # remove classification layer
        )
        self.model_name = model_name

        if frozen:
            # freeze only the model parameters from the timm model
            assert pretrained, "Pretrained model is required for frozen observation encoder."
            model.eval()
            for param in model.parameters():
                param.requires_grad = False

        feature_dim = None
        if model_name.startswith("resnet"):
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

        if use_group_norm and not pretrained:
            # logging.info("[TimmObsEncoder] Replacing BatchNorm with GroupNorm")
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
        # if legacy_shape_meta:
        #     # TODO(siyuan): Remove this after conversion.
        #     obs_shape_meta = shape_meta["obs"]
        #     for key, attr in obs_shape_meta.items():
        #         shape = tuple(attr["shape"])
        #         type = attr.get("type", "low_dim")
        #         if type == "rgb":
        #             assert image_shape is None or image_shape == shape[1:]
        #             image_shape = shape[1:]
        # else:
        obs_shape_meta = {}
        for key, attr in shape_meta.items():
            if key.startswith(OBS_PREFIX):
                type = attr.get("dtype")
                shape = tuple(attr["shape"])
                obs_shape_meta[key] = attr
                if type in ["video", "image", "visual"]:
                    assert image_shape is None or image_shape == shape[1:]
                    image_shape = shape[1:]

        # ============vision backbone's raw featuremap aggregation============
        # This includes the postprocess of the high-dim feature map from resnet
        # or Select output token from ViT
        self.vision_aggregation = vision_aggregation

        rgb_keys = []  # image keys
        low_dim_keys = []  # low_dim keys, e.g. state.
        for key in sorted(obs_shape_meta.keys()):
            attr = obs_shape_meta[key]
            shape = tuple(attr["shape"])
            key_shape_map[key] = shape

            type = attr.get("dtype", "float32")
            # if legacy_shape_meta:  # TODO: Remove this after conversion.
            #     type = attr.get("type", "float32")
            # TODO: Remove old convention.
            if type in ["visual", "video", "image", "rgb"]:
                rgb_keys.append(key)
                this_model = model if share_rgb_model else copy.deepcopy(model)
                with torch.no_grad():
                    example_img = torch.zeros((1,) + tuple(shape))  # (1, C, H, W)
                    example_feature_map = this_model(
                        example_img
                    )  # (1, n_tokens, feature_dim) or (1, C', H', W')
                if self.vision_aggregation == "spatial_softmax" and self.spatial_softmax is None:
                    self.spatial_softmax = nn.Sequential(
                        SpatialSoftmax(input_shape=example_feature_map.shape[1:], num_kp=spatial_softmax_num_keypoints),
                        nn.Flatten(start_dim=1),
                        nn.Linear(in_features=spatial_softmax_num_keypoints * 2, out_features=spatial_softmax_num_keypoints),
                        nn.GELU(),
                    )
                    # example_feature_map_after_spatial_softmax = self.spatial_softmax(example_feature_map)
                    # print(f"example_feature_map_after_spatial_softmax shape: {example_feature_map_after_spatial_softmax.shape}")
                if shape[0] != 3:
                    assert model_name.startswith("resnet"), \
                        "Only resnet is supported for image channel expansion."
                    # Check if input IMAGE shape has 6 channels and modify first conv layer if needed
                    # TODO: This solution is not general - only works for resnet.
                    # Get the first conv layer
                    first_conv = list(this_model.children())[0][0]
                    new_conv = nn.Conv2d(
                        in_channels=shape[0],
                        out_channels=first_conv.out_channels,
                        kernel_size=first_conv.kernel_size,
                        stride=first_conv.stride,
                        padding=first_conv.padding,
                        bias=first_conv.bias is not None,
                    )

                    with torch.no_grad():
                        new_conv.weight[:, :3] = first_conv.weight
                        new_conv.weight[:, 3:] = first_conv.weight
                        if first_conv.bias is not None:
                            new_conv.bias = first_conv.bias
                    new_conv.requires_grad_(True)  # the new parameters should be trainable.

                    this_model.features[0][0] = new_conv
                    logging.info(
                        "Expanding conv layer for key: {} with shape: {}".format(
                            key, shape
                        )
                    )
                key_model_map[key] = this_model
                # ============Handle feature projection============
                if feature_projection:
                    with torch.no_grad():
                        example_features = self.aggregate_feature(example_feature_map, None)
                        # logging.info(
                        #     "[TimmObsEncoder] key:{}, shape from model:{}, After aggregation:{}".format(
                        #         key, example_feature_map.shape, example_features.shape
                        #     )
                        # )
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
            elif type in ["state", "float32", "low_dim"]:
                if encode_image_only:
                    logging.info(f"Ignoreing low_dim key: {key} for {encode_image_only=}.")
                    continue
                # ============Handle low_dim projection============
                if lowdim_embed_dims is not None:
                    # This function will override the feature projection if it exists.
                    key_model_map[key] = StateMlpEncoder(
                        lowdim_embed_dims=lowdim_embed_dims,
                        input_shape=shape[0],
                        activation=lowdim_activation_fn,
                        out_activation=lowdim_out_activation,
                    )
                    shape = lowdim_embed_dims[-1]  # Prepare for feature projection
                if feature_projection:
                    dim = np.prod(shape)  # theoretically, this is simply the input dim
                    # proj = nn.Identity()
                    if dim != n_emb:
                        proj = nn.Linear(in_features=dim, out_features=n_emb)
                        # initialze the linear layer
                        nn.init.normal_(proj.weight, mean=0.0, std=0.02)
                        nn.init.zeros_(proj.bias)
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
        self.rgb_keys = sorted(rgb_keys)
        self.low_dim_keys = sorted(low_dim_keys)
        self.key_shape_map = key_shape_map
        self.key_model_map = key_model_map
        self.feature_aggregation = feature_aggregation
        self.n_obs_steps = n_obs_steps
        self.encode_image_only = encode_image_only
        self.share_rgb_model = share_rgb_model
        # self.key_transform_map = key_transform_map
        self.feature_projection = feature_projection
        logging.info(f'[TimmObsEncoder] Created encoder for image keys: {rgb_keys}')
        logging.info(f'[TimmObsEncoder] Created encoder for state keys: {low_dim_keys}')
        # print('Projection keys:  ', key_projection_map.keys())

        if model_name.startswith("vit"):
            # assert self.vision_aggregation is None # vit uses the CLS token
            # HACK: forward with vision_aggregation == "all_tokens"
            original_vision_aggregation = self.vision_aggregation
            self.vision_aggregation = "all_tokens"
            self.positional_embedding = None
            output_shape = self.get_feature_dim(obs_shape_meta, n_obs_steps)  # (B, num_tokens, feature_dim)
            logging.info(f"@=> ViT transformer aggregation output shape: {output_shape}")
            self.vision_aggregation = original_vision_aggregation
            self.positional_embedding = torch.nn.Parameter(
                torch.randn(len(rgb_keys), output_shape[2])
            )  # (num_tokens, feature_dim)
            # init with mean=0, std=0.02
            nn.init.normal_(self.positional_embedding, mean=0.0, std=0.02)
            logging.info(f"[TimmObsEncoder] ViT will aggregate with {self.vision_aggregation}.")
            
            assert self.vision_aggregation in ["all_tokens", "transformer", "cls"], \
                f"Unsupported vision_aggregation for ViT: {self.vision_aggregation}"

            if self.vision_aggregation == "transformer":
                # Init the transformer encoder layer for feature pre-fusion
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=output_shape[-1],
                    nhead=8,
                    dim_feedforward=2048,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                    dropout=0.1,
                )
                self.fusion_transformer = nn.TransformerEncoder(
                    encoder_layer=encoder_layer,
                    num_layers=8,
                    norm=nn.LayerNorm(output_shape[-1]),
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
            elif self.vision_aggregation == "spatial_softmax":
                print(f"Using spatial softmax for {model_name}, will be initialized later.")
                self.spatial_softmax = None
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


        # ============Save attributes============
        self.obs_shape_meta = obs_shape_meta

        self.embed_states = lowdim_embed_dims is not None

        
        if feature_projection:
            self.key_projection_map = key_projection_map
            self.n_emb = n_emb

        # self.rgb_keys = rgb_keys
        # self.low_dim_keys = low_dim_keys

        self._output_shape = None

        if frozen:
            logging.info("Pretrained part of the observation encoder is frozen.")
            for name, p in self.named_parameters():
                if p.requires_grad:
                    logging.info(f"Obs encoder trainable parameter: {name}")
        # logging.info(f"timm obs encoder total parameters: {sum(p.numel() for p in self.parameters())}")

    def get_optim_groups(self):
        """
        Get the optimizer groups for the observation encoder.
        """
        return self.parameters()

    def aggregate_feature(self, feature, image_index=None):
        """
        Input:  (B*To, n_tokens, feature_dim) from ViT
                (B*To, C, H, W) from ResNet

        Output: (B*To, n or 1, feature_dim)
        """
        # ===========ViT token selection============
        if self.model_name.startswith("vit"):
            # vit uses the CLS token
            if self.vision_aggregation == "cls":
                feature = feature[:, [0], :] 
                # if self.positional_embedding is not None:
                if self.positional_embedding is not None:
                    feature = feature + self.positional_embedding[[image_index]].unsqueeze(0) # (B*T,1,n_emb)
                return feature
            # or use all tokens
            elif self.vision_aggregation == "all_tokens":
                # if self.positional_embedding is not None:
                if self.positional_embedding is not None:
                    feature = feature + self.positional_embedding[[image_index]].unsqueeze(0)  # (B*T, num_vit_tokens, n_emb)
                return feature
            elif self.vision_aggregation == "transformer":
                # TODO: Implement the transformer aggregation here.
                # print(f"feature shape: (B*T, num_tokens, feature_dim)")
                if self.positional_embedding is not None:
                    feature = feature + self.positional_embedding[[image_index]].unsqueeze(0)
                return feature  # (B*To, n_tokens, feature_dim)
            else:
                raise NotImplementedError(
                    f"Unsupported vision_aggregation for ViT: {self.vision_aggregation}"
                )

        # ===========resnet ============
        # Input: (B*T, Channel, feature_map[0], feature_map[1])
        assert len(feature.shape) == 4
        if self.vision_aggregation == "attention_pool_2d":
            return self.attention_pool_2d(feature).unsqueeze(1)  # (B*T, 1, n_emb)
        elif self.vision_aggregation == "spatial_softmax":
            return self.spatial_softmax(feature).unsqueeze(1)  # (B*T, 1, n_emb)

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
        # batch_size = next(iter(obs_dict.values())).shape[0]

        # process rgb input
        for i, key in enumerate(self.rgb_keys):
            img = obs_dict[key]
            B, To = img.shape[:2]
            # assert B == batch_size
            # assert img.shape[2:] == self.key_shape_map[key]
            img = img.reshape(B * To, *img.shape[2:])  # (B*To, C, H, W)
            # img = self.key_transform_map[key](img)
            raw_feature = self.key_model_map[key](img)  # Pass thru encoder
            feature = self.aggregate_feature(raw_feature, i)  # (B*To, 1, feature_dim)
            # assert (
            #     len(feature.shape) == 3 and feature.shape[0] == B * To
            # )  # ideally (B*To, n_tokens, feature_dim)
            # ===========Handle feature projection============
            if self.feature_projection and key in self.key_projection_map:
                # This is for transformer-based models that requires projection to n_emb
                feature = self.key_projection_map[key](
                    feature
                )  # (B*To, n_tokens, n_emb)
                # TODO: comment out this sanity check
                # assert feature.shape[-1] == self.n_emb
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
        if not self.encode_image_only:
            for key in self.low_dim_keys:
                data = obs_dict[key]  # (B, To, D)
                B, To = data.shape[:2]
                # assert B == batch_size
                # assert data.shape[2:] == self.key_shape_map[key]
                if self.embed_states:
                    data = self.key_model_map[key](data)
                # ===========Handle feature projection============
                if self.feature_projection and key in self.key_projection_map:
                    data = self.key_projection_map[key](data)  # (B, To, n_emb)
                    # assert data.shape[-1] == self.n_emb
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
        
        if self.vision_aggregation == "transformer":
            result = self.fusion_transformer.forward(result)

        return result

    def get_feature_dim(self, obs_shape_meta, n_obs_steps, dtype=None, device=None):
        with torch.no_grad():
            example_obs_dict = dict()
            # obs_shape_meta = self.obs_shape_meta
            for key, attr in obs_shape_meta.items():
                shape = tuple(attr["shape"])
                this_obs = torch.zeros(
                    (1, n_obs_steps) + shape,
                    dtype=dtype,
                    device=device,
                )
                # print(key, this_obs.shape)
                example_obs_dict[key] = this_obs
            example_output = self.forward(example_obs_dict)
        return example_output.shape

    @property
    def feature_dim(self):
        if self._output_shape is None:
            example_output = self.get_feature_dim(self.obs_shape_meta, self.n_obs_steps, self.dtype, self.device)
            self._output_shape = example_output
        logging.info(f"TimmObsEncoder output shape: {self._output_shape}")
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

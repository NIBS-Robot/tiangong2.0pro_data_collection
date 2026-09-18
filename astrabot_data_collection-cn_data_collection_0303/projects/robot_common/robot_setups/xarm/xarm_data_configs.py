"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-20 13:58:09
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-11 03:54:04
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/xarm_data_configs.py
Description:

"""

import numpy as np
from robot_common.constants import (
    ACTION,
    OBS_STATE_PREFIX,
    OBS_IMAGE_PREFIX,
    OBS_STATE_POSE,
    OBS_STATE_JOINT,
    OBS_STATE_GRIPPER,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
    PROMPT_PREFIX,
)
from robot_common.data_transform import (
    # Outer Wrappers
    DataTransform,
    # DictMatchedTransform,
    DictSharedTransform,
    ActionConversionTransform,
    PoseConversionTransform,
    DataTransformConfig,
    RepackDictTransform,
    SplitDictTransform,
    ImagePaddingResize,
    ImageRandomRotation,
    ImageRandomCrop,
    CompositeDataTransform,
    MapDictTransform,
    AddFieldsTransform,
    EEFActionOutputTransform,
    ClipValueTransform,
    RandomMaskingTransform,
    ToRelativePoseTransform,
    
)
from dataclasses import dataclass, field
from robot_common.data_types import PoseControlRepr, RotationRepr


# @DataTransformConfig.register_subclass("xarm")
# @dataclass
# class XarmDataCfg(DataTransformConfig):
#     # 1. Conversion of the two rotation repr from raw sensor data.
#     sensor_preprocessor: DataTransform = field(
#         default_factory=lambda: DictMatchedTransform(
#             transform_fn={
#                 # TODO(Refactor): how to avoid hard-coding the keys? need a factory.
#                 OBS_STATE_POSE: [
#                     PoseConversionTransform(
#                         from_repr=RotationRepr.EULER,
#                         to_repr=RotationRepr.ROTATION_6D,
#                         from_kwargs={
#                             "seq": "ZYX",
#                             "degrees": False,
#                             "euler_in_rpy": True,
#                         },
#                     )
#                 ],
#                 ACTION: [
#                     ActionConversionTransform(
#                         from_repr=PoseControlRepr.EULER,
#                         to_repr=PoseControlRepr.ROTATION_6D,
#                         from_kwargs={
#                             "seq": "ZYX",
#                             "degrees": False,
#                             "euler_in_rpy": True,
#                         },
#                     )
#                 ],
#             }
#         )
#     )
#     # 2. Post-dataset / -sensor data processing.
#     # This transform will be called at the end of the __getitem__ of the dataset.
#     # - May apply to data coming out of Lerobot dataset - dictionary of tensors
#     #   - Image padding and resizing.
#     #   - (Not using here but reserved api) Action relativity conversion can be done here.
#     dataset_postprocessor: DataTransform = field(
#         default_factory=lambda: DictSharedTransform(
#             transform_fn={
#                 # Image padding and resizing.
#                 # Use Padding to resize the image to the target shape.
#                 (f"{OBS_IMAGE_PREFIX}_gopro", f"{OBS_IMAGE_PREFIX}_d455"): [
#                     ImagePaddingResize(
#                         target_shape=(224, 224), pad_value=0, pad_mode="bottom"
#                     )
#                 ],
#             }
#         )
#     )
#     # dataset_postprocessor: DataTransform = field(
#     #     default_factory=lambda: DictSharedTransform(transform_fn={
#     #         # Image padding and resizing.
#     #         # Use Padding to resize the image to the target shape.
#     #         (f"{OBS_IMAGE_PREFIX}_gopro",
#     #         f"{OBS_IMAGE_PREFIX}_d455"): ImageRandomCrop(
#     #             output_shape=(224, 224),
#     #             crop_ratio=0.9
#     #         )}
#     #     )
#     # )

#     # # Repack data for the model.
#     # This is for pi0, where the states are concatenated into one vector.
#     model_preprocessor: DataTransform = field(
#         default_factory=lambda: RepackDictTransform(
#             pattern={
#                 OBS_STATE_PREFIX: (
#                     OBS_STATE_POSE,
#                     OBS_STATE_JOINT,
#                     OBS_STATE_GRIPPER,
#                     -1,
#                 ),
#             }
#         )
#     )


# TODO: Experimental config should go to experimental folder.
@DataTransformConfig.register_subclass("xarm_table_top_dual_wrist_camera_single_xarm")
@dataclass
class XarmTableTopDualWristCameraSingleXarmDataCfg(DataTransformConfig):
    """
    Data transform config for single xArm with dual wrist cameras (top and bottom)
    and head cameras (ZED stereo + fisheye chest).
    """
    # 1. Conversion of the rotation repr from raw sensor data.
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}": [
                    PoseConversionTransform(
                        from_repr=RotationRepr.EULER,
                        to_repr=RotationRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
                f"{ACTION}_{RIGHT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
            }
        )
    )
    # 2. Post-dataset / -sensor data processing.
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image padding and resizing for all cameras.
                (
                    f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_top_wrist",
                    f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_bottom_wrist",
                    f"{OBS_IMAGE_PREFIX}_right_eye",
                    f"{OBS_IMAGE_PREFIX}_left_eye",
                    f"{OBS_IMAGE_PREFIX}_chest",
                ): [
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    )
                ],
            },
            tolerant_missing_keys=True,
        )
    )
    # Repack data for the model.
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                OBS_STATE_PREFIX: (
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
                    -1,
                ),
            }
        )
    )


@DataTransformConfig.register_subclass("xarm_dual")
@dataclass
class XarmDualDataCfg(DataTransformConfig):
    # Conversion of the two rotation repr from raw sensor data.
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # TODO(Refactor): how to avoid hard-coding the keys? need a factory.
                (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    PoseConversionTransform(
                        from_repr=RotationRepr.EULER,
                        to_repr=RotationRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
                (
                    f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"
                ): [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
            }
        )
    )
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image padding and resizing.
                # Use Padding to resize the image to the target shape.
                (
                    f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_right_eye",
                    # f"{OBS_IMAGE_PREFIX}_left_eye",
                    f"{OBS_IMAGE_PREFIX}_chest",
                ): [
                    # ImageFixedCrop(height_range=(0, 400), width_range=(0, 640)),
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    ),
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    ),
                ],
            },
            tolerant_missing_keys=True,
        )
    )
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                OBS_STATE_PREFIX: (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
                    -1,
                ),
                ACTION: ("action_left", "action_right", -1),
            }
        )
    )
    output_processor: DataTransform = field(
        default_factory=lambda: EEFActionOutputTransform(
            from_repr=PoseControlRepr.ROTATION_6D,
            to_repr=PoseControlRepr.EULER,
            to_kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
            split_pattern={
                ACTION: {
                    f"{ACTION}_{LEFT_SUFFIX}": (0, 10),
                    f"{ACTION}_{RIGHT_SUFFIX}": (10, 20),
                }
            },
        )
    )


@DataTransformConfig.register_subclass("xarm_dual_pi0_mask")
@dataclass
class XarmDualPI0TorchMaskDataCfg(XarmDualDataCfg):
    """Data transform aligned with openpi."""

    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image padding and resizing.
                # Use Padding to resize the image to the target shape.
                (f"{OBS_IMAGE_PREFIX}_right_eye",): [
                    ImagePaddingResize(
                        pad_square=True,
                        pad_value=0.0,
                        pad_mode="center",
                    ),
                    ImageRandomCrop(
                        output_shape=(224, 224),
                        crop_ratio=0.95,
                        crop_square=True,
                        random_crop=True,
                    ),
                    ImageRandomRotation(
                        degrees=(-5.0, 5.0),
                        interpolation="bilinear",
                        fill=0.0,
                    ),
                    ClipValueTransform(
                        min_value=0.0,
                        max_value=1.0,
                    ),
                ],
                (
                    f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                ): [
                    ImagePaddingResize(
                        target_shape=(224, 224),
                        pad_value=0.0,
                        pad_mode="center",
                    ),
                    ClipValueTransform(
                        min_value=0.0,
                        max_value=1.0,
                    ),
                ],
                (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    RandomMaskingTransform(
                        mask_prob=0.5,
                        mask_value=0.0,
                    ),
                ],
            },
            tolerant_missing_keys=True,
        )
    )


@DataTransformConfig.register_subclass("xarm_dual_pi0")
@dataclass
class XarmDualPI0TorchDataCfg(XarmDualDataCfg):
    """Data transform aligned with openpi."""

    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image padding and resizing.
                # Use Padding to resize the image to the target shape.
                (
                    f"{OBS_IMAGE_PREFIX}_right_eye",
                    f"{OBS_IMAGE_PREFIX}_chest",
                ): [
                    ImagePaddingResize(
                        pad_square=True,
                        pad_value=0.0,
                        pad_mode="center",
                    ),
                    ImageRandomCrop(
                        output_shape=(224, 224),
                        crop_ratio=0.95,
                        crop_square=True,
                        random_crop=True,
                    ),
                    ImageRandomRotation(
                        degrees=(-5.0, 5.0),
                        interpolation="bilinear",
                        fill=0.0,
                    ),
                    ClipValueTransform(
                        min_value=0.0,
                        max_value=1.0,
                    ),
                ],
                (
                    f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                ): [
                    # ImagePaddingResize(
                    #     target_shape=(224, 224),
                    #     pad_value=0.0,
                    #     pad_mode="center",
                    # ),
                    ImagePaddingResize(
                        pad_square=True,
                        pad_value=0.0,
                        pad_mode="center",
                    ),
                    ImageRandomCrop(
                        output_shape=(224, 224),
                        crop_ratio=0.95,
                        crop_square=True,
                        random_crop=True,
                    ),
                    ClipValueTransform(
                        min_value=0.0,
                        max_value=1.0,
                    ),
                ],
            },
            tolerant_missing_keys=True,
        )
    )


@DataTransformConfig.register_subclass("xarm_dual_pi0_moe")
@dataclass
class XarmDualPI0MoEDataCfg(XarmDualDataCfg):
    """Data transform aligned with openpi."""
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image padding and resizing.
                # Use Padding to resize the image to the target shape.
                (f"{OBS_IMAGE_PREFIX}_right_eye",): [
                    ImagePaddingResize(
                        pad_square=True,
                        pad_value=0.0,
                        pad_mode="center",
                    ),
                    ImageRandomCrop(
                        output_shape=(224, 224),
                        crop_ratio=0.95,
                        crop_square=True,
                        random_crop=True,
                    ),
                    ImageRandomRotation(
                        degrees=(-5.0, 5.0),
                        interpolation="bilinear",
                        fill=0.0,
                    ),
                    ClipValueTransform(
                        min_value=0.0,
                        max_value=1.0,
                    ),
                ],
                (
                    f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                ): [
                    ImagePaddingResize(
                        target_shape=(224, 224),
                        pad_value=0.0,
                        pad_mode="center",
                    ),
                    ClipValueTransform(
                        min_value=0.0,
                        max_value=1.0,
                    ),
                ],
            },
            tolerant_missing_keys=True,
        )
    )
    
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                OBS_STATE_PREFIX: (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
                    -1,
                ),
                # NOTE: Separated actions for each part of the robot.
                # ACTION: ("action_left", "action_right", -1),
            }
        )
    )
    output_processor: DataTransform = field(
        default_factory=lambda: EEFActionOutputTransform(
            # No need to split the action now.
            # split_pattern={
            #     ACTION: {
            #         f"{ACTION}_{LEFT_SUFFIX}": (0, 10),
            #         f"{ACTION}_{RIGHT_SUFFIX}": (10, 20),
            #     }
            # },
            from_repr=PoseControlRepr.ROTATION_6D,
            to_repr=PoseControlRepr.EULER,
            to_kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
        )
    )


@DataTransformConfig.register_subclass("xarm_dual_points4")
@dataclass
class XarmDualPoints4DataCfg(XarmDualDataCfg):
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image padding and resizing.
                # Use Padding to resize the image to the target shape.
                (
                    f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_right_eye",
                    f"{OBS_IMAGE_PREFIX}_left_eye",
                    f"{OBS_IMAGE_PREFIX}_chest",
                ): [
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    )
                ],
                (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.ROTATION_6D,
                        to_repr=PoseControlRepr.POINTS_4,
                        to_kwargs={
                            "tcp_offset": 150,
                            "gripper_width": 100,
                            "gripper_width_offset_scale": 0.3,
                        },
                    )
                ],
            },
            tolerant_missing_keys=True,
        )
    )

    output_processor: DataTransform = field(
        default_factory=lambda: EEFActionOutputTransform(
            split_pattern={
                ACTION: {
                    f"{ACTION}_{LEFT_SUFFIX}": (0, 12),
                    f"{ACTION}_{RIGHT_SUFFIX}": (12, 24),
                }
            },
            from_repr=PoseControlRepr.POINTS_4,
            from_kwargs={
                "tcp_offset": 150,
                "gripper_width": 100,
                "gripper_width_offset_scale": 0.3,
            },
            to_repr=PoseControlRepr.EULER,
            to_kwargs={
                "seq": "ZYX",
                "degrees": False,
                "euler_in_rpy": True,
            },
        )
    )


@DataTransformConfig.register_subclass("xarm_dual_points5")
@dataclass
class XarmDualPoints5DataCfg(XarmDualDataCfg):
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image padding and resizing.
                # Use Padding to resize the image to the target shape.
                (
                    f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_right_eye",
                    f"{OBS_IMAGE_PREFIX}_left_eye",
                    f"{OBS_IMAGE_PREFIX}_chest",
                ): [
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    )
                ],
                (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.ROTATION_6D,
                        to_repr=PoseControlRepr.POINTS_5,
                        to_kwargs={
                            "tcp_offset": 150,
                            "gripper_width": 100,
                            "gripper_width_offset_scale": 0.3,
                        },
                    )
                ],
            },
            tolerant_missing_keys=True,
        )
    )

    output_processor: DataTransform = field(
        default_factory=lambda: EEFActionOutputTransform(
            split_pattern={
                ACTION: {
                    f"{ACTION}_{LEFT_SUFFIX}": (0, 15),
                    f"{ACTION}_{RIGHT_SUFFIX}": (15, 30),
                }
            },
            from_repr=PoseControlRepr.POINTS_5,
            from_kwargs={
                "tcp_offset": 150,
                "gripper_width": 100,
                "gripper_width_offset_scale": 0.3,
            },
            to_repr=PoseControlRepr.EULER,
            to_kwargs={
                "seq": "ZYX",
                "degrees": False,
                "euler_in_rpy": True,
            },
        )
    )


# @DataTransformConfig.register_subclass("xarm_dual_gr00t")
# @dataclass
# class XarmDualGR00TDataCfg(DataTransformConfig):
#     # Conversion of the two rotation repr from raw sensor data.
#     sensor_preprocessor: DataTransform = field(
#         default_factory=lambda: DictSharedTransform(
#             transform_fn={
#                 # TODO(Refactor): how to avoid hard-coding the keys? need a factory.
#                 (
#                     f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
#                     f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
#                 ): [
#                     PoseConversionTransform(
#                         from_repr=RotationRepr.EULER,
#                         to_repr=RotationRepr.ROTATION_6D,
#                         kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
#                     )
#                 ],
#                 (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
#                     ActionConversionTransform(
#                         from_repr=PoseControlRepr.EULER,
#                         to_repr=PoseControlRepr.ROTATION_6D,
#                         kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
#                     )
#                 ],
#             }
#         )
#     )

#     # Data augmentation for images coming out of LeRobot Dataset.
#     # Provides a list of transforms to be applied to the images.
#     dataset_postprocessor: DataTransform = field(
#         default_factory=lambda: CompositeDataTransform(
#             transforms=[
#                 DictSharedTransform(
#                     transform_fn={
#                         # Image padding and resizing.
#                         # Use Padding to resize the image to the target shape.
#                         (
#                             f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
#                             f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
#                             f"{OBS_IMAGE_PREFIX}_head",
#                         ): [
#                             ImageRandomCrop(
#                                 output_shape=(224, 224),
#                                 crop_ratio=0.9,
#                                 crop_square=True,
#                             )
#                         ]
#                     }
#                 ),
#                 # This VLMPreprocessingTransform is very slow, so it's important
#                 # to put it here to take advantage of the data loader worker pool.
#                 GR00TVLMPreprocessingTransform(
#                     embodiment_tag="xarm_dual",
#                     video_concat_order=[
#                         f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
#                         f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
#                         f"{OBS_IMAGE_PREFIX}_head",
#                     ],
#                 ),
#             ],
#         )
#     )

#     # Repack data for the model.
#     model_preprocessor: DataTransform = field(
#         default_factory=lambda: RepackDictTransform(
#             pattern={
#                 OBS_STATE_PREFIX: (
#                     f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
#                     f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}",
#                     f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
#                     f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
#                     f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}",
#                     f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
#                     -1,
#                 ),
#                 ACTION: ("action_left", "action_right", -1),
#             }
#         )
#     )

#     # Speccify how to split the composite action into
#     # actions for different parts of the robot.
#     output_processor: DataTransform = field(
#         default_factory=lambda: SplitDictTransform(
#             pattern={
#                 ACTION: {
#                     f"{ACTION}_{LEFT_SUFFIX}": "0:10",
#                     f"{ACTION}_{RIGHT_SUFFIX}": "10:20",
#                 }
#             }
#         )
#     )


@DataTransformConfig.register_subclass("xarm_dual_pi0jax")
@dataclass
class XarmDualPI0DataCfg(DataTransformConfig):
    # Conversion of the two rotation repr from raw sensor data
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    PoseConversionTransform(
                        from_repr=RotationRepr.EULER,
                        to_repr=RotationRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
                (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
            }
        )
    )

    # Data augmentation for images and PI0 preprocessing
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: CompositeDataTransform(
            transforms=[
                DictSharedTransform(
                    transform_fn={
                        (
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}",
                            f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                            f"{OBS_IMAGE_PREFIX}_{'chest'}",
                            f"{OBS_IMAGE_PREFIX}_left_eye",
                        ): [
                            ImageRandomCrop(
                                output_shape=(224, 224),
                                crop_ratio=0.9,
                                crop_square=True,
                            )
                        ]
                    }
                ),
                # add image_mask
                AddFieldsTransform(
                    fields={
                        "image_mask": {
                            "base_0_rgb": np.True_,
                            "left_wrist_0_rgb": np.True_,
                            "right_wrist_0_rgb": np.True_,
                            "chest_0_rgb": np.True_,
                            "left_eye_0_rgb": np.True_,
                        },
                        # Note: tokenized_prompt and tokenized_prompt_mask will be created by tokenizer
                        # with the correct size based on the model's max_token_len
                    }
                ),
            ],
        )
    )

    # Repack data for the model
    model_preprocessor: DataTransform = field(
        default_factory=lambda: MapDictTransform(
            pattern={
                "image": {
                    "base_0_rgb": f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}",
                    "left_wrist_0_rgb": f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                    "right_wrist_0_rgb": f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                    "chest_0_rgb": f"{OBS_IMAGE_PREFIX}_{'chest'}",
                    "left_eye_0_rgb": f"{OBS_IMAGE_PREFIX}_left_eye",
                },
                "image_mask": "image_mask",
                "state": (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
                ),
                PROMPT_PREFIX: PROMPT_PREFIX,
                "actions": ("action_left", "action_right"),
            }
        )
    )

    # Split the composite action into actions for different parts of the robot
    output_processor: DataTransform = field(
        default_factory=lambda: SplitDictTransform(
            pattern={
                ACTION: {
                    f"{ACTION}_{LEFT_SUFFIX}": "0:10",
                    f"{ACTION}_{RIGHT_SUFFIX}": "10:20",
                }
            }
        )
    )


@DataTransformConfig.register_subclass("xarm_mobile_dual")
@dataclass
class XarmMobileDualDataCfg(DataTransformConfig):
    # Conversion of the two rotation repr from raw sensor data.
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # TODO(Refactor): how to avoid hard-coding the keys? need a factory.
                (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    PoseConversionTransform(
                        from_repr=RotationRepr.EULER,
                        to_repr=RotationRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
                (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
            }
        )
    )

    # Data augmentation for images coming out of LeRobot Dataset.
    # Provides a list of transforms to be applied to the images.
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: CompositeDataTransform(
            transforms=[
                DictSharedTransform(
                    transform_fn={
                        # Image padding and resizing.
                        # Use Padding to resize the image to the target shape.
                        (
                            f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}",
                            f"{OBS_IMAGE_PREFIX}_{'chest'}",
                        ): [
                            ImageRandomCrop(
                                output_shape=(224, 224),
                                crop_ratio=0.9,
                                crop_square=True,
                            )
                        ]
                    }
                )
            ]
        )
    )

    # Repack data for the model.
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                OBS_STATE_PREFIX: (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
                    -1,
                ),
                ACTION: ("action_left", "action_right", -1),
            }
        )
    )

    # Speccify how to split the composite action into
    # actions for different parts of the robot.
    output_processor: DataTransform = field(
        default_factory=lambda: SplitDictTransform(
            pattern={
                ACTION: {
                    f"{ACTION}_{LEFT_SUFFIX}": "0:10",
                    f"{ACTION}_{RIGHT_SUFFIX}": "10:20",
                }
            }
        )
    )


@DataTransformConfig.register_subclass("xarm_mobile_dual_mask")
@dataclass
class XarmMobileDualMaskDataCfg(DataTransformConfig):
    # Conversion of the two rotation repr from raw sensor data.
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # TODO(Refactor): how to avoid hard-coding the keys? need a factory.
                (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    PoseConversionTransform(
                        from_repr=RotationRepr.EULER,
                        to_repr=RotationRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
                (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
            }
        )
    )

    # Data augmentation for images coming out of LeRobot Dataset.
    # Provides a list of transforms to be applied to the images.
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: CompositeDataTransform(
            transforms=[
                DictSharedTransform(
                    transform_fn={
                        # Image padding and resizing.
                        # Use Padding to resize the image to the target shape.
                        (
                            f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}",
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye_masks'}",
                            f"{OBS_IMAGE_PREFIX}_{'chest'}",
                        ): [
                            ImageRandomCrop(
                                output_shape=(224, 224),
                                crop_ratio=0.9,
                                crop_square=True,
                            )
                        ]
                    }
                )
            ]
        )
    )

    # Repack data for the model.
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                OBS_STATE_PREFIX: (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
                    -1,
                ),
                ACTION: ("action_left", "action_right", -1),
            }
        )
    )

    # Speccify how to split the composite action into
    # actions for different parts of the robot.
    output_processor: DataTransform = field(
        default_factory=lambda: SplitDictTransform(
            pattern={
                ACTION: {
                    f"{ACTION}_{LEFT_SUFFIX}": "0:10",
                    f"{ACTION}_{RIGHT_SUFFIX}": "10:20",
                }
            }
        )
    )


@DataTransformConfig.register_subclass("xarm_mobile_dual_pi0")
@dataclass
class XarmMobileDualPI0DataCfg(DataTransformConfig):
    # Conversion of the two rotation repr from raw sensor data.
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # TODO(Refactor): how to avoid hard-coding the keys? need a factory.
                (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    PoseConversionTransform(
                        from_repr=RotationRepr.EULER,
                        to_repr=RotationRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
                (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
            }
        )
    )

    # Data augmentation for images coming out of LeRobot Dataset.
    # Provides a list of transforms to be applied to the images.
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: CompositeDataTransform(
            transforms=[
                DictSharedTransform(
                    transform_fn={
                        # Image padding and resizing.
                        # Use Padding to resize the image to the target shape.
                        (
                            f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}",
                            f"{OBS_IMAGE_PREFIX}_{'chest'}",
                        ): [
                            ImagePaddingResize(
                                target_shape=(224, 224),
                                pad_value=0,
                                pad_mode="bottom",
                            )
                        ]
                    }
                )
            ]
        )
    )

    # Repack data for the model.
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                OBS_STATE_PREFIX: (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
                    -1,
                ),
                ACTION: ("action_left", "action_right", -1),
            }
        )
    )

    # Speccify how to split the composite action into
    # actions for different parts of the robot.
    output_processor: DataTransform = field(
        default_factory=lambda: SplitDictTransform(
            pattern={
                ACTION: {
                    f"{ACTION}_{LEFT_SUFFIX}": "0:10",
                    f"{ACTION}_{RIGHT_SUFFIX}": "10:20",
                }
            }
        )
    )


# @DataTransformConfig.register_subclass("xarm_mobile_dual_gr00t")
# @dataclass
# class XarmMobileDualGR00TDataCfg(DataTransformConfig):
#     # Conversion of the two rotation repr from raw sensor data.
#     sensor_preprocessor: DataTransform = field(
#         default_factory=lambda: DictSharedTransform(
#             transform_fn={
#                 # TODO(Refactor): how to avoid hard-coding the keys? need a factory.
#                 (
#                     f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
#                     f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
#                 ): [
#                     PoseConversionTransform(
#                         from_repr=RotationRepr.EULER,
#                         to_repr=RotationRepr.ROTATION_6D,
#                         kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
#                     )
#                 ],
#                 (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
#                     ActionConversionTransform(
#                         from_repr=PoseControlRepr.EULER,
#                         to_repr=PoseControlRepr.ROTATION_6D,
#                         kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
#                     )
#                 ],
#             }
#         )
#     )

#     # Data augmentation for images coming out of LeRobot Dataset.
#     # Provides a list of transforms to be applied to the images.
#     dataset_postprocessor: DataTransform = field(
#         default_factory=lambda: CompositeDataTransform(
#             transforms=[
#                 DictSharedTransform(
#                     transform_fn={
#                         # Image padding and resizing.
#                         # Use Padding to resize the image to the target shape.
#                         (
#                             f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
#                             f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
#                             f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}",
#                             f"{OBS_IMAGE_PREFIX}_{'chest'}",
#                         ): [
#                             ImageRandomCrop(
#                                 output_shape=(224, 224),
#                                 crop_ratio=0.9,
#                                 crop_square=True,
#                             )
#                         ]
#                     }
#                 ),
#                 # This VLMPreprocessingTransform is very slow, so it's important
#                 # to put it here to take advantage of the data loader worker pool.
#                 GR00TVLMPreprocessingTransform(
#                     embodiment_tag="xarm_dual",
#                     video_concat_order=[
#                         f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
#                         f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
#                         f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}",
#                         f"{OBS_IMAGE_PREFIX}_{'chest'}",
#                     ],
#                 ),
#             ],
#         )
#     )

#     # Repack data for the model.
#     model_preprocessor: DataTransform = field(
#         default_factory=lambda: RepackDictTransform(
#             pattern={
#                 OBS_STATE_PREFIX: (
#                     f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
#                     f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}",
#                     f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
#                     f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
#                     f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}",
#                     f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
#                     -1,
#                 ),
#                 ACTION: ("action_left", "action_right", -1),
#             }
#         )
#     )

#     # Speccify how to split the composite action into
#     # actions for different parts of the robot.
#     output_processor: DataTransform = field(
#         default_factory=lambda: SplitDictTransform(
#             pattern={
#                 ACTION: {
#                     f"{ACTION}_{LEFT_SUFFIX}": "0:10",
#                     f"{ACTION}_{RIGHT_SUFFIX}": "10:20",
#                 }
#             }
#         )
#     )


@DataTransformConfig.register_subclass("xarm_mobile_dual_pi0_jax")
@dataclass
class XarmMobileDualPI0JaxDataCfg(DataTransformConfig):
    # Conversion of the two rotation repr from raw sensor data.
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # TODO(Refactor): how to avoid hard-coding the keys? need a factory.
                (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    PoseConversionTransform(
                        from_repr=RotationRepr.EULER,
                        to_repr=RotationRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
                (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
            }
        )
    )

    # Data augmentation for images coming out of LeRobot Dataset.
    # Provides a list of transforms to be applied to the images.
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: CompositeDataTransform(
            transforms=[
                DictSharedTransform(
                    transform_fn={
                        # Image padding and resizing.
                        # Use Padding to resize the image to the target shape.
                        (
                            # f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}",
                            f"{OBS_IMAGE_PREFIX}_{'chest'}",
                        ): [
                            ImageRandomCrop(
                                output_shape=(224, 224),
                                crop_ratio=0.9,
                                crop_square=True,
                            )
                        ]
                    }
                ),
                # add image_mask which is required by pi0-jax
                AddFieldsTransform(
                    fields={
                        "image_mask": {
                            "base_0_rgb": np.True_,
                            "left_wrist_0_rgb": np.True_,
                            "right_wrist_0_rgb": np.True_,
                            # "chest_0_rgb": np.True_,
                        },
                        # Note: tokenized_prompt and tokenized_prompt_mask will be created by tokenizer
                        # with the correct size based on the model's max_token_len
                    }
                ),
            ]
        )
    )

    # Repack data for the model.
    model_preprocessor: DataTransform = field(
        # repack the data for the model.
        default_factory=lambda: MapDictTransform(
            pattern={
                "image": {
                    "base_0_rgb": f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_{'eye'}",
                    "left_wrist_0_rgb": f"{OBS_IMAGE_PREFIX}_{'chest'}",
                    "right_wrist_0_rgb": f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                    # "chest_0_rgb": f"{OBS_IMAGE_PREFIX}_{'chest'}",
                },
                "image_mask": "image_mask",
                "state": (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
                ),
                PROMPT_PREFIX: PROMPT_PREFIX,
                "actions": ("action_left", "action_right"),
            }
        )
    )

    # Speccify how to split the composite action into
    # actions for different parts of the robot.
    output_processor: DataTransform = field(
        default_factory=lambda: SplitDictTransform(
            pattern={
                ACTION: {
                    f"{ACTION}_{LEFT_SUFFIX}": "0:10",
                    f"{ACTION}_{RIGHT_SUFFIX}": "10:20",
                }
            }
        )
    )


# @DataTransformConfig.register_subclass("xarm_dual_joint")
# @dataclass
# class XarmDualJointDataCfg(DataTransformConfig):
#     # Conversion of the two rotation repr from raw sensor data.
#     sensor_preprocessor: DataTransform = field(
#         default_factory=lambda: DictSharedTransform(
#             transform_fn={
#                 # TODO(Refactor): how to avoid hard-coding the keys? need a factory.
#                 (
#                     f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
#                     f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
#                 ): [
#                     PoseConversionTransform(
#                         from_repr=RotationRepr.EULER,
#                         to_repr=RotationRepr.ROTATION_6D,
#                         kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
#                     )
#                 ],
#                 (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
#                     ActionConversionTransform(
#                         from_repr=PoseControlRepr.EULER,
#                         to_repr=PoseControlRepr.ROTATION_6D,
#                         kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
#                     )
#                 ],
#             }
#         )
#     )

#     # Data augmentation for images coming out of LeRobot Dataset.
#     # Provides a list of transforms to be applied to the images.
#     dataset_postprocessor: DataTransform = field(
#         default_factory=lambda: DictSharedTransform(
#             transform_fn={
#                 # Image padding and resizing.
#                 # Use Padding to resize the image to the target shape.
#                 (
#                     f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
#                     f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
#                     f"{OBS_IMAGE_PREFIX}_head",
#                 ): [ImageRandomCrop(output_shape=(224, 224), crop_ratio=0.9)]
#             }
#         )
#     )

#     # Repack data for the model.
#     model_preprocessor: DataTransform = field(
#         default_factory=lambda: RepackDictTransform(
#             pattern={
#                 ACTION: ("action_left", "action_right", -1),
#             }
#         )
#     )

#     # Speccify how to split the composite action into
#     # actions for different parts of the robot.
#     output_processor: DataTransform = field(
#         default_factory=lambda: SplitDictTransform(
#             pattern={
#                 ACTION: {
#                     f"{ACTION}_{LEFT_SUFFIX}": "0:10",
#                     f"{ACTION}_{RIGHT_SUFFIX}": "10:20",
#                 }
#             }
#         )
#     )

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
from robot_common.robot_setups.xarm.xarm_data_configs import XarmDualDataCfg
from robot_common.data_transform import (
    # Outer Wrappers
    DataTransform,
    DictMatchedTransform,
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


@DataTransformConfig.register_subclass("xarm_dual_mutual_rel_pose")
@dataclass
class XarmDualMutualRelativePoseDataCfg(DataTransformConfig):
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
                    f"{ACTION}_{LEFT_SUFFIX}",
                    f"{ACTION}_{RIGHT_SUFFIX}"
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
                    f"{OBS_IMAGE_PREFIX}_left_eye",
                    f"{OBS_IMAGE_PREFIX}_right_eye",
                    # # f"{OBS_IMAGE_PREFIX}_left_eye",
                    # f"{OBS_IMAGE_PREFIX}_chest",
                ): [
                    # Pad to squre image
                    ImagePaddingResize(
                        pad_square=True,
                        pad_value=0.0,
                        pad_mode="center",
                    ),
                    # Random crop and resize to 224x224
                    ImageRandomCrop(
                        output_shape=(224, 224),
                        crop_ratio=0.9,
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
                    # Pad to squre image
                    ImagePaddingResize(
                        pad_square=True,
                        pad_value=0.0,
                        pad_mode="center",
                    ),
                    # Random crop and resize to 224x224
                    ImageRandomCrop(
                        output_shape=(224, 224),
                        crop_ratio=0.9,
                        crop_square=True,
                        random_crop=True,
                    ),
                    ClipValueTransform(
                        min_value=0.0,
                        max_value=1.0,
                    ),
                ],
                (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                ): [
                    ToRelativePoseTransform(
                        from_repr=RotationRepr.ROTATION_6D,
                        pose=f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                        parent_pose=f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                        stepwise_relative=True,
                    )
                ],
                (
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    ToRelativePoseTransform(
                        from_repr=RotationRepr.ROTATION_6D,
                        pose=f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                        parent_pose=f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                        stepwise_relative=True,
                    )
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
                    f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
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


@DataTransformConfig.register_subclass("xarm_dual_umi_head")
@dataclass
class XarmDualUmiHeadDataCfg(DataTransformConfig):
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
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image padding and resizing.
                # Use Padding to resize the image to the target shape.
                (
                    f"{OBS_IMAGE_PREFIX}_left_eye",
                    f"{OBS_IMAGE_PREFIX}_right_eye",
                    # # f"{OBS_IMAGE_PREFIX}_left_eye",
                    # f"{OBS_IMAGE_PREFIX}_chest",
                ): [
                    # Pad to squre image
                    ImagePaddingResize(
                        pad_square=True,
                        pad_value=0.0,
                        pad_mode="center",
                    ),
                    # Random crop and resize to 224x224
                    ImageRandomCrop(
                        output_shape=(224, 224),
                        crop_ratio=0.9,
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
                    # Pad to squre image
                    ImagePaddingResize(
                        pad_square=True,
                        pad_value=0.0,
                        pad_mode="center",
                    ),
                    # Random crop and resize to 224x224
                    ImageRandomCrop(
                        output_shape=(224, 224),
                        crop_ratio=0.9,
                        crop_square=True,
                        random_crop=True,
                    ),
                    ClipValueTransform(
                        min_value=0.0,
                        max_value=1.0,
                    ),
                ],
                # (
                #     f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                # ): [
                #     ToRelativePoseTransform(
                #         from_repr=RotationRepr.ROTATION_6D,
                #         pose=f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                #         parent_pose=f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                #         stepwise_relative=True,
                #     )
                # ],
                # (
                #     f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                # ): [
                #     ToRelativePoseTransform(
                #         from_repr=RotationRepr.ROTATION_6D,
                #         pose=f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                #         parent_pose=f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                #         stepwise_relative=True,
                #     )
                # ],
            },
            tolerant_missing_keys=True,
        )
    )
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                OBS_STATE_PREFIX: (
                    # f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
                    # f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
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


@DataTransformConfig.register_subclass("xarm_dual_pi0_mutual_rel_pose")
@dataclass
class XarmDualPI0TorchMutualRelPoseDataCfg(XarmDualDataCfg):
    """Data transform aligned with openpi, with mutual relative pose."""
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image padding and resizing.
                # Use Padding to resize the image to the target shape.
                (
                    f"{OBS_IMAGE_PREFIX}_right_eye",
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
                ): [
                    ToRelativePoseTransform(
                        from_repr=RotationRepr.ROTATION_6D,
                        pose=f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                        parent_pose=f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                        stepwise_relative=True,
                    )
                ],
                (
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    ToRelativePoseTransform(
                        from_repr=RotationRepr.ROTATION_6D,
                        pose=f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                        parent_pose=f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                        stepwise_relative=True,
                    )
                ],
            },
            tolerant_missing_keys=True,
        )
    )
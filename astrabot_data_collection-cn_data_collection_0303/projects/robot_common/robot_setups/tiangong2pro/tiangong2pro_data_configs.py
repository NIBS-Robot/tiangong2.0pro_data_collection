"""
Tiangong 2 Pro (天工2.0 Pro) data transform configs.

Same conventions as the Astrabot arm config, minus chassis and any image transform:
- the control node already emits rotation_6d for ee poses, so no sensor preprocessor,
- the head camera is stored as recorded, so no image crop postprocessor,
- model preprocessor concatenates the arm/head states and the two arm actions.
"""

from dataclasses import dataclass, field
from robot_common.data_transform_fn import (
    DataTransform,
    DataTransformConfig,
    RepackDictTransform,
)
from robot_common.constants import (
    ACTION,
    OBS_STATE_PREFIX,
    OBS_STATE_POSE,
    OBS_STATE_JOINT,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
    HEAD_SUFFIX,
)


@DataTransformConfig.register_subclass("tiangong2pro")
@dataclass
class Tiangong2ProDataCfg(DataTransformConfig):
    """
    Data transform config for Tiangong 2 Pro arms-only observations.
    """

    # No sensor preprocessor: the control node emits rotation_6d directly.

    # No dataset postprocessor: there are no image features to crop.

    # Repack data for the model.
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                # Concatenate all the states into a single observation_states
                OBS_STATE_PREFIX: (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_PREFIX}_gripper_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_PREFIX}_gripper_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{HEAD_SUFFIX}",
                    -1,  # Concatenate along the last dimension.
                ),
                # Concatenate all the actions into a single action.
                ACTION: (
                    f"{ACTION}_{LEFT_SUFFIX}",
                    f"{ACTION}_{RIGHT_SUFFIX}",
                    -1,  # Concatenate along the last dimension.
                ),
            }
        )
    )

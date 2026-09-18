"""
Franka DROID data transformation configuration.
Simple pass-through transforms for DROID dataset.
"""

from dataclasses import dataclass, field
from robot_common.data_transform import (
    DataTransform,
    DataTransformConfig,
    EmptyDataTransform,
)


@DataTransformConfig.register_subclass("franka_droid")
@dataclass
class FrankaDroidDataCfg(DataTransformConfig):
    """
    Data transform config for DROID dataset.
    Uses empty transforms since DROID data is already preprocessed.
    """

    # Sensor preprocessor: pass-through (DROID data is already in correct format)
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: EmptyDataTransform()
    )

    # Post-dataset processing: pass-through
    post_dataset_transform: DataTransform = field(
        default_factory=lambda: EmptyDataTransform()
    )

"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-11 16:29:16
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-02 17:02:00
FilePath: /rndcode/projects/robot_common/data_transform/data_transform_fn.py
Description:
1.  Unified data transform interface for all kinds of data.
2.  All the transforms should be frozen dataclasses that can be serialized;
    Can also be called as functions.
"""

import draccus
from dataclasses import dataclass, field
from robot_common.data_transform.base_transforms import (
    DataTransform,
    EmptyDataTransform,
)

# # TODO: Add all these to the __init__.py file, but for backward compatibility, we keep them here.
# from robot_common.data_transform.base_transforms import *
# from robot_common.data_transform.array_transforms import *
# from robot_common.data_transform.image_transforms import *
# from robot_common.data_transform.robot_transforms import *


@dataclass
class DataTransformConfig(draccus.ChoiceRegistry):
    """
    This is the data processing pipeline that defines the data processing
    for a specific robot-task, that will be shared by training and deployment.
    Defaults to empty transform.

    All the transforms are applied to dictionary.

    Ideally:
    - training pipeline will use the (dataset_postprocessor + model_preprocessor)
    - deployment pipeline will use the (sensor_preprocessor + model_preprocessor) + output_processor
    - record pipeline will use the (sensor_preprocessor)
    """

    # 1. Sensor Preprocessor
    # Process the raw sensor data, including:
    #   - Rotation Repr conversion, if applicable.
    sensor_preprocessor: DataTransform | None = field(default_factory=EmptyDataTransform)
    # 2. Dataset Postprocessor
    # Process the data coming out of LeRobot Dataset.
    # Should not change the structure of the data struct.
    #   - Image Resizing, cropping, etc. Augmentations are applied in dataset, not here.
    #   - repr conversion, if applicable.
    #   - action relativity processing, if applicable.
    dataset_postprocessor: DataTransform | None = field(default_factory=EmptyDataTransform)
    # 3. Model Preprocessor
    # Process the data coming inside of Model.
    #   - Repacking the observation dictionary.
    model_preprocessor: DataTransform | None = field(default_factory=EmptyDataTransform)
    # 4. Action Postprocessor
    # Process the action coming out of Model.
    # For instance, if the action needs repr conversion, relativity processing, split of multi-robot action, etc.
    output_processor: DataTransform | None = field(default_factory=EmptyDataTransform)

    def update(self, other: "DataTransformConfig"):
        """
        Override the current transform with another transform.
        Used for policy-specific data transform.
        """
        if other.sensor_preprocessor is not None:
            self.sensor_preprocessor = other.sensor_preprocessor
        if other.dataset_postprocessor is not None:
            self.dataset_postprocessor = other.dataset_postprocessor
        if other.model_preprocessor is not None:
            self.model_preprocessor = other.model_preprocessor
        if other.output_processor is not None:
            self.output_processor = other.output_processor


@DataTransformConfig.register_subclass("override")
@dataclass
class OverrideDataTransformConfig(DataTransformConfig):
    """
    Override the current transform with another transform.
    """
    sensor_preprocessor: DataTransform | None = None
    dataset_postprocessor: DataTransform | None = None
    model_preprocessor: DataTransform | None = None
    output_processor: DataTransform | None = None

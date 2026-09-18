"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 11:21:26
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-11-26 23:56:52
FilePath: /rndcode/projects/robot_common/robot_setups/robot_setup_configs.py
Description:
1. This is currently a simple version to convert the original task config to the new task config.
2. We will need to take planning elements into account in the future.
"""
import logging
import draccus
from typing import Dict, List
from dataclasses import dataclass, field
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.robot_setups import RobotConfig, SensorFeaturesConfig
from robot_common.data_transform import DataTransformConfig
# from robot_planning.task.task_manager import TaskManager
# from robot_planning.task.task_metadata import TaskMetadata
from functools import cached_property


@dataclass
class RobotSetupConfig(draccus.ChoiceRegistry):
    """
    Task config:
    - Task metadata identifier.
    - The robot config.
    - The data transform config of this task.
    """

    # # TODO: The unique task identifier.
    task_id: str = field(default_factory=str)
    # The robot config.
    robot: RobotConfig = field(default_factory=RobotConfig)
    # The data transform config of this task.
    data_transform: DataTransformConfig = field(default_factory=DataTransformConfig)

    # For some policy learning tasks, we need to ignore some features.
    ignore_feature_keys: List[str] | None = None

    # TODO: deprecate these fields, left here for backward compatibility.
    name: str = field(default_factory=str)
    description: str = field(default_factory=str)
    ext_sensor: SensorFeaturesConfig | None = None

    def __post_init__(self):
        if self.ignore_feature_keys is not None:
            # Verify that the key to ignore is in the sensor features.
            for key in self.ignore_feature_keys:
                if key not in self.robot.features:
                    if self.ext_sensor is not None and key in self.ext_sensor.obs_features:
                        continue
                    # raise ValueError(f"Feature {key} not found in the robot features.")
                    logging.warning(f"Feature {key} not found in the robot features.")

    def set_ignore_feature_keys(self, ignore_feature_keys: List[str]):
        self.ignore_feature_keys = ignore_feature_keys

    @classmethod
    def get_task_config(cls, robot_type: str, **kwargs) -> "RobotSetupConfig":
        """
        Get the task config for the given robot type.
        """
        return cls.get_choice_class(robot_type)(**kwargs)

    @cached_property
    def all_sensor_features(self) -> Dict[str, PolicyFeatureMeta]:
        """
        The all features including the `observation` and `action` features.
        """
        if self.ext_sensor is None:
            feature: Dict[str, PolicyFeatureMeta] = self.robot.features
        else:
            feature: Dict[str, PolicyFeatureMeta] = {
                **self.ext_sensor.obs_features,
                **self.robot.features,
            }
        return feature

    @cached_property
    def sensor_features(self) -> Dict[str, PolicyFeatureMeta]:
        """
        The all features including the `observation` and `action` features.
        """
        if self.ext_sensor is None:
            feature: Dict[str, PolicyFeatureMeta] = self.robot.features
        else:
            feature: Dict[str, PolicyFeatureMeta] = {
                **self.ext_sensor.obs_features,
                **self.robot.features,
            }
        if self.ignore_feature_keys is not None:
            feature = feature.copy()
            for key in self.ignore_feature_keys:
                if key in feature:
                    feature.pop(key, None)
                else:
                    logging.warning(f"Feature {key} not found in the robot features.")
        return feature

    @cached_property  # Important to cache this
    def dataset_features(self) -> Dict[str, PolicyFeatureMeta]:
        """
        The all features including the `observation` and `action` features.
        This can be used to create the dataset feature meta for lerobot dataset.
        """
        from robot_common.data_transform.utils import (
            transform_feature_meta,
        )
        return transform_feature_meta(
            self.sensor_features,
            self.data_transform.sensor_preprocessor,
            is_tensor=False,
        )

    @cached_property
    def post_dataset_features(self) -> Dict[str, PolicyFeatureMeta]:
        """
        The all features including the `observation` and `action` features after the transform.
        This can be used to create the dataset feature meta for lerobot dataset.
        """
        from robot_common.data_transform.utils import (
            transform_feature_meta,
            # dataset_to_policy_features,
        )
        return transform_feature_meta(
            self.dataset_features,  # Will not include the ignored features.
            self.data_transform.dataset_postprocessor,
            is_tensor=True,
            steps=1,
        )


    @cached_property
    def policy_features(self) -> Dict[str, PolicyFeatureMeta]:
        """
        The features of the task that can be used to create the policy.
        """
        from robot_common.data_transform.utils import (
            # transform_feature_meta,
            dataset_to_policy_features,
        )
        return dataset_to_policy_features(
            self.post_dataset_features,
            self.data_transform.model_preprocessor,
        )

    @property
    def actions(self) -> dict[str, PolicyFeatureMeta]:
        """
        The action features of the task.
        """
        return self.robot.actions

    @cached_property
    def obs_features(self) -> dict[str, PolicyFeatureMeta]:
        """
        The observation features of the task.
        """
        if self.ext_sensor is not None:
            return {**self.ext_sensor.obs_features, **self.robot.obs_features}
        else:
            return self.robot.obs_features


# if __name__ == "__main__":
#     task_config = XarmDualConfig()
#     features = task_config.features
#     print(features)

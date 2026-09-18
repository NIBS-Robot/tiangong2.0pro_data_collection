'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 00:48:14
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-06 14:15:27
FilePath: /rndcode/projects/robot_common/robot_setups/robot_configs.py
Description:
1. Base Robot configs for all the robots.
2. New robots should inherit from this class, define under the robot folder named `{robot_name}_configs.py`

'''

from dataclasses import dataclass, field, asdict
from robot_common.data_structs import PolicyFeatureMeta
from typing import Dict
import draccus


@dataclass(frozen=True)
class SensorFeaturesConfig:
    """
    A selection of sensor features.

    We can use this class to specify the external sensor features,
    other than the ones built into the robot.

    Robot config is basically an extension of this class.
    """

    # Create and returns an empty dict by default.
    _obs_features: Dict[str, PolicyFeatureMeta] = field(default_factory=lambda: {})

    @property
    def obs_features(self) -> Dict[str, PolicyFeatureMeta]:
        return self._obs_features


@dataclass(frozen=True)
class RobotConfig(draccus.ChoiceRegistry, SensorFeaturesConfig):
    # Name of the robot. Will be set automatically in __post_init__().
    name: str = field(default_factory=str)
    # The control class path of the robot. Should be set in the config.
    control_class: str | None = None
    # The action keys of the robot (joint-based by default).
    _actions: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)
    # Pose-based action features for dual-writer mode.
    # When set, the recorder can simultaneously write a second dataset
    # with actions in pose space (xyz + rotation_6d + gripper).
    _pose_actions: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)
    # The mapping of the action to the pose to calculate the relative action.
    # When calling relative action conversion during training and inference,
    # these actions will be converted with respect to the specified pose.
    action_relative_to_pose: Dict[str, str] | None = None

    def __post_init__(self):
        try:
            object.__setattr__(self, "name", self.get_choice_name(self.__class__))
        except ValueError:
            print(
                f"[RobotConfig] Robot name must be set in the config. Got {self.name}."
            )

    @property
    def actions(self) -> Dict[str, PolicyFeatureMeta]:
        return self._actions

    @property
    def pose_actions(self) -> Dict[str, PolicyFeatureMeta]:
        """Pose-based action features (xyz + rotation_6d + gripper).
        
        Returns the _pose_actions if defined, otherwise falls back to _actions.
        """
        if self._pose_actions:
            return self._pose_actions
        return self._actions

    @property
    def obs_features(self) -> Dict[str, PolicyFeatureMeta]:
        """
        Observations, not including actions.
        """
        return self._obs_features

    @property
    def features(self) -> Dict[str, PolicyFeatureMeta]:
        """
        Include both observations and actions.
        """
        return {**self._obs_features, **self._actions}

    @classmethod
    def get_config_from_name(cls, name: str, **kwargs) -> "RobotConfig":
        """
        Get the robot config from the name.
        """
        return cls.get_choice_class(name)(**kwargs)

    def build_control_class(self):
        """
        TODO(refactor): Pending test.
        Build the control class from the control_class path string.
        """
        assert self.control_class is not None, "control_class must be set."

        # Import the class from the path
        module_path, class_name = self.control_class.rsplit(".", 1)
        module = __import__(module_path, fromlist=[class_name])
        control_class = getattr(module, class_name)
        return control_class(**asdict(self))

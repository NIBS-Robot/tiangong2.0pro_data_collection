"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-20 20:45:31
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-11 01:59:53
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/xarm_setup_configs.py
Description:
ChangeLog:

"""

from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig
from robot_common.robot_setups.robot_configs import (
    RobotConfig,
)
from robot_common.robot_setups.xarm.xarm_robot_configs import (
    # XarmWsgConfig,
    # XarmWsgJointConfig,
    XarmDualConfig,
    XarmMobileDualConfig,
    XarmMobileDualMaskConfig,
    XarmTableTopDualWristCameraSingleXarmConfig,
)
from robot_common.data_transform import DataTransformConfig
from robot_common.robot_setups.xarm.xarm_data_configs import (
    # XarmDataCfg,
    XarmDualDataCfg,
    #XarmJointDataCfg,
    XarmMobileDualDataCfg,
    XarmMobileDualMaskDataCfg,
    XarmDualPI0DataCfg,
    XarmMobileDualPI0JaxDataCfg,
    XarmTableTopDualWristCameraSingleXarmDataCfg,
)
# from robot_common.data_structs import (
#     PolicyFeatureMeta,
# )
# from robot_common.data_types import FeatureType
# from robot_common.constants import OBS_IMAGE_PREFIX
from dataclasses import dataclass, field


# @RobotSetupConfig.register_subclass("xarm_wsg")
# @dataclass
# class XarmWsgSetupConfig(RobotSetupConfig):
#     """
#     The task config for the xarm with wsg gripper.
#     """

#     # Default to xarm_wsg config.
#     robot: RobotConfig = field(default_factory=XarmWsgConfig)
#     # External D455 camera.
#     # ext_sensor: SensorFeaturesConfig = field(
#     #     default_factory=lambda: SensorFeaturesConfig(
#     #         _obs_features={
#     #             f"{OBS_IMAGE_PREFIX}_{'d455'}": PolicyFeatureMeta(
#     #                 dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
#     #             )
#     #         }
#     #     )
#     # )
#     # Dataflow pipeline config.
#     data_transform: DataTransformConfig = field(default_factory=XarmDataCfg)


# @RobotSetupConfig.register_subclass("xarm_wsg_joint")
# @dataclass
# class XarmWsgJointSetupConfig(RobotSetupConfig):
#     """
#     The task config for the xarm with wsg gripper.
#     """

#     # Default to xarm_wsg config.
#     robot: RobotConfig = field(default_factory=XarmWsgJointConfig)
#     # External D455 camera.
#     # ext_sensor: SensorFeaturesConfig = field(
#     #     default_factory=lambda: SensorFeaturesConfig(
#     #         _obs_features={
#     #             f"{OBS_IMAGE_PREFIX}_{'d455'}": PolicyFeatureMeta(
#     #                 dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
#     #             )
#     #         }
#     #     )
#     # )
#     # Dataflow pipeline config.
#     data_transform: DataTransformConfig = field(default_factory=XarmJointDataCfg)


@RobotSetupConfig.register_subclass("xarm_dual")
@dataclass
class XarmDualSetupConfig(RobotSetupConfig):
    """
    The task config for the xarm with wsg gripper.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmDualConfig)
    # # External D455 camera. TODO: Deprecate this.
    # ext_sensor: SensorFeaturesConfig = field(
    #     default_factory=lambda: SensorFeaturesConfig(
    #         _obs_features={
    #             f"{OBS_IMAGE_PREFIX}_{'right_eye'}": PolicyFeatureMeta(
    #                 dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
    #             )
    #         }
    #     )
    # )
    data_transform: DataTransformConfig = field(default_factory=XarmDualDataCfg)


@RobotSetupConfig.register_subclass("xarm_mobile_dual")
@dataclass
class XarmMobileDualSetupConfig(RobotSetupConfig):
    """
    The task config for the xarm with wsg gripper.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmMobileDualConfig)
    # External D455 camera.
    data_transform: DataTransformConfig = field(default_factory=XarmMobileDualDataCfg)


@RobotSetupConfig.register_subclass("xarm_mobile_dual_mask")
@dataclass
class XarmMobileDualMaskSetupConfig(RobotSetupConfig):
    """
    The task config for the xarm with wsg gripper.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmMobileDualMaskConfig)
    # External D455 camera.
    data_transform: DataTransformConfig = field(
        default_factory=XarmMobileDualMaskDataCfg
    )


@RobotSetupConfig.register_subclass("xarm_dual_pi0jax")
@dataclass
class XarmDualPI0JaxSetupConfig(RobotSetupConfig):
    """
    The task config for the dual xarm with xarm gripper and pi0jax policy.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmDualConfig)
    # TODO: This is outdated, update or remove this.
    # ext_sensor: SensorFeaturesConfig = field(
    #     default_factory=lambda: SensorFeaturesConfig(
    #         _obs_features={
    #             f"{OBS_IMAGE_PREFIX}_{'head'}": PolicyFeatureMeta(
    #                 dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
    #             )
    #         }
    #     )
    # )
    data_transform: DataTransformConfig = field(default_factory=XarmDualPI0DataCfg)


@RobotSetupConfig.register_subclass("xarm_mobile_dual_pi0jax")
@dataclass
class XarmMobileDualPI0JaxSetupConfig(RobotSetupConfig):
    """
    The task config for the mobile dual xarm with xarm gripper and pi0jax policy.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmMobileDualConfig)

    data_transform: DataTransformConfig = field(
        default_factory=XarmMobileDualPI0JaxDataCfg
    )


# TODO: Experimental config should go to experimental folder.
@RobotSetupConfig.register_subclass("xarm_table_top_dual_wrist_camera_single_xarm")
@dataclass
class XarmTableTopDualWristCameraSingleXarmSetupConfig(RobotSetupConfig):
    """
    The task config for single xArm with dual wrist cameras (top and bottom).
    """

    robot: RobotConfig = field(default_factory=XarmTableTopDualWristCameraSingleXarmConfig)
    data_transform: DataTransformConfig = field(
        default_factory=XarmTableTopDualWristCameraSingleXarmDataCfg
    )

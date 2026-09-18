"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-24 15:47:04
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-18 22:34:05
FilePath: /rndcode/projects/robot_common/robot_setups/xarm_umi/xarm_umi_setup_configs.py
Description:

Training with diffpo_dit:

CUDA_VISIBLE_DEVICES=3 accelerate launch --num_processes=1 projects/policy_learning/script/train_accelerate.py \
--steps=200000 --debug=true \
--ema.use_ema=true \
--policy.type=diffpo_dit \
--policy.use_relative_action=true \
--long_horizon_training=false \
--dataset.type=lerobot \
--dataset.root=/scratch/hsy/datasets/UMI_100_2025-07-30/ \
--dataset.load_additional_info=false \
--dataset.load_prompt=false \
--dataloader.collate_fn=default \
--robot_setup.type=xarm_umi \
--wandb.project=umi_diffpo_dit \
--job_name=debug \
--dataloader.batch_size=32 \
--dataloader.num_workers=16
"""

from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig
from robot_common.robot_setups.xarm_umi.xarm_umi_robot_configs import (
    XarmUmiConfig,
    XarmUmiDualConfig,
    XarmUmiVisualOnlyConfig,
    XarmUmiVisualOnlyDeployConfig,
    XarmUmiVisualAbsStateConfig,
    XarmUmiVisualAbsStateDeployConfig,
    XarmUmiDualVisualOnlyConfig,
    XarmUmiDualVisualOnlyDeployConfig,
    XarmUmiCalibrationConfig,
    AstrabotConfig,
)
from robot_common.robot_setups.xarm_umi.xarm_umi_data_configs import (
    XarmUmiDataCfg,
    XarmUmiDualDataCfg,
    XarmUmiVisualOnlyDataCfg,
    XarmUmiVisualOnlyDeployDataCfg,
    XarmUmiVisualAbsStateDataCfg,
    XarmUmiVisualAbsStateDeployDataCfg,
    XarmUmiDualVisualOnlyDataCfg,
    XarmUmiDualVisualOnlyDeployDataCfg,
    XarmUmiCalibrationDataCfg,
    AstrabotDataCfg,
)
from robot_common.robot_setups.robot_configs import RobotConfig
from robot_common.data_transform import DataTransformConfig
from dataclasses import dataclass, field


@RobotSetupConfig.register_subclass("xarm_umi")
@dataclass
class XarmUmiSetupConfig(RobotSetupConfig):
    """
    The task config for UMI collection with single gripper observation.
    """

    robot: RobotConfig = field(default_factory=XarmUmiConfig)
    data_transform: DataTransformConfig = field(default_factory=XarmUmiDataCfg)


@RobotSetupConfig.register_subclass("xarm_umi_dual")
@dataclass
class XarmUmiDualSetupConfig(RobotSetupConfig):
    """
    The task config for UMI collection with dual gripper observation.
    """

    robot: RobotConfig = field(default_factory=XarmUmiDualConfig)
    data_transform: DataTransformConfig = field(default_factory=XarmUmiDualDataCfg)


@RobotSetupConfig.register_subclass("xarm_umi_visual_only")
@dataclass
class XarmUmiVisualOnlySetupConfig(RobotSetupConfig):
    """
    The task config for UMI collection with visual observation only.
    """

    robot: RobotConfig = field(default_factory=XarmUmiVisualOnlyConfig)
    data_transform: DataTransformConfig = field(
        default_factory=XarmUmiVisualOnlyDataCfg
    )


@RobotSetupConfig.register_subclass("xarm_umi_visual_only_deploy")
@dataclass
class XarmUmiVisualOnlyDeploySetupConfig(RobotSetupConfig):
    """
    The task config for UMI collection with visual observation only.
    """

    robot: RobotConfig = field(default_factory=XarmUmiVisualOnlyDeployConfig)
    data_transform: DataTransformConfig = field(
        default_factory=XarmUmiVisualOnlyDeployDataCfg
    )


@RobotSetupConfig.register_subclass("xarm_umi_visual_abs_state")
@dataclass
class XarmUmiVisualAbsStateSetupConfig(RobotSetupConfig):
    """
    The task config for UMI collection with visual observation and state.
    """

    robot: RobotConfig = field(default_factory=XarmUmiVisualAbsStateConfig)
    data_transform: DataTransformConfig = field(
        default_factory=XarmUmiVisualAbsStateDataCfg
    )


@RobotSetupConfig.register_subclass("xarm_umi_visual_abs_state_deploy")
@dataclass
class XarmUmiVisualAbsStateDeploySetupConfig(RobotSetupConfig):
    """
    The task config for UMI collection with visual observation and state.
    """

    robot: RobotConfig = field(default_factory=XarmUmiVisualAbsStateDeployConfig)
    data_transform: DataTransformConfig = field(
        default_factory=XarmUmiVisualAbsStateDeployDataCfg
    )


@RobotSetupConfig.register_subclass("xarm_umi_dual_visual_only")
@dataclass
class XarmUmiDualVisualOnlySetupConfig(RobotSetupConfig):
    """
    The task config for UMI collection with dual gripper observation and visual observation.
    """

    robot: RobotConfig = field(default_factory=XarmUmiDualVisualOnlyConfig)
    data_transform: DataTransformConfig = field(
        default_factory=XarmUmiDualVisualOnlyDataCfg
    )


@RobotSetupConfig.register_subclass("xarm_umi_dual_visual_only_deploy")
@dataclass
class XarmUmiDualVisualOnlyDeploySetupConfig(RobotSetupConfig):
    """
    The task config for UMI collection with dual gripper observation and visual observation.
    """

    robot: RobotConfig = field(default_factory=XarmUmiDualVisualOnlyDeployConfig)
    data_transform: DataTransformConfig = field(
        default_factory=XarmUmiDualVisualOnlyDeployDataCfg
    )


@RobotSetupConfig.register_subclass("xarm_umi_calibration")
@dataclass
class XarmUmiCalibrationSetupConfig(RobotSetupConfig):
    """
    The task config for UMI collection with single gripper observation.
    """

    robot: RobotConfig = field(default_factory=XarmUmiCalibrationConfig)
    data_transform: DataTransformConfig = field(
        default_factory=XarmUmiCalibrationDataCfg
    )

@RobotSetupConfig.register_subclass("astrabot")
@dataclass
class AstrabotSetupConfig(RobotSetupConfig):
    """
    The task config for Astrabot collection with arms only observation.
    """

    robot: RobotConfig = field(default_factory=AstrabotConfig)
    data_transform: DataTransformConfig = field(default_factory=AstrabotDataCfg)
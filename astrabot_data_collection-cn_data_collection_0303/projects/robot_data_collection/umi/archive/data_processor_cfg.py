"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-10-29 19:37:10
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-10-30 18:32:28
FilePath: /rndcode/projects/robot_data_collection/umi/utils/data_processor_cfg.py
Description: Configuration for data processor

"""

from pathlib import Path
from typing import Literal
from dataclasses import dataclass, field
from robot_common.constants import (
    # LEFT_SUFFIX,
    # RIGHT_SUFFIX,
    OBS_STATE_PREFIX,
    OBS_STATE_GRIPPER,
)
from robot_data_collection.umi.hardware.gripper import (
    UmiGripper,
    BaseGripper,
)
from robot_data_collection.umi.utils.ik_solver import IKSolver, IKSolverCfg


@dataclass
class ActionOffsetCfg:
    """Configuration for absolute action transformation (works for any arm)"""

    enabled: bool = False
    x_offset: float = 0.0
    y_offset: float = 0.0
    z_offset: float = 0.0
    # Which arms to apply this to: "left", "right", "both", or "auto" (auto-detect)
    arms: Literal["left", "right", "both", "auto"] = "auto"


@dataclass
class ActionRelativeProcessingCfg:
    """Configuration for action relative processing (works for any arm)"""

    enabled: bool = False
    width_idx: int = -1
    # Suffix will be auto-generated based on detected arms (e.g., "left", "right")
    # These are templates - {suffix} will be replaced with actual arm suffix
    out_column1_template: str = f"{OBS_STATE_PREFIX}_{{suffix}}"
    out_column2_template: str = f"{OBS_STATE_PREFIX}_{{suffix}}_wrt_start"
    gripper_column1_template: str = f"{OBS_STATE_GRIPPER}_{{suffix}}"
    forward_frames: int = 5
    separate_gripper: bool = True
    # Which arms to apply this to: "left", "right", "both", or "auto" (auto-detect)
    arms: Literal["left", "right", "both", "auto"] = "auto"


@dataclass
class ActionAbsoluteProcessingCfg:
    """Configuration for action absolute processing (works for any arm)"""

    enabled: bool = False
    width_idx: int = -1
    # Suffix will be auto-generated based on detected arms
    out_column_template: str = f"{OBS_STATE_PREFIX}_{{suffix}}"
    gripper_column_template: str = f"{OBS_STATE_GRIPPER}_{{suffix}}"
    forward_frames: int = 1
    separate_gripper: bool = True
    # Which arms to apply this to: "left", "right", "both", or "auto" (auto-detect)
    arms: Literal["left", "right", "both", "auto"] = "auto"


@dataclass
class GripperNormalizationCfg:
    """Configuration for gripper width normalization"""

    enabled: bool = True
    if_binary_state: bool = False
    only_flip_action: bool = True
    if_binary_action: bool = False

    gripper: BaseGripper = field(default_factory=lambda: UmiGripper())
    gripper_state_range: tuple = field(init=False)
    gripper_action_threshold: float = field(init=False)
    gripper_action_range: tuple = field(init=False)

    def __post_init__(self):
        self.gripper_state_range = (
            self.gripper.gripper_width_min,
            self.gripper.gripper_width_max,
        )
        self.gripper_action_threshold = 0.7
        self.gripper_action_range = (
            self.gripper.gripper_action_min,
            self.gripper.gripper_action_max,
        )


@dataclass
class IkReachabilityCfg:
    """Configuration for IK reachability"""

    enabled: bool = True
    num_processes: int = 5
    left_ik_solver: IKSolver = field(
        default_factory=lambda: IKSolver.from_config(
            IKSolverCfg(
                urdf_path=Path(
                    "projects/robot_common/robot_setups/xarm/assets/urdf/xarm7.urdf"
                ),
                end_effector_link="link7",
            )
        )
    )
    right_ik_solver: IKSolver = field(
        default_factory=lambda: IKSolver.from_config(
            IKSolverCfg(
                urdf_path=Path(
                    "projects/robot_common/robot_setups/xarm/assets/urdf/xarm7.urdf"
                ),
                end_effector_link="link7",
            )
        )
    )


@dataclass
class DataProcessorCfg:
    """Main configuration for data processor with optional post-processing methods"""

    # Data loading
    force_reprocess: bool = True

    # Post-processing configurations (now generalized for any arm)
    action_offset: ActionOffsetCfg = field(default_factory=ActionOffsetCfg)

    action_relative_processing: ActionRelativeProcessingCfg = field(
        default_factory=ActionRelativeProcessingCfg
    )

    action_absolute_processing: ActionAbsoluteProcessingCfg = field(
        default_factory=ActionAbsoluteProcessingCfg
    )

    gripper_normalization: GripperNormalizationCfg = field(
        default_factory=GripperNormalizationCfg
    )

    ik_reachability: IkReachabilityCfg = field(default_factory=IkReachabilityCfg)

    # Additional processing can be added here as new dataclass fields

    def __post_init__(self):
        if (
            self.action_absolute_processing.enabled
            and self.action_relative_processing.enabled
        ):
            raise AssertionError(
                "action_absolute_processing and action_relative_processing cannot be enabled at the same time"
            )

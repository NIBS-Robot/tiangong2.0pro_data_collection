"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-10-30 20:20:56
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-12-02 17:39:33
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/configs/data_postprocessor_cfg.py
Description: Configuration for data postprocessor
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field

from robot_common.constants import (
    ACTION_PREFIX,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
    HEAD_SUFFIX,
    OBS_STATE_PREFIX,
    OBS_STATE_GRIPPER,
)
from robot_data_collection.umi.hardware.gripper import (
    UmiGripper,
    BaseGripper,
)
from robot_data_collection.umi.utils.ik_solver import IKSolver, IKSolverCfg
from robot_data_collection.umi.dataset.configs.data_cfg import BaseDataCfg


_REPO_ROOT = Path(__file__).resolve().parents[5]
_DEFAULT_URDF_PATH = (
    _REPO_ROOT
    / "projects"
    / "robot_common"
    / "robot_setups"
    / "xarm"
    / "assets"
    / "urdf"
    / "xarm7.urdf"
)


@dataclass
class ActionOffsetCfg:
    """Configuration for absolute action transformation"""

    enabled: bool = False
    left_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    right_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class ActionRelativeProcessingCfg:
    """Configuration for action relative processing"""

    enabled: bool = False
    forward_frames: int = 5
    separate_gripper: bool = True
    width_idx: int = -1
    gripper: BaseGripper = field(default_factory=lambda: UmiGripper())
    abs_state_key: str = f"{OBS_STATE_PREFIX}_{{suffix}}"
    rel_state_key: str = f"{OBS_STATE_PREFIX}_{{suffix}}_wrt_start"
    abs_gripper_width_key: str = f"{OBS_STATE_GRIPPER}_{{suffix}}"


@dataclass
class ActionAbsoluteProcessingCfg:
    """Configuration for action absolute processing"""

    enabled: bool = True
    forward_frames: int = 0
    separate_gripper: bool = True
    width_idx: int = -1
    gripper: BaseGripper = field(default_factory=lambda: UmiGripper())
    abs_state_key: str = f"{OBS_STATE_PREFIX}_{{suffix}}"
    abs_gripper_width_key: str = f"{OBS_STATE_GRIPPER}_{{suffix}}"


@dataclass
class GripperNormalizationCfg:
    """Configuration for gripper width normalization"""

    enabled: bool = False
    normalize_action: bool = True  # Whether to normalize action gripper
    normalize_state: bool = (
        False  # Whether to normalize state gripper (False = keep original values)
    )
    if_binary_state: bool = False
    if_binary_action: bool = True

    gripper: BaseGripper = field(default_factory=lambda: UmiGripper())
    gripper_state_range: tuple = field(init=False)
    gripper_action_threshold: float = field(init=False)
    gripper_action_range: tuple = field(init=False)

    def __post_init__(self):
        self.gripper_state_range = (
            self.gripper.gripper_width_min,
            self.gripper.gripper_width_max,
        )
        self.gripper_action_threshold = 0.2
        self.gripper_action_range = (
            self.gripper.gripper_action_min,
            self.gripper.gripper_action_max,
        )


@dataclass
class IkReachabilityCfg:
    """Configuration for IK reachability"""

    enabled: bool = True
    num_processes: int = 5
    solver_cfg: IKSolverCfg = field(
        default_factory=lambda: IKSolverCfg(
            urdf_path=str(_DEFAULT_URDF_PATH),
            end_effector_link="link7",
        )
    )

    # IK solvers are initialized lazily
    _left_ik_solver: IKSolver | None = field(default=None, init=False, repr=False)
    _right_ik_solver: IKSolver | None = field(default=None, init=False, repr=False)

    @property
    def left_ik_solver(self) -> IKSolver:
        """Lazy initialization of left IK solver"""
        if self._left_ik_solver is None:
            self._left_ik_solver = IKSolver.from_config(self.solver_cfg)
        return self._left_ik_solver

    @property
    def right_ik_solver(self) -> IKSolver:
        """Lazy initialization of right IK solver"""
        if self._right_ik_solver is None:
            self._right_ik_solver = IKSolver.from_config(self.solver_cfg)
        return self._right_ik_solver


@dataclass
class RemoveKeyCfg:
    """Configuration for removing unwanted data columns

    This removes entire columns from the dataset after all processing is complete.
    Useful for cleaning up intermediate columns or unused data.
    """

    enabled: bool = False
    remove_keys: list[str] = field(
        default_factory=lambda: [
            f"{ACTION_PREFIX}_{HEAD_SUFFIX}",
            f"{OBS_STATE_PREFIX}_{HEAD_SUFFIX}",
        ]
    )


@dataclass
class ExtractKeyCfg:
    """Configuration for extracting specific indices from data columns

    This extracts only specified indices from array-type columns.
    For example, extracting only the gripper value (index -1) from action arrays.

    Example:
        extract_dict = {
            "action_left": [-1],  # Extract only last element (gripper)
            "action_right": [0, 1, 2],  # Extract first 3 elements (x, y, z)
        }
    """

    enabled: bool = False
    extract_dict: dict[str, list[int]] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}": [-1],
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": [-1],
        }
    )


@dataclass
class DataPostProcessorCfg(BaseDataCfg):
    """Main configuration for data postprocessor with optional post-processing methods"""

    force_reprocess: bool = True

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

    # additional operations
    remove_key: RemoveKeyCfg = field(default_factory=RemoveKeyCfg)
    extract_key: ExtractKeyCfg = field(default_factory=ExtractKeyCfg)

    def validate(self):
        if (
            self.action_absolute_processing.enabled
            and self.action_relative_processing.enabled
        ):
            raise AssertionError(
                "action_absolute_processing and action_relative_processing cannot be enabled at the same time"
            )


if __name__ == "__main__":
    cfg = DataPostProcessorCfg()
    cfg.save("data_postprocessor_cfg.json")
    cfg = DataPostProcessorCfg.load("data_postprocessor_cfg.json")
    print(cfg)

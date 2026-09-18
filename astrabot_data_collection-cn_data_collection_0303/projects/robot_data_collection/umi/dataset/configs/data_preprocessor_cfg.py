"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-24 11:01:56
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-24 17:40:32
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/configs/data_preprocessor_cfg.py
Description: Configuration for data preprocessor

"""

from __future__ import annotations

from dataclasses import dataclass, field
from robot_data_collection.umi.dataset.configs.data_cfg import BaseDataCfg
from robot_data_collection.umi.hardware import QuestUmi, UmiGripper, BaseGripper
from robot_data_collection.umi.utils.gripper_detector import GripperDetectionConfig
from robot_common.constants import (
    ACTION_PREFIX,
    OBS_IMAGE_PREFIX,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
    HEAD_SUFFIX,
    QUEST_UMI_TYPE_LEFT,
    QUEST_UMI_TYPE_RIGHT,
)


@dataclass
class DataFrameAlignmentCfg:
    """Configuration for data frame alignment

    Aligns timestamps across multiple data sources (cameras, poses) using episode metadata.
    Uses multi-threading for parallel processing of different data sources.
    """

    enabled: bool = True
    fps: int = 30  # Target FPS for alignment
    tolerance_s: float = (
        0.02  # Timestamp matching tolerance in seconds (2 frames at 30Hz)
    )
    num_workers: int = 4  # Number of threads for parallel processing
    interpolate_missing: bool = True  # Whether to interpolate missing frames


@dataclass
class GripperWidthDetectionCfg:
    """Configuration for gripper width detection

    Detects gripper width from wrist camera images using ArUco markers.
    Converts detected width to gripper action value [0, 1].

    Only action_keys_with_gripper will have gripper detection applied.
    Other actions (e.g., action_head) will be converted without gripper.
    """

    enabled: bool = True
    # Actions that need gripper detection (will be 10D: xyz + rotation_6d + gripper)
    action_keys_with_gripper: list[str] = field(
        default_factory=lambda: [
            f"{ACTION_PREFIX}_{LEFT_SUFFIX}",
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
        ]
    )
    # Actions without gripper (will be 9D: xyz + rotation_6d)
    action_keys_without_gripper: list[str] = field(
        default_factory=lambda: [f"{ACTION_PREFIX}_{HEAD_SUFFIX}"]
    )
    camera_keys_for_gripper: list[str] = field(
        default_factory=lambda: [
            f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist_camera",
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera",
        ]
    )
    quest_umi_types: list[str] = field(
        default_factory=lambda: [QUEST_UMI_TYPE_LEFT, QUEST_UMI_TYPE_RIGHT]
    )

    gripper_detection_config: GripperDetectionConfig = field(
        default_factory=lambda: GripperDetectionConfig(
            debug_mode=False,
            enable_performance_monitoring=True,
            buffer_size=30,
            max_change_rate=30.0,
            default_gripper_state=0.0,
            interpolation_window=0.01,
        )
    )
    gripper: BaseGripper = field(default_factory=lambda: UmiGripper())


@dataclass
class ActionFormatConversionCfg:
    """Configuration for action format conversion

    Converts action from 7D [xyz, quaternion] to 10D [xyz, rotation_6d, gripper]
    """

    enabled: bool = True
    from_rep: str = "quat"  # Input rotation representation
    to_rep: str = "rotation_6d"  # Output rotation representation


@dataclass
class MetadataGenerationCfg:
    """Configuration for metadata generation

    Generates info.json and updates episodes.jsonl format to match LeRobot standard.
    """

    enabled: bool = True
    codebase_version: str = "v2.0"
    backup_old_episodes: bool = True  # Backup old episodes.jsonl as episodes_bkp.jsonl
    chunk_size: int = 1000  # Number of episodes per chunk


@dataclass
class DataPreProcessorCfg(BaseDataCfg):
    """Main configuration for data preprocessor

    Processing Pipeline:
    1. Frame alignment: Align timestamps across multiple data sources
    2. Gripper width detection: Detect gripper width from wrist camera images
    3. Action format conversion: Convert 7D actions to 10D with gripper
    4. Metadata generation: Generate info.json and update episodes.jsonl
    """

    force_reprocess: bool = True

    # Data frame alignment
    frame_alignment: DataFrameAlignmentCfg = field(
        default_factory=DataFrameAlignmentCfg
    )

    # Gripper width detection
    gripper_detection: GripperWidthDetectionCfg = field(
        default_factory=GripperWidthDetectionCfg
    )

    # Action format conversion
    action_conversion: ActionFormatConversionCfg = field(
        default_factory=ActionFormatConversionCfg
    )

    # Metadata generation
    metadata_generation: MetadataGenerationCfg = field(
        default_factory=MetadataGenerationCfg
    )

    def validate(self):
        """Validate configuration consistency"""
        # Validate gripper detection configuration
        if self.gripper_detection.enabled:
            num_with_gripper = len(self.gripper_detection.action_keys_with_gripper)
            num_cameras = len(self.gripper_detection.camera_keys_for_gripper)
            num_quest_umi = len(self.gripper_detection.quest_umi_types)

            if num_with_gripper != num_cameras:
                raise ValueError(
                    f"Number of action_keys_with_gripper ({num_with_gripper}) must match "
                    f"number of camera_keys_for_gripper ({num_cameras})"
                )

            if num_with_gripper != num_quest_umi:
                raise ValueError(
                    f"Number of action_keys_with_gripper ({num_with_gripper}) must match "
                    f"number of quest_umi_types ({num_quest_umi})"
                )

if __name__ == "__main__":
    cfg = DataPreProcessorCfg()
    cfg.save("data_preprocessor_cfg.json")
    cfg = DataPreProcessorCfg.load("data_preprocessor_cfg.json")
    print(cfg)
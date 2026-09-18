import argparse
from loguru import logger
from robot_data_collection.umi.dataset.data_preprocessor import DataPreProcessor
from robot_data_collection.umi.dataset.configs.data_preprocessor_cfg import (
    DataPreProcessorCfg,
)
from robot_data_collection.umi.utils.gripper_detector import GripperDetectionConfig
from robot_data_collection.umi.dataset.configs.data_preprocessor_cfg import (
    DataFrameAlignmentCfg,
    GripperWidthDetectionCfg,
    ActionFormatConversionCfg,
    MetadataGenerationCfg,
)


def parse_test_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        default="projects/robot_data_collection/umi/dataset/test_umi_data",
        help="Path to the offline UMI data directory",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target FPS for frame alignment (default: 30)",
    )
    parser.add_argument(
        "--tolerance_s",
        type=float,
        default=0.02,
        help="Timestamp matching tolerance in seconds (default: 0.02)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of threads for parallel processing (default: 4)",
    )
    parser.add_argument(
        "--no_frame_alignment", action="store_true", help="Disable frame alignment"
    )
    parser.add_argument(
        "--no_gripper_detection",
        action="store_true",
        help="Disable gripper width detection",
    )
    parser.add_argument(
        "--no_action_conversion",
        action="store_true",
        help="Disable action format conversion",
    )
    parser.add_argument(
        "--no_metadata_generation",
        action="store_true",
        help="Disable metadata generation",
    )
    parser.add_argument(
        "--debug_gripper",
        action="store_true",
        help="Enable gripper detection debug mode (shows visualization)",
    )
    parser.add_argument(
        "--force_reprocess",
        action="store_true",
        default=True,
        help="Force reprocessing even if data was already processed",
    )
    return parser.parse_args()


def main(args: argparse.Namespace):
    cfg = DataPreProcessorCfg(
        force_reprocess=args.force_reprocess,
        frame_alignment=DataFrameAlignmentCfg(
            enabled=not args.no_frame_alignment,
            fps=args.fps,
            tolerance_s=args.tolerance_s,
            num_workers=args.num_workers,
            interpolate_missing=True,
        ),
        gripper_detection=GripperWidthDetectionCfg(
            enabled=not args.no_gripper_detection,
            action_keys_with_gripper=["action_left", "action_right"],
            camera_keys_for_gripper=[
                "observation_images_left_wrist_camera",
                "observation_images_right_wrist_camera",
            ],
            action_keys_without_gripper=["action_head"],
            quest_umi_types=["quest_umi_left", "quest_umi_right"],
            gripper_detection_config=GripperDetectionConfig(
                debug_mode=args.debug_gripper,
                enable_performance_monitoring=True,
                buffer_size=30,
                max_change_rate=30.0,
                default_gripper_state=0.0,
                interpolation_window=0.01,
            ),
        ),
        action_conversion=ActionFormatConversionCfg(
            enabled=not args.no_action_conversion,
            from_rep="quat",
            to_rep="rotation_6d",
        ),
        metadata_generation=MetadataGenerationCfg(
            enabled=not args.no_metadata_generation,
            codebase_version="v2.0",
            backup_old_episodes=True,
            chunk_size=1000,
        ),
    )

    logger.info(f"Configuration: {cfg}")
    try:
        preprocessor = DataPreProcessor(cfg)
        preprocessor.process(args.data_path)
    except Exception as e:
        logger.error(f"Error during preprocessing: {e}")
        import traceback

        traceback.print_exc()
        exit(1)


if __name__ == "__main__":
    args = parse_test_args()
    main(args)

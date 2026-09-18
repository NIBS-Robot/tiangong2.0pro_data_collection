'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-18 12:18:49
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-09-03 12:06:17
FilePath: /rndcode/projects/policy_learning/dataset/factory.py
Description:
1. Functions to create training dataset config.

'''

from robot_common.dataset.dataset_configs import TrainLeRobotDatasetConfig
from policy_learning.training.train_configs import TrainPipelineConfig
from policy_learning.dataset.lerobot_dataset_training import LeRobotSingleDataset, LeRobotMultiDataset
from typing import Any, Dict, List
from fsspec.spec import AbstractFileSystem


def make_training_dataset(
    cfg: TrainPipelineConfig, 
    meta_dict: Dict[str, Any] | None = None,
    filesystem: AbstractFileSystem | None = None,
    episodes: List[int] | None = None,
) -> LeRobotSingleDataset | LeRobotMultiDataset:
    """
    Generate  a dataset for training.
    Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.
        meta_dict (Dict[str, Any] | None, optional): Optionally provide a meta dictionary for loading the metadata. Defaults to None.
        filesystem (FileSystem | None, optional): The pyarrow filesystem to use for loading the dataset. Defaults to None.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset
    """
    # if isinstance(cfg.dataset.root, str):
    dataset_config: TrainLeRobotDatasetConfig = cfg.dataset
    # Single dataset training.
    dataset = dataset_config.build(
        robot_setup_config=cfg.robot_setup,
        policy_config=cfg.policy,
        long_horizon_training=cfg.long_horizon_training,
        # ignore_feature_keys=cfg.robot_setup.ignore_feature_keys,
        meta_dict=meta_dict,
        filesystem=filesystem,
        episodes=episodes,
        bucket_name=cfg.data_sync.obj_storage_data,
        nfs_dir=cfg.data_sync.nfs_dir,
    )

    return dataset


# def make_recording_dataset(cfg: RecordPipelineConfig):
#     # lerobot_features = make_lerobot_feature_meta(cfg.robot_setup.features)
#     repo_id = f"{cfg.robot_setup.robot.name}/{cfg.robot_setup.name}"
#     # print(repo_id)
#     if cfg.resume_dir:
#         # resuming collection from a existing dataset.
#         dataset = LeRobotDatasetManager(
#             repo_id=repo_id,
#             root=Path(cfg.resume_dir),
#             tolerance_s=cfg.dataset.tolerance_s,
#             local_files_only=cfg.dataset.local_files_only,
#             video_backend=cfg.dataset.video_backend,
#             debug_sampling=cfg.dataset.debug_sampling,
#             # load_labels=cfg.dataset.load_labels,
#         )
#         dataset.start_image_writer(num_threads=8, num_processes=0)
#     else:
#         create_dir = (
#             cfg.create_dir
#             if cfg.create_dir
#             else f"{repo_id.replace('/', '_')}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
#         )
#         dataset = LeRobotDatasetManager.create(
#             repo_id=repo_id,
#             fps=cfg.dataset.fps,
#             root=Path(cfg.output_root) / create_dir,
#             task_setup=cfg.robot_setup,
#             video_backend=cfg.dataset.video_backend,
#             image_writer_threads=8,  # TODO: Use the number of cameras.
#             image_writer_processes=0,
#             use_videos=cfg.dataset.use_videos,
#             tolerance_s=cfg.dataset.tolerance_s,
#         )
#         # print("[Dataset] Created dataset at: ", dataset.meta.root)
#     return dataset

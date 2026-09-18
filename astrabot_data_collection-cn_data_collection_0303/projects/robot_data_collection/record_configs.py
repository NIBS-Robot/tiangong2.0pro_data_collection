'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-04-15 11:03:43
LastEditors: Si-Yuan Huang
LastEditTime: 2025-05-02 02:49:49
FilePath: /robot_learning/robot_learning/data_collection_dora/record_configs.py
Description: TODO: not in use.

'''

from dataclasses import dataclass, field
from robot_common.robot_setups import RobotSetupConfig
from robot_common.dataset.dataset_configs import RecordLeRobotDatasetConfig


@dataclass
class RecordPipelineConfig:
    """
    Config for the record pipeline.
    """
    create_dir: str | None = None
    # If specified, the dataset will be resumed from the given path, ignoring the create_dir.
    resume_dir: str | None = None  
    output_root: str = "./data"
    task: RobotSetupConfig = field(
        default_factory=RobotSetupConfig
    )  # Includes the task description and the robot / sensor configs.
    dataset: RecordLeRobotDatasetConfig = field(
        default_factory=RecordLeRobotDatasetConfig
    )  # Includes the dataset config.


# if __name__ == "__main__":
#     from robot_learning.config.factory import *

#     cfg = RecordPipelineConfig()
#     cfg.robot_setup = get_task_config("xarm_wsg")
#     with open("record_configs.yaml", "w") as f:
#         draccus.dump(cfg, f)
#     print(cfg)

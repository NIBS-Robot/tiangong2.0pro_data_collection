"""
Author: Si-Yuan Huang
Date: 2025-02-14 01:08:20
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-09 19:46:17
FilePath: /rndcode/projects/robot_common/constants.py
Description:

Avoid hard-coding stuff in the codebase.
Definition all of the constants used in the project here to maintain consistency.
For lerobot dataset path related constants, see `common.dataset.dataset_utils.utils`
"""

import os
import robot_common

# import numpy as np
from robot_common.data_types import PoseControlRepr, RotationRepr


LIB_DIR = os.path.dirname(robot_common.__file__)  # TODO(code): correct this.

SKILL_LIBRARY_DIR = os.path.join(
    LIB_DIR, "planning", "skill", "skill_library"
)  # TODO(code): correct this.
TASK_LIBRARY_DIR = os.path.join(
    LIB_DIR, "planning", "task", "task_library"
)  # TODO(code): correct this.

# ============================== Feature key naming conventions ==============================
OBS_PREFIX = "observation"

ACTION = "action"  # This action key determines the model gt output.

IMAGE_NAME = "images"
STATE_NAME = "states"
# feature prefix to determine the observation type.
# Robot state key prefix, e.g. "observation_states_ee_pose"
OBS_STATE_PREFIX = f"{OBS_PREFIX}_{STATE_NAME}"
# Flat state key pattern (used in datasets like DROID), e.g. "observation.state"
OBS_STATE_FLAT = f"{OBS_PREFIX}.state"  # TODO: What is the use of this?
# Image key prefix, e.g. "observation_images_d455"
OBS_IMAGE_PREFIX = f"{OBS_PREFIX}_{IMAGE_NAME}"
ACTION_PREFIX = f"{ACTION}"  # Action key prefix, e.g. "action_left", or simply "action"
PROMPT_PREFIX = "task"  # For VLM / VLAs.
# Use to specify the robot part.
# e.g. "observation_states_ee_pose_left"
OBS_STATE_POSE = f"{OBS_STATE_PREFIX}_ee_pose"
OBS_STATE_JOINT = f"{OBS_STATE_PREFIX}_joint_angle"
OBS_STATE_GRIPPER = f"{OBS_STATE_PREFIX}_gripper_position"

PAD_MASK_PREFIX = "padding_mask"

LEFT_SUFFIX = "left"
RIGHT_SUFFIX = "right"
HEAD_SUFFIX = "head"
CHEST_SUFFIX = "chest"

ACTION_REL_KEY_IN_STATS = "{}_rel"

# Dimension mapping for pose-gripper actions.
ACTION_DIM_MAPPING = {
    PoseControlRepr.EULER: 7,
    PoseControlRepr.QUAT: 8,
    PoseControlRepr.ROTATION_6D: 10,
    PoseControlRepr.ROT_VEC: 7,
    PoseControlRepr.POINTS_3: 9,
    PoseControlRepr.POINTS_4: 12,
}

# Dimension mapping for pose and pose-only actions.
POSE_DIM_MAPPING = {
    RotationRepr.EULER: 6,
    RotationRepr.QUAT: 7,
    RotationRepr.ROTATION_6D: 9,
    RotationRepr.ROT_VEC: 6,
}

# ============================== Normalizer key prefix ==============================
# Currently used to determine the normalizer type.
OBS_NORMALIZER_KEY_PREFIX = OBS_PREFIX + "/{}"
ACTION_NORMALIZER_KEY_PREFIX = ACTION_PREFIX + "/{}"

# ============================== files & directories ==============================
# TODO: Check if these are useful.
CHECKPOINTS_DIR = "checkpoints"
LAST_CHECKPOINT_LINK = "last"
PRETRAINED_MODEL_DIR = "pretrained_model"
# PRETRAINED_MODEL_EMA_DIR = "pretrained_model_ema"
TRAINING_STATE_DIR = "training_state"
RNG_STATE = "rng_state.safetensors"
TRAINING_STEP = "training_step.json"
OPTIMIZER_STATE = "optimizer_state.safetensors"
OPTIMIZER_PARAM_GROUPS = "optimizer_param_groups.json"
SCHEDULER_STATE = "scheduler_state.json"
OUTPUT_DIR = "outputs"

# ============================== Image related constants ==============================
IMAGE_DEFAULT_RAW_SHAPE = (480, 640)
IMAGE_DEFAULT_SHAPE = (224, 224)

DEFAULT_IMAGE_STATS = {
    "mean": [[[0.5]], [[0.5]], [[0.5]]],  # (c,1,1)
    "std": [[[0.5]], [[0.5]], [[0.5]]],  # (c,1,1)
}

# used by DINOv3 encoder.
IMAGENET_IMAGE_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}

CLIP_IMAGE_STATS = {
    "mean": [[[0.48145466]], [[0.4578275]], [[0.40821073]]],  # (c,1,1)
    "std": [[[0.26862954]], [[0.26130258]], [[0.2757771]]],  # (c,1,1)
}

# ============================== UMI dataset related constants ==============================
QUEST_UMI_TYPE_LEFT = "quest_umi_left"
QUEST_UMI_TYPE_RIGHT = "quest_umi_right"

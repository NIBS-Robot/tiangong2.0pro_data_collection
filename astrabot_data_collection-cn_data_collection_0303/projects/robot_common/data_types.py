"""
Author: Si-Yuan Huang
Date: 2025-02-13 20:18:11
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-20 00:53:03
FilePath: /rndcode/projects/robot_common/data_types.py
Description:
- 
"""

from enum import Enum


# ================================ Feature Related =================================
class FeatureType(str, Enum):
    """
    Feature type enum.
    """

    STATE = "state"  # Low dimensional state features of the robot.
    VISUAL = "visual"  # visual includes image and video.
    VIDEO = "video"
    IMAGE = "image"
    VISUAL_LANGUAGE = "visual_language"  # Reserved for large models.
    DEPTH = "depth"
    POINT_CLOUD = "point_cloud"
    PROMPT = "prompt"  # Reserved for large models.
    AUDIO = "audio"
    ACTION = "action"  # This should not be used. Use ActionType instead.


class ActionType(str, Enum):
    VELOCITY="action_velocity"
    POSE = "action_pose"
    POSE_GRIPPER = "action_pose_gripper"  # Hand gripper control.
    JOINT = "action_joint"  # Reserved for future use - whole body control.
    COMPOSED = "action_composed"


class NormalizationMode(str, Enum):
    """
    Normalization mode enum.
    """

    MIN_MAX = "min_max"
    Q99 = "q99"  # q99 from pi0
    MEAN_STD = "mean_std"
    IDENTITY = "identity"
    IMAGE_NET = "imagenet"  # For image normalization.


class DatasetEpisodeQuality(str, Enum):
    SMOOTH = "smooth"  # skill is performed smoothly
    CORRECTED = "corrected"  # skill failed first but was corrected
    FAILED = "fail"  # skill failed but data is still collected
    UNLABELLED = "N/A"  # unknown quality
    ABORT = "abort"  # data is aborted and won't be used


class ImageStatsPreset(str, Enum):
    """
    Image stats preset enum.
    """
    DEFAULT = "default"
    IMAGENET = "imagenet"
    CLIP = "clip"
    

# ================================ Action Types =================================
# Rotation representation enum.
class RotationRepr(str, Enum):
    EULER = "euler"  # TODO(refactor): Now assuming seq=ZYX; ought to find a better way to handle this.
    QUAT = "quat"
    MATRIX = "matrix"
    ROTATION_6D = "rotation_6d"
    ROT_VEC = "rot_vec"


# Arm EEF and head pose control.
class PoseControlRepr(str, Enum):
    """
    Pose control representation enum.
    This is an extension of RotationRepr, as we have more options for pose control.
    """

    EULER = "euler"
    QUAT = "quat"
    MATRIX = "matrix"
    ROTATION_6D = "rotation_6d"
    ROT_VEC = "rot_vec"
    POINTS_3 = "points3"  # Experimental
    POINTS_4 = "points4"
    POINTS_5 = "points5"


# Action relative or absolute.
class ActionRelativity(str, Enum):
    RELATIVE = "rel"
    ABSOLUTE = "abs"


if __name__ == "__main__":
    a = FeatureType.VISUAL_LANGUAGE
    print(a in "visual_language")

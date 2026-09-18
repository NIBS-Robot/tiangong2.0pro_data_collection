import numpy as np
from robot_common.data_types import FeatureType


DATASET_DTYPE_MAPPING = {
    "float32": np.float32,
    "int64": np.int64,
    "depth": np.float32,
    "video": np.uint8,
    "image": np.uint8,
}

FEATURE_DTYPE_MAPPING = {
    FeatureType.VISUAL: np.uint8,
    FeatureType.IMAGE: np.uint8,
    FeatureType.DEPTH: np.float32,
    FeatureType.VIDEO: np.float32,
    FeatureType.STATE: np.float32,
    FeatureType.ACTION: np.float32,
    FeatureType.PROMPT: np.str_,
}
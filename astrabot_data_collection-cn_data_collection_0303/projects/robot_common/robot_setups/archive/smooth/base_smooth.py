import numpy as np
from typing import Dict, Any


class BaseSmooth:
    def __init__(self):
        return
    
    def smooth(self, target_pose: list[float], current_state: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError

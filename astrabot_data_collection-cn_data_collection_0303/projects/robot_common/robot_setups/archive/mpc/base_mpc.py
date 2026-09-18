import numpy as np
from typing import Dict, Any


class BaseMPC:
    def __init__(self):
        return
    
    def mpc(self, target_pose: list[float], current_state: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError
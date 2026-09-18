'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-01-13 14:31:13
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-01-23 11:32:57
FilePath: /code/policy_learning_pipline/robot_learning/common/IK/base_ik.py
Description: 
'''

import numpy as np
from typing import Dict, Any


class BaseIK:
    def __init__(self):
        return
    
    def ik(self, target_pose: list[float], current_state: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError
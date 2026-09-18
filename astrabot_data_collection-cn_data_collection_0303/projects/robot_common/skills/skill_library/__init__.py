'''
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-17 14:36:42
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-17 14:37:11
FilePath: /rndcode/projects/robot_common/skills/skill_library/__init__.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
from pathlib import Path
def get_skill_library_path() -> Path:
    return Path(__file__).parent
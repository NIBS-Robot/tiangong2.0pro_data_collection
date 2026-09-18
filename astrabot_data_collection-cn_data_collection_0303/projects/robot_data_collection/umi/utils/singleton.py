"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-10-08 12:22:59
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-10-08 12:34:12
FilePath: /rndcode/projects/robot_data_collection/umi/utils/singleton.py
Description: singleton pattern

"""


def singleton(cls):
    """
    Decorator to implement the singleton pattern.
    Ensures only one instance of the decorated class exists.
    """
    _instance = {}

    def _singleton(*args, **kwargs):
        if cls not in _instance:
            _instance[cls] = cls(*args, **kwargs)
        return _instance[cls]

    # Copy over static and class methods to make them accessible
    for attr_name in dir(cls):
        attr = getattr(cls, attr_name)
        if not attr_name.startswith("_") and (
            isinstance(attr, staticmethod)
            or isinstance(attr, classmethod)
            or callable(attr)
        ):
            try:
                setattr(_singleton, attr_name, attr)
            except (AttributeError, TypeError):
                pass

    return _singleton

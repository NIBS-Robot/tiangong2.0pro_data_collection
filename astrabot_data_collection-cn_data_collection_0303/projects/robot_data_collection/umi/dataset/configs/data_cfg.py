"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-24 11:05:00
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-24 12:22:56
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/configs/data_cfg.py
Description: Configuration for data
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, fields
from pathlib import Path
from pprint import pformat
from typing import Any, TypeVar, get_type_hints

T = TypeVar("T", bound="BaseDataCfg")


class BaseDataCfg(ABC):
    """Base configuration class for data processing pipelines.

    All subclasses must be dataclasses and implement the validate() method.
    Validation is automatically called during __post_init__.

    Example:
        @dataclass
        class MyConfig(BaseDataCfg):
            param1: int = 10

            def validate(self) -> None:
                if self.param1 < 0:
                    raise ValueError("param1 must be non-negative")

        config = MyConfig.from_dict({"param1": 20})
        config.save("config.json")
        config = MyConfig.load("config.json")
    """

    @abstractmethod
    def validate(self) -> None:
        """Validate configuration parameters.

        Raises:
            AssertionError: If configuration is invalid
            ValueError: If parameter values are out of acceptable range
        """
        raise NotImplementedError("Subclasses must implement this method")

    @staticmethod
    def _dict_to_dataclass_recursive(cls: type, data: dict) -> Any:
        """Recursively convert dictionary to dataclass instance."""
        if not hasattr(cls, "__dataclass_fields__"):
            return data

        # Use get_type_hints to get actual types, not string annotations
        try:
            type_hints = get_type_hints(cls)
        except:
            type_hints = {f.name: f.type for f in fields(cls)}

        # Only process fields with init=True
        init_fields = {f.name for f in fields(cls) if f.init}
        processed = {}

        for key, value in data.items():
            if key not in init_fields:
                continue

            field_type = type_hints.get(key)
            if field_type is None:
                processed[key] = value
                continue

            # Recursively handle nested dataclasses
            if isinstance(value, dict) and hasattr(field_type, "__dataclass_fields__"):
                processed[key] = BaseDataCfg._dict_to_dataclass_recursive(
                    field_type, value
                )
            else:
                processed[key] = value

        return cls(**processed)

    @classmethod
    def from_dict(cls: type[T], config_dict: dict[str, Any]) -> T:
        """Create configuration from dictionary, recursively handling nested dataclasses."""
        return cls._dict_to_dataclass_recursive(cls, config_dict)

    @classmethod
    def load(cls: type[T], file_path: str | Path) -> T:
        """Load configuration from JSON file."""
        with open(file_path, "r") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self, exclude_non_init: bool = True) -> dict[str, Any]:
        """Convert configuration to dictionary.

        Args:
            exclude_non_init: If True, exclude fields with init=False
        """
        if not exclude_non_init:
            return asdict(self)

        # Only include fields with init=True
        result = {}
        for field in fields(self):
            if field.init:
                value = getattr(self, field.name)
                # Recursively handle nested dataclasses
                if hasattr(value, "__dataclass_fields__"):
                    if hasattr(value, "to_dict"):
                        result[field.name] = value.to_dict(exclude_non_init=True)
                    else:
                        result[field.name] = asdict(value)
                else:
                    result[field.name] = (
                        asdict(value)
                        if hasattr(value, "__dataclass_fields__")
                        else value
                    )
        return result

    def save(self, file_path: str | Path, indent: int = 4) -> None:
        """Save configuration to JSON file."""
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w") as f:
            json.dump(self.to_dict(), f, indent=indent)

    def __str__(self) -> str:
        """Pretty print the configuration."""
        return pformat(self.to_dict())

    def __post_init__(self) -> None:
        """Post-initialization hook that validates the configuration.

        This method is automatically called by dataclasses after __init__.
        """
        self.validate()

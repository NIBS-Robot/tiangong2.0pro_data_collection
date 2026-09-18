from dataclasses import dataclass
from abc import ABC, abstractmethod
import draccus
import torch.nn as nn


@dataclass
class ModuleConfig(draccus.ChoiceRegistry, ABC):
    """
    Abstract base class for all module configs.
    """

    @abstractmethod
    def build(self, **kwargs) -> nn.Module:
        """
        Returns a new instance of the module using the config.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def _update_config(self, **kwargs):
        """
        Update the config with the given kwargs.
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Invalid argument: {key}")
        return self

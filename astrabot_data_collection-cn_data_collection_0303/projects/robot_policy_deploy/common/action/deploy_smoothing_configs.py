import enum
import draccus
from dataclasses import dataclass


class SmoothingMethod(str, enum.Enum):
    NONE = "none"
    RTC = "rtc"
    LIPO = "lipo"


@dataclass
class DeployActionSmoothingConfig(draccus.ChoiceRegistry):
    """
    ...
    """
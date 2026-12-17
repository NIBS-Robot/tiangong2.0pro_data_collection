"""Robot setup configuration registry for Tiangong 2 Pro."""

from robot_common.robot_setups.robot_configs import (
    SensorFeaturesConfig,
    RobotConfig,
)
from robot_common.robot_setups.robot_setup_configs import (
    RobotSetupConfig,
)
from robot_common.robot_setups.tiangong2pro.tiangong2pro_task_configs import (
    Tiangong2ProTaskConfig,
)
from robot_common.robot_setups.tiangong2pro.tiangong2pro_robot_configs import (
    Tiangong2ProArmConfig,
)
from robot_common.robot_setups.tiangong2pro.tiangong2pro_data_configs import (
    Tiangong2ProDataCfg,
)

__all__ = [
    "SensorFeaturesConfig",
    "RobotConfig",
    "RobotSetupConfig",
    "Tiangong2ProTaskConfig",
    "Tiangong2ProArmConfig",
    "Tiangong2ProDataCfg",
]

"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 18:06:30
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-11 04:11:30
FilePath: /rndcode/projects/robot_common/robot_setups/__init__.py
Description:

"""

from robot_common.robot_setups.robot_configs import (
    SensorFeaturesConfig,
    RobotConfig,
)

# Register new robot configs here.
# from robot_common.robot_setups.xarm.xarm_robot_configs import (
#     XarmWsgConfig,
#     XarmDualConfig,
#     XarmWsgJointConfig,
#     XarmMobileDualConfig,
#     XarmMobileDualMaskConfig,
#

# from robot_common.robot_setups.evt.evt_robot_configs import (
#     EVT1CArmConfig,
# )

from robot_common.robot_setups.robot_setup_configs import (
    RobotSetupConfig,
)
from robot_common.robot_setups.xarm.xarm_setup_configs import (
    # XarmWsgSetupConfig,
    XarmDualSetupConfig,
    # XarmWsgJointSetupConfig,
    XarmMobileDualSetupConfig,
    XarmMobileDualMaskSetupConfig,
)
from robot_common.robot_setups.xarm_umi.xarm_umi_setup_configs import (
    XarmUmiSetupConfig,
    # XarmUmiDeploySetupConfig,
    XarmUmiVisualOnlySetupConfig,
    XarmUmiVisualOnlyDeploySetupConfig,
    XarmUmiVisualAbsStateSetupConfig,
    XarmUmiVisualAbsStateDeploySetupConfig,
    # XarmUmiGripperObsSetupConfig,
    XarmUmiCalibrationSetupConfig,
    AstrabotSetupConfig,
)

from robot_common.robot_setups.astrabot.astrabot_task_configs import (
    AstrabotTaskConfig,
)

from robot_common.robot_setups.astrabot.astrabot_robot_configs import (
    AstrabotArmConfig,
)

from robot_common.robot_setups.astrabot.astrabot_data_configs import (
    AstrabotDataCfg,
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

from robot_common.robot_setups.sim_astrabot.sim_astrabot_task_configs import (
    SimAstrabotTaskConfig,
)
from robot_common.robot_setups.sim_astrabot.sim_astrabot_robot_configs import (
    SimAstrabotConfig,
)
from robot_common.robot_setups.sim_astrabot.sim_astrabot_data_configs import (
    SimAstrabotDataCfg,
)

from robot_common.robot_setups.franka_droid.franka_droid_setup_configs import (
    FrankaDroidSetupConfig,
)
from robot_common.robot_setups.franka_droid.franka_droid_robot_configs import (
    FrankaDroidConfig,
)
from robot_common.robot_setups.franka_droid.franka_droid_data_configs import (
    FrankaDroidDataCfg,
)

# Temp experimental configs.
from robot_common.robot_setups.xarm.experimental import *

# __all__ = [
#     "SensorFeaturesConfig",
#     "RobotConfig",
#     "XarmWsgSetupConfig",
#     "XarmDualSetupConfig",
#     # "XarmWsgJointSetupConfig",
#     "XarmMobileDualSetupConfig",
#     "XarmMobileDualMaskSetupConfig",
#     "RobotSetupConfig",
#     "XarmUmiSetupConfig",
#     "XarmUmiDeploySetupConfig",
#     "XarmUmiVisualOnlySetupConfig",
#     "XarmUmiVisualAbsStateSetupConfig",
#     "XarmUmiVisualOnlyDeploySetupConfig",
#     "XarmUmiVisualAbsStateDeploySetupConfig",
#     "XarmUmiCalibrationSetupConfig",
#     "AstrabotSetupConfig",
#     "AstrabotTaskConfig",
#     "AstrabotArmConfig",
#     "AstrabotDataCfg",
#     "SimAstrabotTaskConfig",
#     "SimAstrabotConfig",
#     "SimAstrabotDataCfg",
#     "FrankaDroidSetupConfig",
#     "FrankaDroidConfig",
#     "FrankaDroidDataCfg",
#     "XarmSingleStereoSetupConfig",
# ]

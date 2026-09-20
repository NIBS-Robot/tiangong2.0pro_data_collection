#!/bin/bash

source /opt/ros/jazzy/setup.bash

# Add /opt/openrobots for jrl-cmakemodules, pinocchio, etc.
export CMAKE_PREFIX_PATH="/opt/openrobots:$CMAKE_PREFIX_PATH"
export MAKEFLAGS="-j2"
# colcon build --parallel-workers 4 --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo --packages-skip ocs2_raisim_core ocs2_raisim_ros ocs2_legged_robot_raisim ocs2_raisim
# 注: tiangong2pro_urdf / tiangong2pro_hardware / bodyctrl_msgs 原先不在列表里,
# 导致改了 URDF 或硬件接口不会触发重编, 这里补上 (真机链路需要这三个包)。
colcon build --base-paths src --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo --packages-up-to tiangong2pro_controller_bringup astrabot_xr1_evt2_description tiangong2pro_urdf tiangong2pro_hardware bodyctrl_msgs

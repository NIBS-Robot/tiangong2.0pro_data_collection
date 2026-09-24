#!/bin/bash

source /opt/ros/jazzy/setup.bash

# Add /opt/openrobots for jrl-cmakemodules, pinocchio, etc.
# 手动安装engienpy并设置环境变量
export CMAKE_PREFIX_PATH="/opt/openrobots:$CMAKE_PREFIX_PATH"
# export MAKEFLAGS="-j4"
colcon build --base-paths src --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo --packages-up-to tiangong2pro_controller tiangong2pro_controller_bringup tiangong2pro_urdf tiangong2pro_hardware bodyctrl_msgs

#!/bin/bash

source /opt/ros/jazzy/setup.bash

# Add /opt/openrobots for jrl-cmakemodules, pinocchio, etc.
export CMAKE_PREFIX_PATH="/opt/openrobots:$CMAKE_PREFIX_PATH"
export MAKEFLAGS="-j2"
# colcon build --parallel-workers 4 --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo --packages-skip ocs2_raisim_core ocs2_raisim_ros ocs2_legged_robot_raisim ocs2_raisim
colcon build --base-paths src --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo --packages-up-to tiangong2pro_controller_bringup astrabot_xr1_evt2_description

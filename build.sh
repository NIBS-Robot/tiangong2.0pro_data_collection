#!/bin/bash

source /opt/ros/jazzy/setup.bash

# Add /opt/openrobots for jrl-cmakemodules, pinocchio, etc.
export CMAKE_PREFIX_PATH="/opt/openrobots:$CMAKE_PREFIX_PATH"
export MAKEFLAGS="-j4"
colcon build --base-paths src --parallel-workers 2 --cmake-args \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DBUILD_PYTHON_INTERFACE=OFF \
  -DGENERATE_PYTHON_STUBS=OFF \
  -DBUILD_TESTING=OFF \
  -DBUILD_ADVANCED_TESTING=OFF \
  --packages-up-to tiangong2pro_analytical_ik tiangong2pro_differential_ik tiangong2pro_urdf tiangong2pro_hardware bodyctrl_msgs astrabot_arbitration

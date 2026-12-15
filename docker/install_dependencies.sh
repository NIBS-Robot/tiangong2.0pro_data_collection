#!/usr/bin/env bash
set -euo pipefail

source /opt/ros/jazzy/setup.bash
cd /home/ws

rosdep install --ignore-src -r -y --from-paths \
  src/tiangong2pro_analytical_ik \
  src/tiangong2pro_differential_ik \
  src/tiangong2pro_urdf \
  src/tiangong2pro_hardware \
  src/bodyctrl_msgs \
  src/astrabot_arbitration \
  src/pinocchio \
  src/coal

#!/usr/bin/env bash
set -e

source /opt/ros/jazzy/setup.bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/install/setup.bash"
exec ros2 launch tiangong2pro_differential_ik \
  tiangong2pro_differential_ik.launch.py publish_enabled:=true solver:=analytical

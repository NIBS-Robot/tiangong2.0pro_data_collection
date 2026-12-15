#!/usr/bin/env bash
set -e

source /opt/ros/jazzy/setup.bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/install/setup.bash"
if ! xdpyinfo >/dev/null 2>&1; then
  echo "无法连接 DISPLAY=${DISPLAY:-<empty>}，请先启动图形会话" >&2
  exit 1
fi
exec ros2 launch tiangong2pro_differential_ik tiangong2pro_rviz.launch.py \
  controlConfig:=/home/ws/src/tiangong2pro_differential_ik/config/rviz_lqr.yaml "$@"

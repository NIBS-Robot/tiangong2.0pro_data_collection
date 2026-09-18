#!/usr/bin/env bash
set -e

exec 9>/tmp/astrabot-start-control.lock
if ! flock -n 9; then
    echo "start_control.sh: control stack is already running" >&2
    exit 1
fi

source /opt/ros/jazzy/setup.bash
source /opt/ros/astrabot/setup.bash
exec ros2 launch astrabot_hwcontrol astrabot_xr1_evt2_arm_forward_ros2_control.launch.py

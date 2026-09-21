#!/usr/bin/env bash
set -e

exec 9>/tmp/astrabot-start-control.lock
if ! flock -n 9; then
    echo "start_control.sh: control stack is already running" >&2
    exit 1
fi

source /opt/ros/jazzy/setup.bash
source ./install/setup.bash
exec ros2 launch tiangong2pro_controller_bringup real_robot.launch.py

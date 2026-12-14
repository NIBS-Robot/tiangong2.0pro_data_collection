#!/usr/bin/env bash
set -e

source /opt/ros/jazzy/setup.bash
if [ -f /home/ws/install/setup.bash ]; then
  source /home/ws/install/setup.bash
fi

exec "$@"

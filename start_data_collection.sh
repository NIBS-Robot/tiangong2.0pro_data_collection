#!/usr/bin/env bash
if [[ ${1:-} == --real ]]; then
  export TIANGONG_REAL_ARMS=1
  source /home/ws/install/setup.bash
fi
cd astrabot_data_collection-cn_data_collection_0303
source .venv/bin/activate
source /opt/ros/jazzy/setup.bash
export LD_LIBRARY_PATH="/home/ws/robot-daemon-x86-v0.1.0/lib:${LD_LIBRARY_PATH:-}"
if ldd ./robot_daemon | grep -q 'not found'; then
  echo "robot_daemon 存在缺失动态库:" >&2
  ldd ./robot_daemon | grep 'not found' >&2
  exit 1
fi
#export ROS_DOMAIN_ID=4
ulimit -n 65535
export TZ=Asia/Shanghai
cd ./projects/robot_data_collection/graph
dora run tiangong2pro_data_collection.yaml

#!/usr/bin/env bash
# Default is read-only. Motion requires --run and a separate --enable.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
case "${1:-}" in
  -h|--help)
    echo "用法: $0 [--check | --rviz | --run | --enable | --disable] [--timeout 秒]"
    echo "默认持续监视真机双臂和急停。--check 收到完整反馈后退出，--rviz 同时显示实测姿态。"
    echo "--run 启动双臂硬件和低速解析 IK，另开终端 --enable 使能，--disable 撤销输出。"
    echo "在 ROS 2 Jazzy 工作区运行，ROS_DOMAIN_ID 需与厂商 body_control 一致。"
    exit 0 ;;
esac
if [[ ! -r /opt/ros/jazzy/setup.bash || ! -r install/setup.bash ]]; then
  echo "请在已编译的 Jazzy 工作区运行，例如 docker exec -it -w /home/ws tiangong2pro_jazzy ./start_tiangong2pro_hardware.sh --check" >&2
  exit 1
fi
source /opt/ros/jazzy/setup.bash
source install/setup.bash
case "${1:-}" in
  --enable|--disable)
    [[ $# == 1 ]] || exit 2
    value=false
    if [[ $1 == --enable ]]; then value=true; fi
    exec timeout 8 ros2 service call /tiangong2pro/enable_arms std_srvs/srv/SetBool "{data: $value}"
    ;;
  --run)
    [[ $# == 1 ]] || exit 2
    exec 8>"/tmp/tiangong2pro-real-arms-${ROS_DOMAIN_ID:-0}.lock"
    flock -n 8 || { echo "双臂控制已启动" >&2; exit 1; }
    /usr/bin/python3 -u tools/tiangong_hardware_monitor.py --check
    echo "真机双臂控制启动中，默认禁止输出。等待两个控制器 active 后另开终端 --enable。"
    exec ros2 launch tiangong2pro_hardware real_arms.launch.py
    ;;
esac
exec 9>"/tmp/tiangong2pro-hardware-monitor-${ROS_DOMAIN_ID:-0}.lock"
flock -n 9 || { echo "当前 ROS 域已有硬件监视器运行" >&2; exit 1; }
echo "真机只读 | ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0} | discovery=${ROS_AUTOMATIC_DISCOVERY_RANGE:-默认}"
exec /usr/bin/python3 -u tools/tiangong_hardware_monitor.py "$@"

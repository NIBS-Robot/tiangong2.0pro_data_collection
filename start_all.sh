#!/usr/bin/env bash
# ============================================================================
# start_all.sh — 真机一键启动: 按顺序拉起各 start_*.sh (见 CLAUDE.md "Running the stack")
#
# 每步后台运行并单独写日志; 等待 DELAY 秒 (默认 3, 可用环境变量覆盖) 再起下一步。
#
# 用法:
#   ./start_all.sh              # 启动全部, Ctrl-C 一次性停掉
#   DELAY=10 ./start_all.sh     # 加大步骤间的等待
# ============================================================================
cd "$(cd "$(dirname "$0")" && pwd)"

SCRIPTS=(
  start_gripper.sh
  start_control.sh
  start_differential_ik.sh
  start_livekit.sh
  start_livekit_srv.sh
  # start_data_collection.sh
)

LOG_DIR="logs/start_all_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
PIDS=()

cleanup() {
  trap - INT TERM
  echo; echo "停止全部脚本..."
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null; done
  sleep 2
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null; done
  wait 2>/dev/null
}
trap cleanup INT TERM

for s in "${SCRIPTS[@]}"; do
  log="$LOG_DIR/${s%.sh}.log"
  echo "启动 $s   (日志: $log)"
  setsid bash "$s" >"$log" 2>&1 &
  PIDS+=($!)
  sleep "${DELAY:-3}"
done

source ./install/setup.bash

timeout 2 ros2 topic pub /waist/cmd_pos bodyctrl_msgs/msg/CmdSetMotorPosition "header:
  stamp:
    sec: 0
    nanosec: 0
  frame_id: ''
cmds:
- name: 31
  pos: 0.0
  spd: 0.1
  cur: 3.0"


timeout 2 ros2 topic pub /head/cmd_pos bodyctrl_msgs/msg/CmdSetMotorPosition "header:
  stamp:
    sec: 0
    nanosec: 0
  frame_id: ''
cmds:
- name: 1
  pos: 0.0
  spd: 0.1
  cur: 3.0"


timeout 2 ros2 topic pub /head/cmd_pos bodyctrl_msgs/msg/CmdSetMotorPosition "header:
  stamp:
    sec: 0
    nanosec: 0
  frame_id: ''
cmds:
- name: 3
  pos: 0.0
  spd: 0.1
  cur: 3.0"



echo "全部已启动, 日志目录: $LOG_DIR  (Ctrl-C 停止)"
wait
cleanup

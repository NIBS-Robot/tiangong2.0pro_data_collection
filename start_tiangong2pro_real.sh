#!/usr/bin/env bash
# ============================================================================
# start_tiangong2pro_real.sh — tiangong2pro 真机一键启动: 硬件接口 + 控制器 + LQR
#
# 与 start_tiangong2pro.sh (仿真) 的关系:
#   仿真版把 Gazebo 起起来 (gz_ros2_control 插件顺带拉起 controller_manager),
#   真机版改成直接起 controller_manager/ros2_control_node + 真机硬件接口插件。
#   其余阶段 (等控制器就绪 → 等 LQR 节点 → 可选重放) 完全一致。
#
# ★ 前置条件: 真机 SDK 必须先跑起来 (运控 x86 192.168.41.1 上的 body_control)。
#   硬件接口在拿不到 /arm/status 时**一条指令都不发** (不是发 0, 是不发) ——
#   这是故意的: 不知道机械臂当前在哪就不该发指令。激活后 5 s 还收不到就报错,
#   让 controller_manager 停下来, 不会静静地坐着。
#   上面阶段 0 的检查就是为此: 收不到 /arm/status 直接不往下走。
#
# 用法:
#   ./start_tiangong2pro_real.sh --staged     # 【首次上机先跑这个】只起硬件+控制器
#   ./start_tiangong2pro_real.sh              # 全链路: 硬件+控制器+LQR
#   ./start_tiangong2pro_real.sh --rviz       # 全链路 + RViz 看模型
#   ./start_tiangong2pro_real.sh stop         # 只清理整个栈
#
# 选项:
#   --staged             只起硬件接口+控制器, 不起 LQR。用来核对电机 ID / 关节符号
#   --no-mpc             同 --staged (兼容旧参数名)
#   --rviz               全链路并启动 RViz
#   --no-clean           启动前不清理残留进程(不推荐)
#   --control-timeout S  等待 LQR 节点超时秒数 (默认 60)
#   --replay-episode N   全链路就绪后重放数据集 episode N (可选)
#   --replay-dataset DIR 重放数据集目录
# ============================================================================

set -o pipefail

# ---------------- 默认配置 ----------------
STAGED=false
RVIZ=false
NO_CLEAN=false
CONTROL_TIMEOUT=60
REPLAY_EPISODE=""
REPLAY_DATASET=""

VENV_PY=/home/ws/venv_replay/bin/python
REPLAY_PY=/home/ws/src/replay_ee_pose.py
FW_CONTROLLER=tiangong2pro_arm_forward_position_controller
CTRL_TOPIC="/${FW_CONTROLLER}/commands"
LQR_NODE=/tiangong2pro_differential_ik

HW_PID=""
CONTROL_PID=""
REPLAY_PID=""

info()  { echo -e "\033[32m[start_real]\033[0m $*"; }
warn()  { echo -e "\033[33m[start_real]\033[0m $*"; }
err()   { echo -e "\033[31m[start_real]\033[0m $*" >&2; }

usage() { awk '/^# ============/{n++} n==1 && /^#/{sub(/^# ?/,""); print} n==2{exit}' "$0"; }

# ---------------- 参数解析 ----------------
MODE=start
for arg in "$@"; do
  case "$arg" in
    stop|help|-h|--help) MODE=$arg; break ;;
  esac
done
[ "$MODE" = help ] && { usage; exit 0; }

parse_flags() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --staged|--no-mpc)      STAGED=true; shift ;;
      --rviz)                 RVIZ=true; shift ;;
      --no-clean)             NO_CLEAN=true; shift ;;
      --control-timeout)      CONTROL_TIMEOUT=$2; shift 2 ;;
      --mpc-timeout)          CONTROL_TIMEOUT=$2; shift 2 ;;
      --replay-episode)       REPLAY_EPISODE=$2; shift 2 ;;
      --replay-dataset)       REPLAY_DATASET=$2; shift 2 ;;
      *) err "未知参数: $1"; usage; exit 1 ;;
    esac
  done
}
[ "$MODE" = start ] && parse_flags "$@"

# ---------------- 清理 ----------------
# 注意: 真机脚本绝不能去杀真机 SDK (body_control) 的进程 —— 那是机器人本体,
# 杀了机械臂会失能。这里只清理我们自己起的上位机进程。
KILL_PATTERNS=(
  'real_robot\.launch'
  'tiangong2pro_arm\.launch'
  'robot\.launch\.py'
  'tiangong2pro_mpc_node'
  'tiangong2pro_mrt_node'
  'tiangong2pro_differential_ik_node'
  'astrabot_arbitration_node'
  'controller_manager/spawner'
  'robot_state_publisher'
  'ros2_control_node'
  'replay_ee_pose\.py'
  'rviz2'
)

leftover_check() {
  pgrep -af 'ros2_control_node|tiangong2pro_mpc_node|tiangong2pro_mrt_node|tiangong2pro_differential_ik_node|astrabot_arbitration_node|replay_ee_pose\.py' 2>/dev/null
}

kill_matching() { # $1=signal $2=pattern — 按模式杀进程, 跳过脚本自身与调用链
  local sig=$1 pat=$2 pid
  for pid in $(pgrep -f "$pat" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    [ "$pid" = "$PPID" ] && continue
    if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "start_tiangong2pro_real.sh"; then
      continue
    fi
    kill "-$sig" "$pid" 2>/dev/null
  done
}

cleanup() {
  info "清理上位机残留进程 (不会碰真机 SDK)..."
  local pat
  for pat in "${KILL_PATTERNS[@]}"; do
    kill_matching TERM "$pat"
  done
  sleep 2
  if [ -n "$(leftover_check)" ]; then
    warn "仍有残留, 发送 SIGKILL..."
    for pat in "${KILL_PATTERNS[@]}"; do
      kill_matching KILL "$pat"
    done
    sleep 1
  fi
  info "清理完成"
}

if [ "$MODE" = stop ]; then
  cleanup
  exit 0
fi

# ---------------- source 工作区 ----------------
source /opt/ros/jazzy/setup.bash
source /home/ws/install/setup.bash

if ! ros2 pkg prefix tiangong2pro_differential_ik >/dev/null 2>&1; then
  err "tiangong2pro_differential_ik 不可用, 请检查工作区 source"
  exit 1
fi
if ! ros2 pkg prefix tiangong2pro_urdf >/dev/null 2>&1; then
  err "tiangong2pro_urdf 不可用 —— 先跑 ./build.sh"
  exit 1
fi
if ! ros2 pkg prefix tiangong2pro_hardware >/dev/null 2>&1; then
  err "tiangong2pro_hardware 不可用 —— 先跑 ./build.sh"
  exit 1
fi

# ---------------- 日志目录 ----------------
LOG_DIR=${LOG_DIR:-/home/ws/logs/tiangong2pro_real_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOG_DIR"
ln -sfn "$LOG_DIR" /home/ws/logs/latest_real 2>/dev/null
info "日志目录: $LOG_DIR"

trap '
  if [ -n "$REPLAY_PID" ] && kill -0 "$REPLAY_PID" 2>/dev/null; then
    echo ""; info "停止重放..."
    kill "$REPLAY_PID" 2>/dev/null; wait "$REPLAY_PID" 2>/dev/null
  fi
' INT TERM

# ---------------- 等待辅助 ----------------
wait_until() { # $1=描述 $2=超时s $3=检查命令(返回0即成功)
  local desc=$1 timeout=$2 cmd=$3 t=0
  while [ "$t" -lt "$timeout" ]; do
    if eval "$cmd"; then info "[OK] $desc (等待 ${t}s)"; return 0; fi
    sleep 3; t=$((t+3)); printf '.' >&2
  done
  printf '\n' >&2
  err "等待超时(${timeout}s): $desc"
  return 1
}

# 注: 容器内 ros2cli 没有 ros2control 插件(ros2 control 不可用), 改用 service call 查询
controllers_ready() {
  timeout 10 ros2 service call /controller_manager/list_controllers \
    controller_manager_msgs/srv/ListControllers {} 2>/dev/null \
    | grep -oE "name='[^']+', state='active'" | grep -q "$FW_CONTROLLER" &&
  timeout 10 ros2 service call /controller_manager/list_controllers \
    controller_manager_msgs/srv/ListControllers {} 2>/dev/null \
    | grep -oE "name='[^']+', state='active'" | grep -q "joint_state_broadcaster"
}

control_ready() {
  timeout 10 ros2 node list 2>/dev/null | grep -qx "$LQR_NODE"
}

status_alive() {
  timeout 10 ros2 topic echo --once /arm/status >/dev/null 2>&1
}

# ================= 主流程 =================
if [ "$NO_CLEAN" = false ]; then
  cleanup || exit 1
fi

# ---- 阶段 0: 真机 SDK 活性检查 (不通过就绝不往下走) ----
info "检查真机 SDK 是否在跑 (话题 /arm/status)..."
if ! status_alive; then
  err "收不到 /arm/status —— 真机 SDK (body_control) 没有跑, 或者网络/DDS 不通。"
  err ""
  err "排查步骤:"
  err "  1. ping 192.168.41.1        (运控 x86, 本机需配 192.168.41.xx/24, 不要用 .1/.2)"
  err "  2. ssh ubuntu@192.168.41.1 后启动: ros2 launch body_control body.launch.py"
  err "  3. ros2 topic list | grep -E 'cmd_|status'"
  err "  4. ros2 interface show bodyctrl_msgs/msg/MotorStatus"
  err "     ↑ 若字段与 src/bodyctrl_msgs/msg/MotorStatus.msg 不一致, DDS 类型哈希"
  err "       对不上, 会表现为'话题看得见但永远收不到数据'。以真机为准改 .msg。"
  exit 1
fi
info "真机 SDK 在线"

# ---- 阶段 1: 硬件接口 + 控制器 ----
if [ "$STAGED" = true ]; then
  info "启动真机硬件接口 + 控制器 (--staged: 不起 LQR)..."
else
  info "启动真机硬件接口 + 控制器..."
fi
setsid ros2 launch tiangong2pro_urdf real_robot.launch.py \
  >"$LOG_DIR/hardware.log" 2>&1 &
HW_PID=$!

sleep 2
if ! kill -0 "$HW_PID" 2>/dev/null; then
  err "硬件接口 launch 启动即退出, 日志:"
  tail -40 "$LOG_DIR/hardware.log"
  err ""
  err "若是 '激活后已超过 ... 收不到 /arm/status' —— 先起真机 SDK 再重试。"
  exit 1
fi

if [ "$STAGED" = false ]; then
  info "启动 LQR + 仲裁..."
  setsid ros2 launch tiangong2pro_differential_ik tiangong2pro_differential_ik.launch.py \
    publish_enabled:=true \
    >"$LOG_DIR/differential_ik.log" 2>&1 &
  CONTROL_PID=$!
  sleep 2
  if ! kill -0 "$CONTROL_PID" 2>/dev/null; then
    err "LQR launch 启动即退出, 日志:"
    tail -40 "$LOG_DIR/differential_ik.log"
    exit 1
  fi
fi

info "等待控制器激活 (joint_state_broadcaster + $FW_CONTROLLER)..."
if ! wait_until "控制器已激活" 90 controllers_ready; then
  err "--- hardware.log 末尾 ---"; tail -40 "$LOG_DIR/hardware.log"
  exit 1
fi
sleep 2

# ---- staged 模式到此为止 ----
if [ "$STAGED" = true ]; then
  info ""
  info "=== STAGED 模式: 硬件接口就绪, LQR 未启动 ==="
  info ""
  NUDGE="$(ros2 pkg prefix tiangong2pro_urdf 2>/dev/null)/share/tiangong2pro_urdf/scripts/nudge_joint.py"
  info "接下来核对映射 (★ 一次只动一个关节, 只动 1°):"
  info "  1. 看状态回读是否一一对应:"
  info "       ros2 topic echo /joint_states --once"
  info "       ros2 topic echo /arm/status --once    # 看 status[].name 是哪 14 个数"
  info "     ↑ status[].name 必须是 11..17 与 21..27。若不同, 改 xacro 里的"
  info "       motor_id 即可 (tiangong2pro_real_control.xacro 那张表), 不用重编。"
  info ""
  info "  2. 列出关节与当前角度 (不动):"
  info "       python3 $NUDGE --list"
  info ""
  info "  3. 单关节点动 (走 ForwardCommandController, 与 LQR 同一条路径):"
  info "       python3 $NUDGE shoulder_pitch_l_joint 1.0"
  info "     ★ 盯着真机: 动的是不是这个关节? 方向对不对?"
  info "     注意: 不要直接 ros2 topic pub /arm/cmd_pos —— 硬件接口本身就在"
  info "     每个 write() 周期 (约 200 Hz) 往那个话题发指令, 手动 pub 只会和它打架。"
  info ""
  info "  4. 复位软急停闩锁 (若触发过):"
  info "       ros2 service list | grep clear_estop"
  info "       ros2 service call <上面的名字> std_srvs/srv/Trigger {}"
  info ""
  info "日志: tail -f $LOG_DIR/hardware.log"
  info "停止: bash $0 stop"
  exit 0
fi

if [ "$RVIZ" = true ]; then
  info "启动 RViz..."
  setsid rviz2 >"$LOG_DIR/rviz.log" 2>&1 &
fi

if ! wait_until "LQR 节点 ($LQR_NODE) 就绪" "$CONTROL_TIMEOUT" control_ready; then
  err "--- differential_ik.log 末尾 ---"; tail -40 "$LOG_DIR/differential_ik.log"
  err "栈保持运行以便排查"
  exit 1
fi
sleep 2

info ""
info "=== 真机全链路已就绪 ==="
info "  硬件接口 PID $HW_PID | LQR PID $CONTROL_PID"
info "  日志: tail -f $LOG_DIR/{hardware,differential_ik}.log"
info ""
info "  ★ 上机前请确认:"
info "    - 腰部保持零位 (LQR 模型把腰/头固定在 0,"
info "      真机腰部不在本硬件接口范围内, 它动了模型就不符了)"
info "    - 手放在物理急停上"
info "    - 硬件接口是纯转发层, 不再限幅/限速。LQR 已限制关节速度和位置,"
info "      第一次跑仍请先用小目标试; 逐关节的驱动器侧限速/限流见"
info "      tiangong2pro_real_control.xacro 关节表的 spd / cur 两列。"
info ""

if [ -z "$REPLAY_EPISODE" ]; then
  info "停止: bash $0 stop"
  exit 0
fi

# ---- 阶段 3: 可选数据重放 ----
DATASET=${REPLAY_DATASET:-/home/ws/src/dataset/dataset_2026-08-11_10-35-25_pose}
if [ ! -d "$DATASET" ]; then
  err "数据集目录不存在: $DATASET"; exit 1
fi
info "开始重放: episode=$REPLAY_EPISODE dataset=$DATASET"
"$VENV_PY" "$REPLAY_PY" --episode "$REPLAY_EPISODE" --dataset "$DATASET" &
REPLAY_PID=$!
wait "$REPLAY_PID"
REPLAY_PID=""
info "重放结束, 栈保持运行。停止: bash $0 stop"
exit 0

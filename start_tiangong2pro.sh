#!/usr/bin/env bash
# ============================================================================
# start_tiangong2pro.sh — tiangong2pro 一键启动: Gazebo 仿真 + LQR + 数据集重放
#
# 启动顺序: 清理残留 → Gazebo(headless, 含 ros2_control 控制器) → LQR/仲裁
#           → 等待 LQR 节点就绪 → replay_ee_pose.py 重放末端位姿
#
# 用法(容器内):
#   bash /home/ws/start_tiangong2pro.sh                  # episode 0, 重放完栈保持运行
#   bash /home/ws/start_tiangong2pro.sh --episode 1 --speed 0.5
#   bash /home/ws/start_tiangong2pro.sh --no-replay      # 只起仿真+LQR
#   bash /home/ws/start_tiangong2pro.sh stop             # 只清理整个栈
#
# 从 host 启动:
#   docker exec -it tiangong2pro_jazzy bash /home/ws/start_tiangong2pro.sh --episode 0
#
# 选项:
#   --episode N          重放 episode 编号 (默认 0)
#   --speed X            重放速度倍率 (默认 1.0)
#   --dataset DIR        数据集目录 (默认 dataset_2026-08-11_10-35-25_pose)
#   --loop               循环重放, Ctrl-C 停止(栈保持运行)
#   --no-replay          不重放, 只启动仿真+LQR
#   --no-clean           启动前不清理残留进程(不推荐)
#   --shutdown-on-exit   重放结束后关闭整个栈 (默认保持运行, 便于继续调试)
#   --gui                非 headless 模式 (容器内无 GL 会报 failed to create drawable)
#   --control-timeout S  等待 LQR 节点超时秒数 (默认 60)
# ============================================================================

set -o pipefail

# ---------------- 默认配置 ----------------
EPISODE=0
SPEED=1.0
DATASET=""
LOOP=false
NO_REPLAY=false
NO_CLEAN=false
SHUTDOWN_ON_EXIT=false
HEADLESS=true
CONTROL_TIMEOUT=60

DEFAULT_DATASET=/home/ws/src/dataset/dataset_2026-08-11_10-35-25_pose
REPLAY_PY=/home/ws/src/replay_ee_pose.py
VENV_PY=/home/ws/venv_replay/bin/python
FW_CONTROLLER=tiangong2pro_arm_forward_position_controller
LQR_NODE=/tiangong2pro_differential_ik

GZ_PID=""
CONTROL_PID=""
REPLAY_PID=""

info()  { echo -e "\033[32m[start_ti]\033[0m $*"; }
warn()  { echo -e "\033[33m[start_ti]\033[0m $*"; }
err()   { echo -e "\033[31m[start_ti]\033[0m $*" >&2; }

usage() { awk '/^# ============/{n++} n==1 && /^#/{sub(/^# ?/,""); print} n==2{exit}' "$0"; }

# ---------------- 参数解析 ----------------
MODE=start
for arg in "$@"; do
  case "$arg" in
    stop|help|-h|--help) MODE=$arg; break ;;
  esac
done

if [ "$MODE" = help ]; then usage; exit 0; fi

parse_flags() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --episode) EPISODE=$2; shift 2 ;;
      --speed)   SPEED=$2; shift 2 ;;
      --dataset) DATASET=$2; shift 2 ;;
      --control-timeout) CONTROL_TIMEOUT=$2; shift 2 ;;
      --mpc-timeout) CONTROL_TIMEOUT=$2; shift 2 ;;
      --loop) LOOP=true; shift ;;
      --no-replay) NO_REPLAY=true; shift ;;
      --no-clean) NO_CLEAN=true; shift ;;
      --shutdown-on-exit) SHUTDOWN_ON_EXIT=true; shift ;;
      --gui) HEADLESS=false; shift ;;
      *) err "未知参数: $1"; usage; exit 1 ;;
    esac
  done
}
[ "$MODE" = start ] && parse_flags "$@"

# ---------------- 清理 ----------------
KILL_PATTERNS=(
  'replay_ee_pose\.py'
  'tiangong2pro_arm\.launch'
  'gz_sim\.launch'
  'robot\.launch\.py'
  'tiangong2pro_mpc_node'
  'tiangong2pro_mrt_node'
  'tiangong2pro_differential_ik_node'
  'astrabot_arbitration_node'
  'controller_manager/spawner'
  'robot_state_publisher'
  'ros_gz_bridge'
  'parameter_bridge'
  'ros_gz_sim'
  'gz-sim-server'
  'gz-sim-gui'
  'gz sim'
)

leftover_check() {
  pgrep -af 'gz sim|gz-sim-server|gz-sim-gui|tiangong2pro_mpc_node|tiangong2pro_mrt_node|tiangong2pro_differential_ik_node|astrabot_arbitration_node|replay_ee_pose\.py' 2>/dev/null
}

kill_matching() { # $1=signal $2=pattern — 按模式杀进程, 跳过脚本自身与调用链
  local sig=$1 pat=$2 pid
  for pid in $(pgrep -f "$pat" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    [ "$pid" = "$PPID" ] && continue
    # 调用链 (docker exec / 外层 bash) 的 cmdline 含脚本名, 不杀
    if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "start_tiangong2pro.sh"; then
      continue
    fi
    kill "-$sig" "$pid" 2>/dev/null
  done
}

cleanup() {
  info "清理残留进程..."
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
  local left
  left=$(leftover_check)
  if [ -n "$left" ]; then
    err "清理失败, 仍存活:
$left
建议直接重启容器: docker restart tiangong2pro_jazzy"
    return 1
  fi
  info "残留已清理干净"
  return 0
}

if [ "$MODE" = stop ]; then
  if cleanup; then exit 0; else exit 1; fi
fi

# ---------------- 环境检查 ----------------
info "检查环境..."
[ -f /opt/ros/jazzy/setup.bash ] || { err "找不到 /opt/ros/jazzy/setup.bash — 请在 tiangong2pro_jazzy 容器内运行"; exit 1; }
[ -f /home/ws/install/setup.bash ] || { err "工作区 /home/ws/install 不存在 — 请先运行 build.sh 构建"; exit 1; }
if [ "$NO_REPLAY" = false ]; then
  [ -x "$VENV_PY" ] || { err "找不到 $VENV_PY"; exit 1; }
  [ -f "$REPLAY_PY" ] || { err "找不到 $REPLAY_PY"; exit 1; }
fi

if [ -z "$DATASET" ]; then DATASET=$DEFAULT_DATASET; fi
if [ "$NO_REPLAY" = false ] && [ ! -d "$DATASET" ]; then
  err "数据集目录不存在: $DATASET
可用数据集:"
  ls -d /home/ws/src/dataset/*/ 2>/dev/null | sed 's/^/  /'
  exit 1
fi

# ---------------- source 工作区 (顺序: ros → 主工作区) ----------------
source /opt/ros/jazzy/setup.bash
source /home/ws/install/setup.bash

if ! ros2 pkg prefix gz_ros2_control >/dev/null 2>&1; then
  err "缺少 Gazebo ros2_control 插件：ros-jazzy-gz-ros2-control"
  exit 1
fi
if [ "$HEADLESS" = false ] && ! xdpyinfo >/dev/null 2>&1; then
  err "DISPLAY=${DISPLAY:-<empty>} 无法连接 X Server"
  err "请从 ./start_docker.sh gui-web 进入 noVNC 会话，或去掉 --gui 使用 headless"
  exit 1
fi

if ! ros2 pkg prefix tiangong2pro_differential_ik >/dev/null 2>&1; then
  err "tiangong2pro_differential_ik 不可用, 请检查工作区 source"
  exit 1
fi

# ---------------- 日志目录 ----------------
LOG_DIR=${LOG_DIR:-/home/ws/logs/tiangong2pro_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOG_DIR"
ln -sfn "$LOG_DIR" /home/ws/logs/latest 2>/dev/null
info "日志目录: $LOG_DIR"

# Ctrl-C: 停掉前台重放; 默认保持栈运行, --shutdown-on-exit 时全部关闭
trap '
  if [ -n "$REPLAY_PID" ] && kill -0 "$REPLAY_PID" 2>/dev/null; then
    echo ""; info "停止重放..."
    kill "$REPLAY_PID" 2>/dev/null; wait "$REPLAY_PID" 2>/dev/null
  fi
  if [ "$SHUTDOWN_ON_EXIT" = true ]; then cleanup; fi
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

# ================= 主流程 =================
if [ "$NO_CLEAN" = false ]; then
  cleanup || exit 1
fi

# ---- 阶段 1: Gazebo 仿真 ----
info "启动 Gazebo 仿真 (headless=$HEADLESS)..."
setsid ros2 launch tiangong2pro_urdf gz_sim.launch.py headless:=$HEADLESS \
  >"$LOG_DIR/gazebo.log" 2>&1 &
GZ_PID=$!

sleep 2
if ! kill -0 "$GZ_PID" 2>/dev/null; then
  err "Gazebo launch 启动即退出, 日志:"
  tail -30 "$LOG_DIR/gazebo.log"
  exit 1
fi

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

info "等待控制器激活 (joint_state_broadcaster + $FW_CONTROLLER)..."
if ! wait_until "控制器已激活" 90 controllers_ready; then
  err "--- gazebo.log 末尾 ---"; tail -30 "$LOG_DIR/gazebo.log"
  exit 1
fi
sleep 2

if ! wait_until "LQR 节点 ($LQR_NODE) 就绪" "$CONTROL_TIMEOUT" control_ready; then
  err "--- differential_ik.log 末尾 ---"; tail -40 "$LOG_DIR/differential_ik.log"
  err "栈保持运行以便排查; 重放未开始"
  exit 1
fi
sleep 2

# ---- 阶段 3: 数据重放 ----
if [ "$NO_REPLAY" = true ]; then
  info "仿真+LQR 已就绪并保持运行 (Gazebo PID $GZ_PID, LQR PID $CONTROL_PID)"
  info "手动重放: $VENV_PY $REPLAY_PY --episode N --dataset <数据集目录>"
  info "停止栈:   bash $0 stop"
  exit 0
fi

info "开始重放: episode=$EPISODE speed=$SPEED loop=$LOOP"
info "  数据集: $DATASET"
info "  观察链路: ros2 topic echo /reference/cmd | ros2 topic hz ${FW_CONTROLLER}/commands"

# 估算重放时长: 回零 2s + 帧数/15Hz/speed + 30s 缓冲 (replay 脚本播完不退出, 需超时收尾)
REPLAY_WAIT=$("$VENV_PY" - "$DATASET" "$EPISODE" "$SPEED" <<'PYEOF' 2>/dev/null || echo 600
import sys, pandas as pd
ds, ep, sp = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
try:
    df = pd.read_parquet(f"{ds}/data/chunk-000/episode_{ep:06d}.parquet")
    print(int(2 + len(df)/15.0/sp + 30))
except Exception:
    print(600)
PYEOF
)
info "  预计最长 ${REPLAY_WAIT}s (播完后自动收尾)"

REPLAY_CMD=("$VENV_PY" "$REPLAY_PY" --episode "$EPISODE" --speed "$SPEED" --dataset "$DATASET")
[ "$LOOP" = true ] && REPLAY_CMD+=(--loop)

"${REPLAY_CMD[@]}" &
REPLAY_PID=$!

# loop 模式等 Ctrl-C; 单次模式等进程退出或超时(replay 播完不自退)
if [ "$LOOP" = true ]; then
  wait "$REPLAY_PID"; REPLAY_RC=$?
else
  WAIT_COUNT=0
  while kill -0 "$REPLAY_PID" 2>/dev/null && [ "$WAIT_COUNT" -lt "$REPLAY_WAIT" ]; do
    sleep 5; WAIT_COUNT=$((WAIT_COUNT+5))
  done
  if kill -0 "$REPLAY_PID" 2>/dev/null; then
    info "重放时间窗结束, 停止重放进程"
    kill "$REPLAY_PID" 2>/dev/null
    sleep 3
    kill -9 "$REPLAY_PID" 2>/dev/null
    REPLAY_RC=0
  else
    wait "$REPLAY_PID"; REPLAY_RC=$?
  fi
fi
REPLAY_PID=""

if [ "$REPLAY_RC" -eq 0 ]; then
  info "重放完成"
else
  warn "重放退出 (code=$REPLAY_RC), 详见上方输出"
fi

if [ "$SHUTDOWN_ON_EXIT" = true ]; then
  info "关闭整个栈..."
  cleanup
else
  info "仿真+LQR 栈保持运行 (Gazebo PID $GZ_PID, LQR PID $CONTROL_PID)"
  info "  日志: tail -f $LOG_DIR/{gazebo,differential_ik}.log"
  info "  停止: bash $0 stop"
fi
exit 0

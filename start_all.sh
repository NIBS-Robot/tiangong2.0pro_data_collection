#!/usr/bin/env bash
#
# 按顺序启动真机全链路 (每步单独落盘日志):
#
#   1. start_gripper.sh          dex1 夹爪控制器
#   2. start_control.sh          真机硬件接口 + 控制器
#   3. start_mpc.sh              MPC / MRT / 仲裁
#   4. start_livekit.sh          livekit-server (信令 :7882)
#   5. start_livekit_srv.sh      头显 token 服务 (:5000)
#   6. start_data_collection.sh  dora 数据采集 graph
#
# 日志: logs/start_all_<时间戳>/<序号>-<名字>.log, 另有 latest 软链接,
#       调度器自身的输出在 launcher.log。
#
# 用法:
#   ./start_all.sh                 # 按上面顺序启动 (前 5 个常驻)
#   ./start_all.sh stop            # 停止本次启动及残留链路
#   ./start_all.sh logs            # tail -f 全部日志
#   ./start_all.sh status          # 端口 + 关键进程
#   ./start_all.sh --skip-precheck # 跳过 /arm/status 预检查
#   ./start_all.sh --help
#
# 环境变量:
#   LOG_DIR                      覆盖日志根目录 (默认 <仓库>/logs)
#   START_ALL_REPO               覆盖仓库根目录
#   GRIPPER_TIMEOUT / CONTROL_TIMEOUT / MPC_TIMEOUT / LIVEKIT_TIMEOUT  就绪等待秒数
#
# ★ 安全顺序说明 (见 CLAUDE.md / real_robot.launch.py 头部注释):
#   真机硬件接口不做 arming —— 激活后第一个 write() 就按 command interface
#   的初值下发。文档给出的硬性顺序是 "MPC/MRT 先就绪并把参考置为当前位姿,
#   再激活硬件接口", 否则机械臂会朝控制器初值跳。
#   本脚本严格按用户给定的顺序执行 (夹爪 -> 控制 -> MPC), 只负责日志、就绪
#   等待与进程管理。若要把安全放在第一位, 请改用官方脚本:
#       ./start_tiangong2pro_real.sh    # MPC 就绪后才激活硬件接口 + /arm/status 预检查
#

set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO="${START_ALL_REPO:-$SCRIPT_DIR}"
cd "$REPO" || { echo "无法进入仓库目录: $REPO" >&2; exit 1; }

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
LOG_ROOT="${LOG_DIR:-$REPO/logs}"
LOG_DIR="$LOG_ROOT/start_all_$RUN_TAG"
LOCK_FILE="/tmp/astrabot-start-all.lock"

CONTROL_TIMEOUT="${CONTROL_TIMEOUT:-60}"
MPC_TIMEOUT="${MPC_TIMEOUT:-180}"
GRIPPER_TIMEOUT="${GRIPPER_TIMEOUT:-30}"
LIVEKIT_TIMEOUT="${LIVEKIT_TIMEOUT:-20}"

SKIP_PRECHECK=false
ALLOW_CONCURRENT=false

# 运行期数据 (名字与 PID 一一对应, 位置对应)
PIDS=""
NAMES=""

c_reset=''; c_bold=''; c_dim=''; c_red=''; c_grn=''; c_yel=''; c_cya=''
if [ -t 1 ]; then
    c_reset=$'\033[0m'; c_bold=$'\033[1m'; c_dim=$'\033[2m'
    c_red=$'\033[31m'; c_grn=$'\033[32m'; c_yel=$'\033[33m'; c_cya=$'\033[36m'
fi

say()  { printf '%s[%s]%s %s\n' "$c_cya" "$(date +%H:%M:%S)" "$c_reset" "$*"; }
ok()   { printf '%s[%s] OK   %s%s\n' "$c_grn" "$(date +%H:%M:%S)" "$*" "$c_reset"; }
warn() { printf '%s[%s] WARN %s%s\n' "$c_yel" "$(date +%H:%M:%S)" "$*" "$c_reset" >&2; }
err()  { printf '%s[%s] ERR  %s%s\n' "$c_red" "$(date +%H:%M:%S)" "$*" "$c_reset" >&2; }

usage() {
    sed -n '3,35p' "$SCRIPT_PATH" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage 0 ;;
        --skip-precheck)   SKIP_PRECHECK=true ;;
        --allow-concurrent) ALLOW_CONCURRENT=true ;;
        -*) err "未知参数: $1"; usage 1 ;;
        *) break ;;
    esac
    shift
done

SUBCMD="${1:-start}"
case "$SUBCMD" in
    start|stop|logs|status) ;;
    *) err "未知子命令: $SUBCMD"; usage 1 ;;
esac

# ======================================================================
# 环境
# ======================================================================
ROS_OK=true
if [ -f /opt/ros/jazzy/setup.bash ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/ros/jazzy/setup.bash
    set -u
else
    warn "找不到 /opt/ros/jazzy/setup.bash, 就绪检查会失败"
    ROS_OK=false
fi

if [ -f "$REPO/install/setup.bash" ]; then
    set +u
    # shellcheck disable=SC1091
    source "$REPO/install/setup.bash"
    set -u
else
    warn "$REPO/install/setup.bash 不存在 —— 先跑 ./build.sh"
    ROS_OK=false
fi

# ======================================================================
# 进程与日志工具
# ======================================================================
register_pid() { PIDS="$PIDS $1"; NAMES="$NAMES $2"; }

pid_of() {  # $1=名字 -> pid
    local want="$1" n i=0
    for n in $NAMES; do
        i=$((i + 1))
        if [ "$n" = "$want" ]; then
            set -- $PIDS
            eval "printf '%s' \"\${$i}\""
            return 0
        fi
    done
    return 1
}

kill_tree() {  # $1=pid $2=信号名; 先杀进程组, 组不存在时退回单进程
    kill "-$2" -- "-$1" 2>/dev/null || kill "-$2" "$1" 2>/dev/null || true
}

launch_step() {  # $1=名字 $2=脚本 $3=日志  [env KEY=VAL ...]  打印 pid
    local name="$1" script="$2" log="$3"
    shift 3
    mkdir -p "$(dirname "$log")"
    : >"$log"
    env "$@" setsid bash "./$script" >>"$log" 2>&1 &
    local pid=$!
    register_pid "$pid" "$name"
    printf '%s' "$pid"
}

step_alive() {  # $1=名字; 进程已退出时打印日志尾部
    local name="$1" pid
    pid="$(pid_of "$name" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        return 0
    fi
    err "$name 启动后立即退出, 日志末尾:"
    tail -n 30 "$LOG_DIR/$name.log" 2>/dev/null || true
    return 1
}

wait_until() {  # $1=描述 $2=超时秒 $3=检查命令(字符串)
    local desc="$1" timeout="$2" cmd="$3" t=0
    while [ "$t" -lt "$timeout" ]; do
        if eval "$cmd" >/dev/null 2>&1; then
            ok "$desc"
            return 0
        fi
        sleep 3
        t=$((t + 3))
    done
    return 1
}

active_controllers() {
    timeout 10 ros2 service call /controller_manager/list_controllers \
        controller_manager_msgs/srv/ListControllers "{}" 2>/dev/null \
        | grep -oE "name='[^']+', state='active'" || true
}

control_ready() {
    local a
    a="$(active_controllers)"
    printf '%s\n' "$a" | grep -q "tiangong2pro_arm_forward_position_controller" &&
        printf '%s\n' "$a" | grep -q "joint_state_broadcaster"
}

policy_ready() { timeout 10 ros2 topic echo --once /mobile_manipulator_mpc_policy >/dev/null 2>&1; }
status_alive() { timeout 10 ros2 topic echo --once /arm/status >/dev/null 2>&1; }
topic_ready()  { timeout 10 ros2 topic list 2>/dev/null | grep -qF "$1"; }
token_ready()  { curl -sS -o /dev/null "http://127.0.0.1:5000/"; }   # 404/405 也算端口已监听
signal_ready() { curl -sS -o /dev/null "http://127.0.0.1:7882/"; }

show_tail() {  # $1=名字 [行数]
    local f="$LOG_DIR/$1.log"
    [ -f "$f" ] || { warn "没有日志: $f"; return 0; }
    printf '\n%s=== %s (末尾 %s 行) ===%s\n' "$c_dim" "$f" "${2:-30}" "$c_reset" >&2
    tail -n "${2:-30}" "$f" >&2
}

# ======================================================================
# 停止 / 日志 / 状态
# ======================================================================
STOP_PATTERN='ros2 launch|dora run|livekit-server|livekit_server\.py|dex1_gripper_controller'

do_stop() {
    if ! pgrep -f "$STOP_PATTERN" >/dev/null 2>&1; then
        say "没有匹配 '$STOP_PATTERN' 的进程"
        return 0
    fi

    local sig i grace
    # 先 SIGINT (等价 Ctrl-C, 让 ROS/dora 走优雅退出); 不退再升级信号。
    # 注意: 以后台任务方式启动的子进程会把 SIGINT 置为 SIG_IGN, 所以必须有升级。
    for sig in INT TERM KILL; do
        case "$sig" in
            INT)  grace=8 ;;   # ROS 2 launch 收到 Ctrl-C 后要停节点, 给足时间
            TERM) grace=5 ;;
            KILL) grace=3 ;;
        esac
        say "发送 SIG$sig ..."
        pkill "-$sig" -f "$STOP_PATTERN" 2>/dev/null || true
        for i in $(seq 1 "$grace"); do
            pgrep -f "$STOP_PATTERN" >/dev/null 2>&1 || { ok "已全部停止"; return 0; }
            sleep 1
        done
        if [ "$sig" != KILL ]; then
            warn "仍有残留进程, 升级信号:"
            pgrep -af "$STOP_PATTERN" | sed 's/^/    /' >&2 || true
        fi
    done

    if pgrep -f "$STOP_PATTERN" >/dev/null 2>&1; then
        err "SIGKILL 后仍有残留进程:"
        pgrep -af "$STOP_PATTERN" | sed 's/^/    /' >&2 || true
        return 1
    fi
    ok "已全部停止"
    return 0
}

show_logs() {
    local d
    if [ -L "$LOG_ROOT/latest" ]; then
        d="$(readlink -f "$LOG_ROOT/latest")"
    else
        d="$LOG_DIR"
    fi
    [ -d "$d" ] || { err "还没有日志目录"; exit 1; }
    say "tail -f $d"
    tail -n 20 -F "$d"/*.log
}

show_status() {
    if [ -L "$LOG_ROOT/latest" ]; then
        say "最新一次启动: $(readlink -f "$LOG_ROOT/latest")"
    fi
    printf '\n%s监听端口 (5000/7881/7882):%s\n' "$c_bold" "$c_reset"
    ss -ltnp 2>/dev/null | grep -E ':(5000|7881|7882)\b' || echo "  (未监听)"
    printf '\n%s关键进程:%s\n' "$c_bold" "$c_reset"
    pgrep -af "$STOP_PATTERN" | sed 's/^/  /' || echo "  (无)"
}

case "$SUBCMD" in
    stop)   do_stop; exit $? ;;
    logs)   show_logs ;;
    status) show_status; exit 0 ;;
esac

# ======================================================================
# 启动
# ======================================================================
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    if [ "$ALLOW_CONCURRENT" = true ]; then
        warn "已有 start_all.sh 在运行 (--allow-concurrent, 继续)"
    else
        err "已有 start_all.sh 在运行 (锁: $LOCK_FILE); 要强开请加 --allow-concurrent"
        exit 1
    fi
fi

mkdir -p "$LOG_DIR"
ln -sfn "$LOG_DIR" "$LOG_ROOT/latest"
LAUNCHER_LOG="$LOG_DIR/launcher.log"
exec > >(tee -a "$LAUNCHER_LOG") 2>&1

printf '%s================================================================%s\n' "$c_bold" "$c_reset"
printf '%s  start_all.sh   %s%s\n' "$c_bold" "$(date '+%F %T %Z')" "$c_reset"
printf '  仓库: %s\n  日志: %s\n' "$REPO" "$LOG_DIR"
printf '%s================================================================%s\n' "$c_bold" "$c_reset"

if [ "$ROS_OK" != true ]; then
    err "ROS 2 环境 (jazzy 或工作区 install) 不可用, 无法做就绪检查"
    exit 1
fi

if ros2 pkg prefix tiangong2pro_controller_bringup >/dev/null 2>&1; then
    ok "找到 tiangong2pro_controller_bringup"
else
    err "tiangong2pro_controller_bringup 不可用 —— 先 ./build.sh 并确认 install/setup.bash"
    exit 1
fi

if [ "$SKIP_PRECHECK" = true ]; then
    warn "跳过 /arm/status 预检查 (--skip-precheck)"
else
    say "预检查: 真机 SDK 话题 /arm/status ..."
    PC_OUT="$(mktemp)"
    if timeout 10 ros2 topic echo --once /arm/status >/dev/null 2>"$PC_OUT"; then
        ok "真机 SDK 在线"
    else
        err "收不到 /arm/status —— 真机 SDK (body_control) 没跑, 或网络/DDS 不通"
        cat "$PC_OUT" >&2
        err ""
        err "  1. ping 192.168.41.1        (本机需配 192.168.41.xx/24, 不要用 .1/.2)"
        err "  2. ssh ubuntu@192.168.41.1 后启动: ros2 launch body_control body.launch.py"
        err "  3. ros2 topic list | grep -E 'cmd_|status'"
        err "  4. ros2 interface show bodyctrl_msgs/msg/MotorStatus  (字段不一致会导致"
        err "     话题可见但永远收不到数据)"
        err ""
        err "确认环境无问题后可加 --skip-precheck 跳过本检查。"
        rm -f "$PC_OUT"
        exit 1
    fi
    rm -f "$PC_OUT"
fi

trap 'rc=$?; [ "$rc" -ne 0 ] && [ "$rc" -ne 130 ] && [ "$rc" -ne 143 ] && err "启动中断 (rc=$rc); 用 ./start_all.sh stop 清理残留"; exit "$rc"' EXIT
trap 'say "收到 SIGINT, 停止已启动的进程..."; do_stop || true; exit 130' INT
trap 'say "收到 SIGTERM, 停止已启动的进程..."; do_stop || true; exit 143' TERM

# ---------------- 阶段 1: 夹爪 ---------------- #
say "阶段 1/6: 夹爪控制器 (start_gripper.sh)"
launch_step 1-gripper start_gripper.sh "$LOG_DIR/1-gripper.log" >/dev/null
sleep 4
step_alive 1-gripper || { do_stop || true; exit 1; }
if ! wait_until "夹爪状态话题已发布" "$GRIPPER_TIMEOUT" "topic_ready /left_gripper_controller/states"; then
    warn "等不到 /left_gripper_controller/states (${GRIPPER_TIMEOUT}s) —— 可能没接串口/设备未识别"
    show_tail 1-gripper 20
fi

# ---------------- 阶段 2: 硬件接口 + 控制器 ---------------- #
say "阶段 2/6: 真机硬件接口 + 控制器 (start_control.sh)"
launch_step 2-control start_control.sh "$LOG_DIR/2-control.log" >/dev/null
sleep 5
step_alive 2-control || { do_stop || true; exit 1; }
if ! wait_until "控制器已激活 (forward_position + joint_state_broadcaster)" \
        "$CONTROL_TIMEOUT" control_ready; then
    err "等待控制器激活超时 (${CONTROL_TIMEOUT}s)"
    show_tail 2-control 40
    err "若日志出现 '收不到 /arm/status' —— 先起真机 SDK 再重试。"
    do_stop || true
    exit 1
fi

# ---------------- 阶段 3: MPC / MRT ---------------- #
say "阶段 3/6: MPC/MRT/仲裁 (start_mpc.sh; 首次运行 CppAd 编译较慢, 最多等 ${MPC_TIMEOUT}s)"
launch_step 3-mpc start_mpc.sh "$LOG_DIR/3-mpc.log" >/dev/null
sleep 5
step_alive 3-mpc || { do_stop || true; exit 1; }
if ! wait_until "MPC policy 已发布 (/mobile_manipulator_mpc_policy)" "$MPC_TIMEOUT" policy_ready; then
    err "等待 MPC policy 超时 (${MPC_TIMEOUT}s)"
    show_tail 3-mpc 40
    do_stop || true
    exit 1
fi
sleep 2
warn "硬件接口先于 MPC 激活 (按指定顺序) —— 上机前清空机械臂周围, 并确认没有"
warn "出现朝控制器初值的跳变 (详见脚本头部 '安全顺序说明')。"

# ---------------- 阶段 4/5: LiveKit ---------------- #
say "阶段 4/6: LiveKit 信令服务 (start_livekit.sh, :7882)"
launch_step 4-livekit start_livekit.sh "$LOG_DIR/4-livekit.log" >/dev/null
sleep 3
step_alive 4-livekit || { do_stop || true; exit 1; }
wait_until "LiveKit 信令口 :7882 已监听" "$LIVEKIT_TIMEOUT" signal_ready \
    || { warn "等不到 :7882"; show_tail 4-livekit 20; }

say "阶段 5/6: 头显 token 服务 (start_livekit_srv.sh, :5000)"
launch_step 5-livekit-srv start_livekit_srv.sh "$LOG_DIR/5-livekit-srv.log" >/dev/null
sleep 3
step_alive 5-livekit-srv || { do_stop || true; exit 1; }
wait_until "token 服务 :5000 已监听" "$LIVEKIT_TIMEOUT" token_ready \
    || { warn "等不到 :5000"; show_tail 5-livekit-srv 20; }

# ---------------- 阶段 6: 数据采集 ---------------- #
say "阶段 6/6: 数据采集 dora graph (start_data_collection.sh, 常驻)"
say "  日志: $LOG_DIR/6-data-collection.log   (Ctrl-C 停止全部)"
launch_step 6-data-collection start_data_collection.sh "$LOG_DIR/6-data-collection.log" >/dev/null
sleep 3
if ! step_alive 6-data-collection; then
    do_stop || true
    exit 1
fi

ok "全链路已启动"
printf '\n%s服务 / PID / 日志%s\n' "$c_bold" "$c_reset"
printf '  %-18s %-8s %s\n' 1-gripper         "$(pid_of 1-gripper)"         "$LOG_DIR/1-gripper.log"
printf '  %-18s %-8s %s\n' 2-control         "$(pid_of 2-control)"         "$LOG_DIR/2-control.log"
printf '  %-18s %-8s %s\n' 3-mpc             "$(pid_of 3-mpc)"             "$LOG_DIR/3-mpc.log"
printf '  %-18s %-8s %s\n' 4-livekit         "$(pid_of 4-livekit)"         "$LOG_DIR/4-livekit.log"
printf '  %-18s %-8s %s\n' 5-livekit-srv     "$(pid_of 5-livekit-srv)"     "$LOG_DIR/5-livekit-srv.log"
printf '  %-18s %-8s %s\n' 6-data-collection "$(pid_of 6-data-collection)" "$LOG_DIR/6-data-collection.log"
printf '\n'
say "跟踪日志: ./start_all.sh logs"
say "查看状态: ./start_all.sh status"
say "全部停止: ./start_all.sh stop    (或在本终端按 Ctrl-C)"
printf '\n'

# 前台等待: 任一常驻服务退出就收尾 (Ctrl-C / TERM 由 trap 处理)
while true; do
    for n in 2-control 3-mpc 4-livekit 5-livekit-srv 6-data-collection; do
        p="$(pid_of "$n" 2>/dev/null || true)"
        if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null; then
            err "$n (PID $p) 已退出"
            show_tail "$n" 30
            warn "停止其余进程..."
            do_stop || true
            exit 1
        fi
    done
    sleep 5
done

# 天工 2.0 Pro 双臂遥操作与数据采集

本仓库使用 ROS 2 Jazzy 控制双臂，通过 LiveKit 和 Dora 接收 Quest 实体手柄输入。RViz 支持统一臂角解析 IK 和 LQR 两种模式。下面以 **Linux x86_64、Docker Compose、X11 桌面和 RViz 模拟关节反馈** 为例。

- 首次部署请从[安装与编译](#安装与编译)开始，已有环境直接看[日常启动](#日常启动)。
- 只看机器人模型和控制节点时，启动 RViz 即可。使用实体手柄时需要四个进程组。
- **当前图可以遥操作，但三路摄像头未接入，录制缓冲区仍要求图像。** 正式采集前请先看[数据录制限制](#数据录制限制)。
- 本文的仿真流程不启动真机驱动。请勿在同一 ROS 域同时运行 RViz 模拟反馈和真机控制，也不要同时启动两套手臂控制器。

## 安装与编译

### 1. 准备宿主机

安装 Docker Engine 和 Compose v2 插件，确认当前账户能访问 Docker。在已登录图形桌面的终端进入仓库根目录。Ubuntu/Debian 可用以下命令准备 X11 工具。

```bash
docker version
docker compose version
sudo apt-get update
sudo apt-get install -y x11-xserver-utils x11-utils
echo "$DISPLAY"
xdpyinfo >/dev/null
```

[Compose 配置](docker-compose.yml) 使用宿主机网络和 IPC，将仓库挂载为容器内的 `/home/ws`。服务名是 `ros2`，容器名是 `tiangong2pro_jazzy`。选用与真机不同的 ROS 域。下文统一用 71，所有 ROS 进程只在本机发现彼此，Quest 仍通过局域网连接 LiveKit。

```bash
# 宿主机，仓库根目录
export ROS_DOMAIN_ID=71
bash start_docker.sh
```

脚本会给本机 root 授予 X11 访问权限、构建镜像、启动容器并进入 Bash。首次构建需要联网。[Dockerfile](docker/Dockerfile) 已包含 ROS 2 Jazzy Desktop、RViz、colcon、OctoMap、diagnostic_updater 和 LiveKit Server。容器内的 build、install、log 和采集目录会保留在宿主机仓库中。

### 2. 安装 ROS 依赖并编译

以下命令在容器中执行。首次部署使用干净工作区，不要混用宿主机其他 ROS 发行版的编译产物。

```bash
cd /home/ws
source /opt/ros/jazzy/setup.bash
apt-get update
apt-get install -y x11-utils python3-venv
rosdep update
rosdep install --ignore-src -y --from-paths src --skip-keys eigenpy
bash build.sh
source install/setup.bash
ros2 pkg prefix tiangong2pro_analytical_ik
ros2 pkg executables tiangong2pro_differential_ik
```

[build.sh](build.sh) 构建控制器、仲裁、硬件接口、消息和模型包以及 Pinocchio、Coal。仅使用 C++ 绑定，故跳过 eigenpy。解析 IK 需要 Eigen 3.4。上面直接执行 rosdep，避免当前 `install_dependencies` 包装脚本在 `set -u` 下加载 Jazzy 时遇到未定义的 `AMENT_TRACE_SETUP_FILES`。

Pinocchio 已带 `cmake/base.cmake`。Coal 如果找不到 jrl-cmakemodules，会尝试从 GitHub 获取。离线构建前请提供可用的本地模块目录。只有目标目录不存在时才需要手动克隆，例如在容器仓库根目录执行：

```bash
test -e src/coal/cmake || git clone https://github.com/jrl-umi3218/jrl-cmakemodules.git src/coal/cmake
```

### 3. 安装 VR 与采集依赖

只运行 RViz 可跳过此节。容器使用系统 Python 3.12，以便加载 Jazzy 的 rclpy。镜像没有预装 uv。下面在容器中为 uv 建立独立工具环境，再按[采集工程依赖](astrabot_data_collection-cn_data_collection_0303/pyproject.toml)安装。首次解析会下载 Git 依赖及较大的 PyTorch 包，请预留网络和磁盘空间。

```bash
cd /home/ws/astrabot_data_collection-cn_data_collection_0303
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 --version
/usr/bin/python3 -m venv /opt/tg-uv
/opt/tg-uv/bin/python -m pip install uv
/opt/tg-uv/bin/uv sync --python /usr/bin/python3 --extra robot_data_collection --no-dev
source .venv/bin/activate
dora --version
python -c 'import dora, rclpy, livekit.api, robot_common, robot_data_collection, robot_planning'
LD_LIBRARY_PATH="/home/ws/robot-daemon-x86-v0.1.0/lib:${LD_LIBRARY_PATH:-}" ldd ./robot_daemon
deactivate
cd /home/ws
```

确认 Dora CLI 为 0.3.9，`ldd` 无 `not found`。项目已提供 x86_64 的 `robot_daemon`，启动脚本会设置 libdatachannel 搜索路径。不要直接复制其他工作路径下的虚拟环境。已有可用的 `.venv` 时先执行检查，避免无意同步掉额外依赖。容器重建后 `/opt/tg-uv` 需要重新安装，挂载目录中的项目虚拟环境仍会保留。

### 4. 配置 Quest 网络

宿主机运行 `hostname -I`，选取 Quest 可以访问的局域网地址。编辑 [Dora 图](astrabot_data_collection-cn_data_collection_0303/projects/robot_data_collection/graph/tiangong2pro_data_collection.yaml) 中 `robot_daemon.custom.envs`，同时更新头显应用的连接参数。

| 项目 | 本仓库配置或示例 |
|---|---|
| LIVEKIT_SERVER_IP | `192.168.1.106`，换成实际宿主机地址 |
| 信令地址 | `ws://192.168.1.106:7882` |
| 令牌接口 | `POST http://192.168.1.106:5000/token` |
| 房间 | `room`，头显申请令牌时显式传入相同房间 |
| 身份 | 机器人使用 `ASTRABOT`，头显使用不同身份，例如 `quest` |

当前脚本使用 LiveKit 开发模式和开发凭证，服务监听所有网卡。只在受信任的隔离局域网使用，勿将令牌服务暴露到公网。确保无线网络允许客户端互访及 LiveKit 的 RTC 连接。

## 真机双臂 VR 启动

使用现有 Jazzy 容器、厂商 `body_control` 和 `ros2_control`。先确认 SDK 的域号和网络，停止仿真和其他控制程序。所有终端进入同一容器的 `/home/ws`，不要套用下文仿真用的域号和本机发现限制。沿用 x86 Dora 环境，确认图中的 `LIVEKIT_SERVER_IP` 可从头显访问。

工作区更新后先按安装说明编译。在四个终端分别运行以下命令。

```bash
./start_tiangong2pro_hardware.sh --run
bash start_livekit.sh
bash start_livekit_srv.sh
./start_data_collection.sh --real
```

`--run` 先检查反馈，再以前台方式启动硬件、TF、控制器、仲裁和低速解析 IK。等两个控制器都激活，保持握键松开，确认现场能独立急停，核实厂商驱动的停发行为和关节参数。另开终端执行 `./start_tiangong2pro_hardware.sh --enable`，看到“已从实测关节角开始输出”后再握键。真机模式禁用 B 键复位和夹爪指令。单手输入中断超过 150 ms 后需释放再握。低速参数见 [real_arms.yaml](src/tiangong2pro_hardware/launch/real_arms.yaml)。

结束时先松握键，执行 `./start_tiangong2pro_hardware.sh --disable` 并确认返回成功，再对四个终端使用 Ctrl+C。禁止发布指令不等于硬件急停。所有使用新版硬件插件的入口均默认禁止输出。不要并行运行 `start_all.sh` 或旧真机脚本。未确认真机状态时只使用下方只读检查。

## 真机硬件只读启动

先在运控机确认厂商 `body_control` 已运行。在项目根目录执行以下命令进入 Jazzy 容器。容器的 `ROS_DOMAIN_ID` 应与厂商 SDK 一致，跨机发现不能沿用仿真的 `LOCALHOST` 限制。

```bash
docker exec -it -w /home/ws tiangong2pro_jazzy bash
./start_tiangong2pro_hardware.sh --check
./start_tiangong2pro_hardware.sh --rviz
```

不带参数时持续打印双臂 14 个关节角和电源板状态，Ctrl+C 退出。默认等待 10 秒，可用 `--timeout 20` 调整。单次检查返回 0 表示收到完整双臂反馈且电源板报告已上电、无急停，2 表示急停或未上电，1 表示反馈异常或启动失败。检查结果不代表已具备运动条件。

监视器只订阅厂商 `/arm/status` 和 `/power/board/key_status`，持续模式将有效反馈转到 `/tiangong_hw/joint_states`。RViz 使用同一命名空间下的 TF 和模型，以上身为基准，只显示有反馈的关节。只读模式不启动厂商服务、运动控制器、VR 或夹爪，也不会停止其他控制进程。旧真机脚本的 `--staged` 会加载硬件写入接口，不能用作只读检查。

## 日常启动

以下示例在**宿主机仓库根目录**执行。首次安装后若还在容器终端，可先执行 `exit`。已有容器可直接启动，无需每次重新构建。

```bash
export ROS_DOMAIN_ID=71
xhost +SI:localuser:root
docker compose up -d --no-build
docker compose ps
docker compose exec -e DISPLAY="$DISPLAY" ros2 xdpyinfo >/dev/null
```

打开四个宿主机终端。**每个终端**先在仓库根目录运行相同的进入命令，再分别运行表中对应脚本。脚本使用相对路径，工作目录须为 `/home/ws`。

```bash
docker compose exec -w /home/ws -e DISPLAY="$DISPLAY" -e ROS_DOMAIN_ID=71 \
  -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ros2 bash
```

| 顺序 | 容器内命令 | 就绪标志 |
|---|---|---|
| 1 | `bash start_tiangong2pro_rviz.sh solver:=analytical` | RViz 显示双臂，日志出现 `Analytical IK ready` 和 `Initialized joint command` |
| 2 | `bash start_livekit.sh` | LiveKit 启动，信令端口 7882 |
| 3 | `bash start_livekit_srv.sh` | 令牌服务监听 5000 |
| 4 | `bash start_data_collection.sh` | Dora 启动，LiveKit 日志出现 `ASTRABOT` 加入房间 |

启动第 4 项前等前 3 项就绪。脚本直接执行 `dora run`，无需额外运行 `dora up`。连接头显后，确认 LiveKit 出现 `quest` 或实际头显身份。先按住单侧握键，缓慢移动 5–10 cm，松开后换另一侧。首次握键以当前末端位姿为参考，RViz 初始肘角为 −60°。

**切换 LQR** 时先退出第 1 个终端中的仿真，再运行 `bash start_tiangong2pro_rviz.sh solver:=lqr`。直接省略 solver 也使用 LQR。两种模式都读取 [RViz 参数](src/tiangong2pro_differential_ik/config/rviz_lqr.yaml)，LQR 权重与零空间参数只对 LQR 生效。算法详情见[解析 IK 说明](src/tiangong2pro_analytical_ik/README.md)。

## 验证控制链路

第五个终端使用上面的同一条进入命令。以下命令在容器中执行。

```bash
cd /home/ws
source install/setup.bash
ros2 node list
ros2 param get /tiangong2pro_differential_ik solver
ros2 topic echo /joint_states --once --field header
ros2 topic info -v /tiangong2pro_arm_forward_position_controller/commands
ros2 topic echo /reference/cmd --once --full-length
```

最后一条需要按住握键产生目标。可单独运行 `ros2 topic hz /tiangong2pro_arm_forward_position_controller/commands` 检查输出频率，按 Ctrl+C 结束检查。200 Hz 是控制定时器目标频率，手柄帧率和数据集帧率各自独立。

```text
Quest → LiveKit → robot_daemon → teleop → control_tiangong2pro
  → /reference/pose → 仲裁 → /reference/cmd → 解析 IK 或 LQR
  → 双臂 14 维关节指令 → RViz 模拟反馈 → /joint_states
  → robot_state_publisher → TF → control_tiangong2pro
```

双臂目标、实测 TCP、VR 锚点和 RViz 目标统一相对于上身 `waist_yaw_link`，使用米和 xyzw 四元数。解析 IK 和 LQR 只要求单帧包含全部 14 个有效臂关节角。腰部转动时目标随上身转动。旧版 `pelvis` 目标须先转换，JSON 没有坐标系字段，发布端和控制端需一起更新。

Dora 的复位节点也会注册关节指令发布器，因此看到两个发布者时先核对名称。连续跟踪时请避免长按 B，防止直接复位指令与 IK 输出同时生效。

## 数据录制限制

启动 Dora 只会启动采集流程。**当前图中头部和左右腕三路相机均已注释，但机器人特征仍要求三路图像，可能导致缓冲区一直无法组帧。** `USE_VIDEOS: 1` 不会启动相机。正式采集前应恢复三路输入，或同步调整纯位姿模式下的缓冲区和数据集特征。只改视频开关不足以解决此问题。

- A 开始或停止一段录制，X 切换技能。停止后用功能模式右摇杆标记质量，上为 smooth，下为 fail，左为 corrected，右为 abort（放弃）。
- 默认数据集标称 15 FPS。每臂 action 为滤波后的目标位置、6D 旋转及夹爪命令，共 10 维。关节角与实际末端位姿属于 observation。
- 默认新建数据集，`meta/info.json` 中的 `ee_pose_frame` 标记 action 和 observation 的末端坐标系。设置 `RESUME_PATH` 续录时只接受标记为 `waist_yaw_link` 的数据集。不要将一次正常退出视为已保存数据。

```bash
# 容器内，默认新建路径
cd /home/ws/astrabot_data_collection-cn_data_collection_0303/projects/robot_data_collection/graph
ls -dt data/dataset_* | head
# 将下面的目录替换为本次实际数据集，也可使用续录的绝对路径
dataset=data/dataset_实际目录名
grep -E '"(total_frames|total_episodes|fps)"' "$dataset/meta/info.json"
find "$dataset" -name '*.parquet' | head
```

先试录一段，确认帧数、Episode 数增加且存在 Parquet 文件，再批量采集。

### 可选的腕部相机别名

在**宿主机仓库根目录**执行，连接设备后核实左右映射。

```bash
sudo install -m 0644 udev/99-camera-aliases.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --action=add --subsystem-match=video4linux
ls -l /dev/right_camera /dev/left_camera
```

现有规则按右 JR0002、左 JR0001 区分。若换成两台同型号相机，请按[规则文件](udev/99-camera-aliases.rules)末尾的 USB 端口方案配置。当前 Compose 未映射摄像头设备，使用前还需配置容器设备访问并启用采集图中的相机节点。

## 关闭与重启

1. 松开握键。若在录制，先停止并保存或放弃当前 Episode。
2. 使用功能模式 Y 退出 Dora，等待 recorder 和 dataflow 结束。若头显无法操作，在第 4 个终端按 Ctrl+C 并检查退出日志。
3. 断开头显，在第 1、3、2 个终端依次按 Ctrl+C，等待各进程退出。只关闭 RViz 窗口可能留下控制节点。
4. 保留容器可直接下次使用。若要停止容器，在宿主机执行 `docker compose stop`。若要移除容器，执行 `bash start_docker.sh stop`，它调用 `docker compose down`，容器内临时安装的工具也会丢失。
5. 若本次为 RViz 添加了 X11 授权，结束图形会话后在宿主机执行 `xhost -SI:localuser:root` 撤销。

## 常见问题与回归测试

| 现象 | 检查方法 |
|---|---|
| 无法连接 DISPLAY 或 X11 授权失败 | 从宿主机桌面终端检查 `echo "$DISPLAY"` 与 `xdpyinfo`。重新授权并通过 `docker compose exec -e DISPLAY="$DISPLAY" ros2 bash` 传递当前显示号，勿硬编码 :0 或 :1。 |
| 找不到 Python 模块或 dora | 检查容器内 Python 3.12、采集目录的 .venv、ROS setup 和启动工作目录。 |
| 握键后没有动作 | 依次检查房间内两个身份、ROS 域、/reference/pose、/reference/cmd、/joint_states。检查握键有效标志和 TF。 |
| 控制器提示 no feasible analytical step | 当前目标步长、构型或限位约束不满足。先松开握键，再从当前姿态小幅移动，检查是否靠近关节限位。 |
| 状态过期或出现重复控制器 | 检查 /joint_states 频率、发布节点和残留 launch 进程，确认同一域中只有一套仿真。 |

默认构建关闭测试。修改算法后，可在已完成首次编译的容器中运行以下离线回归测试，无需头显。

```bash
cd /home/ws
source install/setup.bash
export ROS_DOMAIN_ID=152 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
colcon build --base-paths src --packages-select tiangong2pro_analytical_ik tiangong2pro_differential_ik --cmake-args -DBUILD_TESTING=ON
source install/setup.bash
ctest --test-dir build/tiangong2pro_analytical_ik --output-on-failure --no-tests=error
ctest --test-dir build/tiangong2pro_differential_ik --output-on-failure --no-tests=error
```

测试终端使用单独的 ROS 域，结束后退出该终端，避免将测试域沿用到遥操作。

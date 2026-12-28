# 天工 2.0 Pro 数据采集

本仓库包含天工 2.0 Pro 上身机器人的控制与数据采集环境，主要分为两部分：

- **ROS 2 控制栈**：基于 OCS2 的 MPC/MRT、仲裁、`ros2_control` 硬件接口和 URDF。
- **遥操作与数据采集栈**：基于 Dora 和 LeRobot，负责 VR 输入、机器人控制、三路相机采集与数据集落盘。

两套系统只通过 ROS 2 话题耦合：遥操作与策略节点发布 `/reference/pose`，控制栈通过 `/joint_states` 提供机器人状态。完整链路和已知注意事项见 [VR 遥操作架构与坑位](docs/vr_teleop_architecture.md)。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `src/` | ROS 2 控制栈源码，包括 `tiangong2pro_controller`、`tiangong2pro_controller_bringup`、`tiangong2pro_hardware`、`tiangong2pro_urdf`、`bodyctrl_msgs` 及第三方依赖 |
| `astrabot_data_collection-cn_data_collection_0303/` | Dora/LeRobot 数据采集与策略部署代码 |
| `dex1_1_service/` | 天工 2.0 Pro 夹爪驱动与 ROS 2 控制器 |
| `udev/99-camera-aliases.rules` | 左手腕/右手腕 USB 相机设备别名规则 |
| `start_*.sh` | 真机、仿真、相机、夹爪及数据采集启动脚本 |
| `build.sh` | 构建天工 2.0 Pro 真机控制栈 |
| `logs/` | 运行时日志，由 `start_all.sh` 创建 |
| `docs/` | 系统架构与调试文档 |

## 环境要求

- Ubuntu Linux 与 ROS 2 Jazzy（默认位于 `/opt/ros/jazzy`）
- Pinocchio、EigenPy、Coal 等 OpenRobots 依赖（默认位于 `/opt/openrobots`）
- ROS 2 构建工具：`colcon`、`rosdep`
- Python 3.12、[uv](https://docs.astral.sh/uv/)、Dora（`dora-rs==0.3.9`）
- Rust/Cargo（用于构建 `robot_daemon`）
- 真机部署环境：x86 控制主机、Jetson Orin 相机主机、Quest 3/MR 头显、Dex1-1 双手夹爪及两颗手腕 USB 相机

下文中的 `192.168.1.103`（x86）和 `192.168.1.102`（Orin）是当前部署环境的示例地址；网络或 DHCP 配置变化后，请同步修改实际连接地址以及数据流图中的 `LIVEKIT_SERVER_IP`。

## 安装与构建

### 1. ROS 2 依赖

安装缺失的系统依赖，并补齐第三方源码：

```bash
sudo apt-get update
sudo apt-get install -y liboctomap-dev ros-jazzy-diagnostic-updater

git clone https://github.com/jrl-umi3218/jrl-cmakemodules.git src/coal/jrl-cmakemodules
git clone https://github.com/jrl-umi3218/jrl-cmakemodules.git src/pinocchio/jrl-cmakemodules
git clone https://github.com/giaf/blasfeo.git src/ocs2_ros2/ocs2_sqp/blasfeo_catkin/blasfeo
git clone https://github.com/giaf/hpipm.git src/ocs2_ros2/ocs2_sqp/hpipm_catkin/hpipm
```

如果对应目录已存在，请跳过重复克隆。另需安装 EigenPy，并确认 CMake 能定位 OpenRobots：

```bash
export CMAKE_PREFIX_PATH="/opt/openrobots:${CMAKE_PREFIX_PATH}"
```

随后安装剩余的 ROS 2 依赖：

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
```

### 2. 构建控制栈

在仓库根目录执行：

```bash
./build.sh
```

`build.sh` 使用 2 路并行构建真机所需包，避免 CppAd 代码生成占满内存，并在构建后输出 `install/`。编译单个包时使用：

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
colcon build --base-paths src --packages-select tiangong2pro_hardware
```

每次打开新终端后，都必须先加载 `/opt/ros/jazzy/setup.bash` 和当前工作区的 `install/setup.bash`。

### 3. 数据采集环境

数据采集节点依赖独立的 `.venv`：

```bash
cd astrabot_data_collection-cn_data_collection_0303
uv sync --extra robot_data_collection
source .venv/bin/activate
```

如需安装全部可选依赖，可执行 `uv sync --all-extras --all-groups`。`robot_daemon` 位于 Cargo workspace 中，数据流图启动时会执行 `cargo build -p robot-daemon -r`，因此需要预先安装 Rust 工具链。

### 4. 夹爪驱动

夹爪控制器位于 `dex1_1_service/ros2_ws`：

```bash
source /opt/ros/jazzy/setup.bash
cd dex1_1_service/ros2_ws
colcon build --symlink-install
```

运行控制器前需确认夹爪已上电，且当前用户有权访问 `/dev/ttyUSB*`（可加入 `dialout` 组或以 root 运行）。ROS 2 控制器与 `dex1_1_gripper_server` 会独占同一串口，**不要同时启动**。

### 5. 相机设备别名

在仓库根目录安装 udev 规则，将两颗手腕相机固定为 `/dev/right_camera` 和 `/dev/left_camera`：

```bash
sudo install -m 0644 udev/99-camera-aliases.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --action=add --subsystem-match=video4linux
ls -l /dev/right_camera /dev/left_camera
```

规则按相机型号/序列号（`JR0002`、`JR0001`）绑定。若更换为同型号相机，请改用规则文件末尾注释中的 USB 物理端口绑定方案。

## 真机启动

启动前确认机器人周边无人、机械臂处于安全姿态、腰部位于零位，并准备好物理急停。

### 1. 启动本体控制

登录 x86 主机，在运控工作目录启动厂商 `body_control`：

```bash
ssh 192.168.1.103
sudo su
cd ros2ws
./start_body_control.sh
```

`body_control` 必须保持运行。硬件接口未收到 `/arm/status` 时不会向机械臂下发任何命令。

### 2. 启动 Orin 深度相机

登录 Orin 主机并启动深度相机 ROS 2 驱动：

```bash
ssh 192.168.1.102
./launch_camera.sh
```

头相机数据流来自 ROS 2 话题 `/camera/color/image_raw`。

### 3. 进入容器并启动控制栈

在 x86 主机的新终端中进入 ROS 2 容器并一键启动夹爪、硬件接口、MPC、LiveKit 和 token 服务：

```bash
ssh 192.168.1.103
docker start ros2_jazzy_privileged
docker exec -it ros2_jazzy_privileged /bin/bash

cd /root/tiangong2.0pro_data_collection
./start_all.sh
```

`start_all.sh` 会依次启动以下脚本：

1. `start_gripper.sh`
2. `start_control.sh`
3. `start_mpc.sh`
4. `start_livekit.sh`
5. `start_livekit_srv.sh`

随后脚本会向腰部与头部话题发送零位命令；执行前务必确认周围无人，且腰部和头部可安全回到零位。

启动日志保存在 `logs/start_all_<时间戳>/`。步骤间隔默认为 3 秒，可通过 `DELAY=10 ./start_all.sh` 调整；`Ctrl-C` 会停止该脚本拉起的全部进程。容器尚未创建时，请按现场镜像和挂载配置创建容器（可参考 `start_docker.sh`）。

> [!WARNING]
> 请勿手动向 `/arm/cmd_pos` 发布命令，也不要重复启动 `start_mpc.sh`。硬件接口会持续下发指令，手动发布会产生冲突。

### 4. 启动数据采集

保持上面的控制终端运行，再打开一个 x86 终端，进入同一个容器执行：

```bash
ssh 192.168.1.103
docker exec -it ros2_jazzy_privileged /bin/bash

cd /root/tiangong2.0pro_data_collection
./start_data_collection.sh
```

- 常规 VR 遥操作采集使用 `./start_data_collection.sh`。
- 策略推理与人工纠正采集使用 `./start_policy_collection.sh`，详见[策略采集与人工纠正](POLICY_COLLECTION.md)。

### 5. 连接 VR

打开 MRTeleop，使用当前 LiveKit 地址连接数据采集节点（默认 `192.168.1.103:7882`，端口需与 `LIVEKIT_SERVER_IP`、`LIVEKIT_SERVER_PORT` 保持一致），然后勾选 **Send Teleop**。

## 数据采集操作

### 常规遥操作采集

| VR 输入 | 操作 |
| --- | --- |
| `A` | 开始录制；再次按下停止当前 episode 并进入保存阶段 |
| 右摇杆向上 | 标记 `smooth` 并保存 episode |
| 右摇杆向左 | 标记 `corrected` 并保存 episode |
| 右摇杆向下 | 标记 `fail` 并保存 episode |
| 右摇杆向右 | 丢弃当前 episode（`abort`） |
| `B` | 复位控制与技能状态 |
| `X` | 切换到下一个技能节点 |
| 功能键 `Y` | 终止当前数据采集图；急停仍由物理急停装置完成 |

数据流默认按 15 Hz 采集，三路相机、`data_buffer` 和录制器的节拍必须保持一致，不要单独修改节点中的毫秒周期。

### 策略采集与人工纠正

策略采集要求策略推理服务已经启动。运行 `./start_policy_collection.sh` 前，请按当前实验修改脚本中的以下参数：

- `--dataset-root`：数据集目录
- `--task`：自然语言任务描述
- `--server-address`：策略服务器地址
- `--pretrained-name-or-path`：模型名称或权重目录

策略采集包含模型控制、人工接管、暂停/恢复和长按复位等操作，其按键语义与常规遥操作流程不同，请按 [策略采集与人工纠正](POLICY_COLLECTION.md) 操作。

## 数据输出

常规遥操作采集默认写入：

```text
astrabot_data_collection-cn_data_collection_0303/projects/robot_data_collection/graph/data/dataset_<时间戳>_pose/
```

数据以 LeRobot 格式保存，主要包含：

```text
dataset_root/
├── meta/
│   ├── info.json
│   ├── episodes.jsonl
│   ├── tasks.jsonl
│   └── skills/
├── data/
└── videos/
```

录制目录由数据流图中的 `recorder.envs.RESUME_PATH` 控制：当该目录已存在且是合法数据集时，会继续追加 episode；目录不存在时，会在 `graph/data/` 下创建新的时间戳目录。开始新实验前请检查 `RESUME_PATH`，避免误续录到旧数据集。

策略采集的数据直接保存在 `--dataset-root` 指定的目录；目录不存在时自动创建，存在时会校验版本、机器人类型、FPS 和特征结构后继续追加。数据默认只保存在本地，不会自动上传。字段结构见 [Dataset Schemas](astrabot_data_collection-cn_data_collection_0303/projects/robot_common/dataset/SCHEMAS.md)。

## 常见问题

| 现象 | 检查项 |
| --- | --- |
| 机械臂不响应或没有状态 | 确认 x86 上的 `body_control` 已启动、`/arm/status` 有消息，且所有终端和容器的 `ROS_DOMAIN_ID` 一致 |
| 容器内看不到相机话题 | 确认 Orin 相机驱动已启动，并检查 `ros2 topic hz /camera/color/image_raw` |
| 手腕相机不存在或左右互换 | 检查 `/dev/left_camera`、`/dev/right_camera` 及 udev 规则；同型号相机需改用 USB 端口绑定 |
| VR 无法连接或没有遥操作数据 | 检查 `LIVEKIT_SERVER_IP`、`LIVEKIT_SERVER_PORT`、`LIVEKIT_TOKEN_PORT`，并确认 LiveKit 与 token 服务均已启动 |
| 提示 `control stack is already running` | 已有控制栈运行；先停止重复实例，避免多个硬件控制进程同时下发 |
| 采集没有生成新目录 | 检查 `RESUME_PATH` 是否指向已有数据集，以及录制器日志中是否成功进入保存流程 |
| 夹爪无响应或串口冲突 | 确认夹爪已上电、串口权限正确，并停止同时运行的 `dex1_1_gripper_server` |
| 策略采集启动失败 | 激活采集 `.venv`，确认 `LEROBOT_SRC` 指向 LeRobot 源码目录，并执行 `uv sync --extra robot_data_collection` 补齐依赖 |
| 构建中断或内存不足 | 保持 `build.sh` 的低并行度，关闭其他占用内存的进程后重新构建 |

## 相关文档

- [VR 遥操作架构与坑位](docs/vr_teleop_architecture.md)
- [策略采集与人工纠正](POLICY_COLLECTION.md)
- [工作区与 ROS 2 开发说明](CLAUDE.md)
- [数据采集 Monorepo 开发指南](astrabot_data_collection-cn_data_collection_0303/AGENTS.md)
- [Dex1-1 夹爪驱动说明](dex1_1_service/README.md)
- [Dataset Schema](astrabot_data_collection-cn_data_collection_0303/projects/robot_common/dataset/SCHEMAS.md)

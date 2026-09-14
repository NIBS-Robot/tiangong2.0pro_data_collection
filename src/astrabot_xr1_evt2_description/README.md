# astrabot_xr1_evt2_description

XR1 EVT2 机器人描述包，提供 EVT2 版本硬件控制链需要的 URDF、mesh、ros2_control xacro 和 RViz 配置。

## 功能

- 提供 `astrabot_xr1_evt2_description.urdf` 和 `astrabot_xr1_evt2_arm_description.urdf`。
- 提供 `astrabot_hwcontrol_xr1_evt2_*` 系列 xacro，用于 `astrabot_hwcontrol` 启动 EVT2 版本 ros2_control。
- 提供 EVT2 本体、双臂、夹爪、相机、雷达、超声波、充电触点、IMU 等可视化 mesh。
- 提供 `rviz/astrabot_xr1_evt2.rviz` 和 `display.launch.py`，用于模型查看和调试。
- 保留 CAD/URDF 导出的 CSV 源数据在 `docs/source/`，不作为运行时 URDF 安装入口。

## 当前使用关系

当前该包被 `astrabot_hwcontrol` 的 EVT2 launch 文件引用：

- `astrabot_xr1_evt2_arm_ros2_control.launch.py`
- `astrabot_xr1_evt2_arm_head_ros2_control.launch.py`
- `astrabot_xr1_evt2_arm_forward_ros2_control.launch.py`
- `astrabot_xr1_evt2_arm_head_forward_ros2_control.launch.py`

## 未迁移内容

`gripper_description` 是独立描述包，当前未被主启动链或已迁移的硬件控制链引用，因此不放入本仓库。

## 清理说明

本仓库已统一 RViz 配置入口为 `rviz/astrabot_xr1_evt2.rviz`，并移除未被当前启动链引用的 joint names 配置。

## 构建

```bash
colcon build --packages-select astrabot_xr1_evt2_description
```

## 查看模型

```bash
source install/setup.bash
ros2 launch astrabot_xr1_evt2_description display.launch.py
```

---

## Gazebo 仿真

基于 ROS 2 Humble + Gazebo Classic 11 的 Astrabot XR1 双臂机器人仿真环境。

### 场景布局

```
俯视图:
        ┌──────────────────────┐
        │      灰色桌子         │  3.0×1.5 m, 高 0.7 m
        │  🟦 蓝色薄板  🟫 盒  │  内沿距机器人 0.3 m
        └──────────────────────┘
              ↑ +x (机器人前方)
           🤖 机器人
```

| 物体 | 尺寸 (m) | 说明 |
|------|----------|------|
| 🤖 Astrabot XR1 | — | 14 手臂关节 + 2 头部 + 2 夹爪 |
| 🪵 桌子 | 3.0×1.5×0.04 | 高 0.7 m，4 条圆柱腿 |
| 🟦 蓝色薄板 | 0.10×0.06×0.01 | 竖立，距机器人 0.4 m |
| 🟫 棕色收纳盒 | 0.15×0.15×0.04 | 壁厚 0.005 m，无盖 |

### 安装依赖

```bash
sudo apt install ros-${ROS_DISTRO}-gazebo-ros2-control \
                 ros-${ROS_DISTRO}-gazebo-ros-pkgs \
                 ros-${ROS_DISTRO}-joint-state-broadcaster \
                 ros-${ROS_DISTRO}-joint-trajectory-controller
```

### 启动仿真

```bash
# 1. 杀死残留 Gazebo 进程（避免端口 11345 冲突）
pkill -9 gzserver gzclient 2>/dev/null; sleep 1

# 2. 编译并 source
cd ~/mjitian_ws
colcon build --packages-select astrabot_xr1_evt2_description
source install/setup.bash

# 3. 启动
ros2 launch astrabot_xr1_evt2_description gazebo.launch.py
```

### Gazebo 操作

| 操作 | 快捷键 |
|------|--------|
| 搜索物体 | `Ctrl+F` → 输入名称 |
| 旋转视角 | 鼠标左键拖拽 |
| 平移视角 | 鼠标中键 / Shift+左键 |
| 缩放 | 滚轮 |

### 检查控制器

```bash
ros2 control list_controllers
```

预期 6 个控制器均为 `active`：
`joint_state_broadcaster` / `left_arm_controller` / `right_arm_controller` /
`head_controller` / `left_gripper_controller` / `right_gripper_controller`

### 自定义场景

编辑 `worlds/empty.world` 可修改桌子、物体的尺寸和位置。无需重新编译，直接重新 launch。

### 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| `gzserver exit 255` | 旧进程占用端口 | `pkill -9 gzserver gzclient` |
| 看不到机器人 | 相机视角或颜色 | `Ctrl+F` 搜索 `astrabot` |
| 控制器加载失败 | gazebo_ros2_control 未安装 | 安装对应 deb 包 |
```

## 关节数据重放

使用采集的关节数据在 Gazebo 仿真中重放机器人动作。

### 环境准备

```bash
cd ~/mjitian_ws/src

# 创建虚拟环境 (Python 3.10, 含 ROS 2 系统包)
/usr/bin/python3.10 -m venv venv_replay --system-site-packages
source venv_replay/bin/activate
pip install pandas pyarrow
```

### 重放数据

```bash
# 终端 1: 启动 Gazebo 仿真
source ~/mjitian_ws/install/setup.bash
ros2 launch astrabot_xr1_evt2_description gazebo.launch.py

# 终端 2: 运行重放脚本
cd ~/mjitian_ws/src
source venv_replay/bin/activate
source /opt/ros/humble/setup.bash

# 重放 episode 0 (默认)
python3 replay_joints.py

# 重放指定 episode, 2 倍速, 循环播放
python3 replay_joints.py --episode 5 --speed 2.0 --loop
```

### 数据格式

数据集 `dataset_2026-07-20_100_episodes/` 中每个 parquet 文件包含:

| 列名 | 长度 | 说明 |
|------|------|------|
| `observation_states_joint_angle_left` | 7 | 左臂关节 1~7 |
| `observation_states_joint_angle_right` | 7 | 右臂关节 1~7 |
| `observation_states_joint_angle_head` | 2 | 头部 pitch, yaw |
| `timestamp` | — | 时间戳 (秒) |
| `frame_index` | — | 帧序号 |

## 来源

从 `main-repo/src/robot_motion/astrabot_description/astrabot_xr1_evt2_description` 拆分迁移。

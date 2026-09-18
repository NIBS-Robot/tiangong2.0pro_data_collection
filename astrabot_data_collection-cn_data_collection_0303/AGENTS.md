# AGENTS.md — 机器人研发代码库 (rnd_code) 开发指南

## 项目概述

Astrabot 机器人研发 Monorepo。包含数据采集、策略训练、策略部署和运行时的完整机器人学习流水线。

- **语言**: Python 3.12（主要）, Rust（实时桥接/守护进程）
- **包管理器**: uv（Python）, Cargo（Rust）
- **主页**: <https://gitlab.astrabot.com/rnd/robot_packages>

## 构建与运行命令

### 环境初始化

```bash
# 首次设置
uv venv --seed
uv sync --all-extras --all-groups          # 安装全部依赖
uv sync --extra robot_data_collection      # 按模块安装

# Rust 构建
cargo build -p robot-daemon -r             # 构建机器人守护进程

# Nix 开发环境
nix develop                                # 完整环境 (Python + CUDA + Rust)
```

### 数据采集

```bash
dora up
dora start projects/robot_data_collection/graph/astrabot_data_collection_xr1_thor.yaml
```

### 测试

```bash
cd projects/robot_runtime && pytest        # 唯一配置了 pytest 的子项目
pytest -m "not slow"                       # 跳过慢速测试
```

## 架构

### 核心模式: Dora 数据流图

项目围绕 **Dora-rs** (v0.3.9) 构建 — 一个声明式的基于图的数据流框架。每个 YAML 图文件定义通过 Apache Arrow 消息通信的计算节点（Python + Rust）。

```
[摄像头] ──► [robot_daemon (Rust/LiveKit)] ──► [teleop (Python)]
                                                    │
              [control (Python/IK)] ◄──────── [Action, Buttons]
                    │
              [data_buffer (Python)] ──► [recorder (Python/LeRobot)] ──► LakeFS
                    │
              [planning (Python)] ──► 技能排序
```

### 关键组件

| 包 | 目录 | 用途 |
|---|---|---|
| `robot_common` | `projects/robot_common/` | 共享数据结构、Dora 节点、传感器、工具函数 |
| `robot_data_collection` | `projects/robot_data_collection/` | 遥操作、数据录制（LeRobot 格式）、LakeFS 上传 |
| `robot_planning` | `projects/robot_planning/` | 技能库、任务排序、行为树 |
| `robot_policy_deploy` | `projects/robot_policy_deploy/` | 策略推理图、多策略管理 |
| `policy_learning` | `projects/policy_learning/` | 训练流水线（DiffPo、Pi0、SmolVLA） |
| `robot_runtime` | `projects/robot_runtime/` | 运行时基础设施、LiveKit RPC、ROS2 桥接 |
| `robot_daemon` | `robot_daemon/` | LiveKit ↔ Dora 桥接（Rust） |
| `LeRobot-Anything-U-Arm` | `LeRobot-Anything-U-Arm/` | 低成本遥操作系统（ROS Noetic） |

### 数据流

`tick` 输入 (来自 `dora/timer/millis/N`) 控制节点频率。以毫秒为单位的周期 → 频率：67ms ≈ 15Hz, 33ms ≈ 30Hz。

遥操作 → 控制 → 数据缓冲区 → 录制器的流水线：
- **teleop**: 将 LiveKit VR 数据解码为 `Action_L/R/Head` + 按钮
- **control_astrabot**: 运行逆运动学，发布关节角度/位姿/夹爪状态
- **data_buffer**: 在写入前将所有传感器观测同步到 15Hz
- **recorder**: 以 LeRobot 格式写入（视频 + JSON 剧集），上传到 LakeFS

## 项目规范

### 命名约定

| 内容 | 模式 | 示例 |
|---|---|---|
| 图 YAML | `{robot}_{purpose}.yaml` | `astrabot_data_collection_xr1_thor.yaml` |
| 节点 ID | `snake_case` | `head_camera`, `control_astrabot` |
| 节点源文件 | `{type}_node.py` | `webcam_node.py`, `data_buffer_node.py` |
| 配置目录 | 按机器人类型 | `config/astrabot_xr1/`, `config/xarm_mobile_dual/` |
| Dora I/O | `snake_case`，层级式 `parent/output` | `head_camera/right_image`, `teleop/Action_L` |
| 特征键 | `observation_{type}_{camera}_{side}` | `observation_images_left_wrist` |

### 配置管理

- **YAML 图文件**：节点定义在 `projects/robot_data_collection/graph/*.yaml` 中
- **技能配置**：在 `projects/robot_data_collection/config/{robot_type}/*.yaml` 中
- **Draccus** 用于基于数据类的 Python 配置
- **环境变量** 通过 YAML 中的 `envs:` 块传递给节点

### 发布工作流

Monorepo → 多仓库通过 `git subtree`：
```bash
bash scripts/release/push_robot_common.sh     # 推送到独立的 GitLab 仓库
bash scripts/release/pull_robot_common.sh     # 拉取同步回来
```

## ⚠️ 常见陷阱

1. **凭证硬编码在 YAML 图中**：LakeFS AWS 密钥以明文形式出现在多个图文件中。切勿提交新凭证。使用环境变量或 secrets 管理器。

2. **摄像头设备别名在测试/生产环境之间交换**：`/dev/l_arm_cam` 和 `/dev/r_arm_cam` 可能因 USB 接线而交换。带有 `_test` 后缀的图文件可能有反向映射。始终检查您机器的实际 udev 符号链接。

3. **频率对齐**：`data_buffer` 的 `tick`、摄像头 `FPS` 和录制器 `FPS` 必须全部匹配（15Hz 为 67ms，30Hz 为 33ms）。不匹配会导致丢帧或重复数据。

4. **Python 3.12 专用**：项目要求 `>=3.12,<3.13`。JAX 和 pyzed (.whl) 需要精确版本。

5. **Dora 版本锁定**：`dora-rs==0.3.9` 精确锁定。升级可能破坏消息协议。

6. **图路径是相对的**：YAML 图中的源路径（`../../robot_common/dora_nodes/...`）相对于图文件位置。从错误的目录运行 `dora start` 会破坏它们。

7. **data_buffer 的 MODE 环境变量**：必须为数据采集设置为 `data_collection`，为部署设置为 `deployment`。模式错误会破坏数据管道。

8. **Rust 节点需要显式构建**：`robot_daemon` 有 `build: cargo build -p robot-daemon -r` — 在启动图之前需要先编译。

9. **ZED 摄像头序列号**：每个 ZED 摄像头有唯一的序列号 — 在机器之间切换时需要更新。

## 现有文档

- [LeRobot-Anything-U-Arm 指南](LeRobot-Anything-U-Arm/CLAUDE.md) — 仿真和遥操作的构建/运行命令
- [LeRobot-Anything-U-Arm 中文](LeRobot-Anything-U-Arm/README_CN.md)
- [数据集中心开发指南](projects/robot_data_collection/dataset_hub/CLAUDE.md)
- [Policy Learning 文档](projects/policy_learning/README.md)
- [Robot Policy Deploy 文档](projects/robot_policy_deploy/README.md)
- [Robot Common 文档](projects/robot_common/README.md)
- [Robot Runtime 文档](projects/robot_runtime/README.md)
- [mdQ&A 知识库](LeRobot-Anything-U-Arm/mdQ&A/) — 常见问题与解答

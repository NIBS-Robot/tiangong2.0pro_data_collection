# 天工 2.0 Pro 策略采集与人工纠正

该流程直接启动策略采集器，无需分别运行 `robot_client` 和
`tiangong2pro_data_collection.yaml`。策略服务器必须已经启动。数据流图只包含一个
ROS 控制器，因此策略命令、遥操作和保持命令不会由多个机器人控制源同时发布而产生冲突。

激活采集环境并启动采集：

```bash
python projects/robot_data_collection/run_policy_collection.py \
  --dataset-root /data/tiangong_policy/experiment_001 \
  --task "Sort all test tubes by color" \
  --server-address 192.168.41.104:8080 \
  --pretrained-name-or-path /home/nibs/lerobot/checkpoints/180000/pretrained_model \
  --policy-type smolvla
```

`--dataset-root` 指定不存在的目录时会创建新数据集。若目录已经存在，启动前会校验它是
合法的策略采集数据集，并要求版本、机器人类型、FPS 和特征结构兼容；校验通过后会在该
数据集基础上继续追加 episode，已有数据不会被覆盖。目录存在但不是合法数据集时会直接报错。
数据集保存在本地，不会自动上传。如果采集环境中还没有数据流图所需的 gRPC 依赖，请在
采集代码仓库中运行 `uv sync --extra dora`。

## 控制按键

| 手柄输入 | 操作 |
| --- | --- |
| `A` | 开始新的 episode 并启动模型推理。 |
| 功能键 `A` | 停止模型控制并保持最近一次安全命令。控制器报告 `paused` 后即可进行遥操作。 |
| 功能键 `B` | 停止接收遥操作，等待机器人稳定，然后基于最新观测请求推理。第一条被接受的命令会开始新的策略 epoch。 |
| 按键 `B` | 空闲状态下按住至少 1 秒后松开。节点暂停发布 `/reference/pose`，等待约 2 秒的 MPC 参考超时（从按下算起约 2.2 秒），随后双臂回到初始位姿，并将录制器重置为配置的初始技能。活动 episode 期间忽略该操作。 |
| 食指扳机 | 人工控制状态下，将扳机拉过 `0.9` 再释放到 `0.1` 以下，可切换对应夹爪的闭合/打开状态。松开后保持锁存状态。 |
| 右摇杆向上或向左 | 完成并保存成功的 episode。包含人工操作的成功 episode 会标记为 `corrected`。 |
| 右摇杆向下 | 保存失败的 episode。 |
| 右摇杆向右 | 丢弃当前 episode，记录为中止。 |
| 功能键 `Y` | 紧急终止。当前 episode 会被丢弃，数据流图退出。 |

策略控制节点会打印状态变化，包括 `mode`、`source`、`epoch`、`reason`、已记录帧数和
录制状态。活动 episode 进行期间，在暂停命令将 `mode` 从 `policy` 或
`waiting_policy` 切换走之前，不要开始遥操作。

在开始 episode 之前，节点保持空闲时，手柄可以移动机械臂和夹爪。这些动作不会被记录。
按下 `A` 后，会从机器人当前状态开始录制并启动模型推理。

活动 episode 期间，左臂末端位姿会冻结在该 episode 开始时的实测位姿，模型输出和左侧
使能扳机都不会改变左臂；右臂和左右夹爪保持原有控制逻辑。episode 结束、丢弃或长按
`B` 复位后解除冻结，下一个 episode 开始时重新捕获左臂位姿。

人工控制时，松开使能扳机、遥操作包失效或超时后，节点会停止发布 `/reference/pose`
（单侧仍按住时继续发布，松开侧保持当前实测位姿），不再继续追踪上一次遥操作目标；
下次按下使能扳机会从当前位姿重新开始。

## 动作来源

数据集只保存模型控制和人工控制帧，并保留顶层 `action_source` 列：

| 取值 | 含义 |
| --- | --- |
| `0` | 命令来自模型推理。 |
| `1` | 命令来自人工遥操作。 |

等待模型动作、暂停、恢复等待稳定、人工松开使能扳机后的保持以及结束保持等中间停顿帧
不会写入数据集。内部状态仍用 `2` 表示保持、`3` 表示系统命令，但这些帧会被丢弃。
该列位于 `observation` 和 `action` 之外，因此策略输入和动作维度保持不变。

每个 episode 的元数据还包含 `control_segments`，其中精确记录 `start_frame`、
`end_frame`、`action_source`、`policy_epoch` 和切换 `reason`。帧范围只覆盖实际保存的
模型和人工帧，仍然连续且没有空缺或重叠。暂停后恢复推理时会开启新的 epoch；上一 epoch
的排队响应和迟到响应都会被丢弃。

模型控制夹爪时沿用 `robot_client` 的夹爪逻辑：对模型输出的夹爪目标按 `0.3` 做指数平滑，
再使用 `0.6/0.3` 阈值进行二值化；平滑值处于 `0.3` 到 `0.6` 之间时保持上一次开合状态。
人工接管时仍使用食指扳机锁存逻辑。

## 安全设置

可在启动 shell 中覆盖以下默认值：

- `POLICY_MAX_POSITION_DELTA_M`（默认每个采集 tick 移动 `0.05` 米）。
- `POLICY_MAX_ROTATION_DELTA_RAD`（默认每个 tick 旋转 `0.17` 弧度）。
- `POLICY_ACTION_TIMEOUT`（默认 `5.0` 秒；超时后释放模型控制权）。
- `POLICY_SETTLE_TIMEOUT`（默认 `5.0` 秒）。
- `POLICY_SETTLE_POSITION_TOLERANCE`（默认 `0.015` 米）。
- `POLICY_SETTLE_ROTATION_TOLERANCE`（默认 `0.08` 弧度）。
- `POLICY_IMAGE_MAX_AGE`（默认 `0.5` 秒）。

无效的模型命令、模型超时或策略服务故障都会释放模型控制权并进入保持状态。相机流过期
或缺失时会中止并丢弃当前 episode，不会写入合成帧。

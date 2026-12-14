# 天工 2.0 Pro 控制与采集代码审查 · 2026-12-14

本报告及 CSV 为精简前快照。第一阶段已移除仲裁对旧轨迹服务的依赖。第二阶段已移除旧 MPC、OCS2、CasADi、XR1 仿真入口和旧关节回放，独立位姿工具已迁至 `tools/left_cycle_cmd.py`。
范围为 VR 实体手柄、LiveKit、Dora、ROS 2 仲裁、LQR、RViz、真机和 Gazebo 入口，以及 LeRobot 录制。未删除文件或调整运行参数。配套的 [逐文件 CSV](tiangong2pro_code_inventory.csv) 可按「分类」筛选。下文 P 表示 `astrabot_data_collection-cn_data_collection_0303/projects`，G 表示 `P/robot_data_collection/graph/tiangong2pro_data_collection.yaml`。

## 首要问题：旧接口仍决定能否构建

**保留或替换接口后才能清理旧安装目录。** 当前工作区已缺少 `src/astrabot_controller_interface/` 的 7 个索引文件。容器中仅加载 Jazzy、使用新的临时构建目录运行以下命令，CMake 在第 14 行找不到该包。加载工作区后，包来自 `/home/ws/install/astrabot_controller_interface`。仲裁可执行文件仍链接该包的 rosidl_typesupport_cpp 与 rosidl_generator_c 库。

```bash
source /opt/ros/jazzy/setup.bash
cmake -S src/astrabot_arbitration -B "$(mktemp -d)" -DBUILD_TESTING=OFF
```

- `src/astrabot_arbitration/src/astrabot_arbitration.cpp:17–21,130–161,246–263` 把旧服务 `/trajectory_command` 转给 `/trajectory_command_mpc`。仓库中对应服务端位于 `src/tiangong2pro_controller_bringup/src/control/tiangong2pro_controller.cpp:40`。ROS 域 71 检查时没有该 MPC 服务端，也未观察到外部调用者。第 249 行循环等待可能在旧请求到达时阻塞单线程仲裁。未发现这条路径实际触发，不能据此认定它导致跟手延迟。
- 如果仍有外部客户端，先恢复接口源码并处理无服务端情形。如果确认退役，应一起处理服务回调、服务类型的 `pubReferencePose` 重载、头文件、`CMakeLists.txt:14,29`、`package.xml:19` 及 `docker/install_dependencies.sh:13`。保留第 225 行接收位姿向量的重载、`RobotCtrlCmd.msg`、优先级仲裁、锁定和急停分支。
- 工作区中的 LQR 包、RViz 和 LQR 启动脚本、迁出的真机 launch 和 nudge 工具仍未跟踪。仅用已提交版本重建可能丢失这些入口。旧安装树里的 `differential_ik_dls.hpp` 没有当前源码对应物。应在独立构建和安装目录验证，保留运行中的安装树。

## 可优先归档的旧代码

| 路径 | 现存条目 | 判断依据与边界 |
|---|---:|---|
| `src/tiangong2pro_controller/` | 72 | 旧 OCS2 MPC 动力学、代价、约束、任务和运动配置。当前 LQR 目标不构建它。 |
| `src/tiangong2pro_controller_bringup/` | 37 | 其中 36 项归入旧栈，含 MPC/MRT、交互、任务和移动服务节点、旧 launch/RViz、`send_trajectory.py`、`mpc_commands_regression.py` 及对应 golden 数据。另 1 项 `scripts/left_cycle_cmd.py` 可独立发布位姿，建议单独保留。先处理上述服务依赖。 |
| `src/ocs2_ros2/` | 2,536 | 旧求解器及其第三方源码、样例、测试和资源。当前构建闭包不含它。归档前确认不再维护 MPC。 |
| `start_gz.sh:1,6` | 1 | 解释器首行使用全角符号，且目标 XR1 描述包已移除。天工仿真入口为 `bash start_tiangong2pro.sh --no-replay`。 |
| `src/replay_joints.py:60–104` | 1 | 使用旧关节名、`/astrabot_arm_forward_position_controller/commands` 和 `/astrabot_neck_forward_controller/commands`，与当前控制器不匹配。 |
| `src/astrabot_arbitration/config/cmd_config.yaml` | 1 | 现有加载器只打开同名 JSON。 |
| 根目录及采集仓库 `scripts/` 下的 `replay_ee_pose.py` | 2 | 两份都有旧绝对路径，根目录版本的复位函数引用已注释常量。与 `src/` 版本内容不同，合并前比较夹爪消息、复位和数据格式。 |
| CSV 分类「备份」 | 4 | 仿真 ROS 桥、两份 teleop_config 和 udp_server_new 的 .bak 文件，未见当前入口引用。 |

以上旧控制栈共 2,644 项，包含资源和测试。另有 `src/casadi/` **1,533 项可选依赖**。本次 Pinocchio 缓存中 `BUILD_WITH_CASADI_SUPPORT=OFF`，LQR 动态链接 Pinocchio 3.7 和 Coal 3.0.1，未见 CasADi。保留可选构建能力时不要删除该目录。

已从工作区移除的 186 项无需重复处理，包括 `src/astrabot_controller/` 81 项、`src/astrabot_controller_bringup/` 42 项、`src/astrabot_xr1_evt2_description/` 61 项以及天工旧 bringup 中的 `launch/real_robot.launch.py`、`scripts/nudge_joint.py`。后两者在 `src/tiangong2pro_urdf/` 下已有对应文件。另计上文缺失接口 7 项。

## 活跃文件中的无效逻辑与兼容代码

| 位置 | 发现及处理边界 |
|---|---|
| `astrabot_arbitration.cpp:12,195–222` 和对应头文件 | `loadCmdConfig()` 只写入 `ctrl_config_`，没有业务读取。可连同 `CtrlConfig` 和加载逻辑一起评估。加载器仍在启动时打开 `cmd_config.json`，不能单删文件。 |
| 同文件 26、189、265–280 行 | `pubCtrlMode` 唯一调用已被注释，`ctrlmode_pub_`、`ctrl_list_` 和 `/astrabot/ctrlmode` 不参与当前控制。保留实际使用的 `WBMPC_*` 状态判断。 |
| 仲裁 launch:13–24、LQR launch:23–25,53、RViz launch:25,45 | `configPath` 指向不存在的 `config/config.json`，仲裁没有读取这个参数。仲裁 CMake 第 79–80 行重复安装 launch。 |
| `src/tiangong2pro_differential_ik/src/tiangong2pro_rviz_playground_node.cpp:37–47,60–128` | ArmGoals 创建标记但没有把拖动反馈送入控制链。只需要 VR 时可移除标记及对应 RViz 显示，并复查 interactive_markers、visualization_msgs 依赖。保留模拟关节反馈。 |
| `P/robot_common/dora_nodes/tiangong2pro/robot_control_tiangong2pro_node.py:69–70,185–190,223` | `renew_ee_pose_flag` 唯一置真语句已被注释，计数和调用分支走不到。对应控制类第 626 行方法需确认外部调用。 |
| 同节点 125、147–181 行，控制类 299–333 行 | `abs_vr_data` 赋值后未读，节点另从 `ee_states` 组装输出。可精简只用于返回值的 6D 转换和拼接。**保留 `abs_quat_to_rot6d()` 的相对位姿、滤波和状态更新**。 |
| 同控制类 97、197、407、552 行附近 | `robot_type`、`is_radian` 成员仅见写入，旧 `set_new_origin` 注释可整理。`step_policy` 未见当前遥操作调用，策略部署可能另用。 |
| `start_mpc.sh`、`start_tiangong2pro{,_real}.sh:70–108` | 旧脚本转发给 LQR，旧超时参数、真机 `--no-mpc` 和 MPC/MRT 进程匹配仍有兼容或冲突检测作用。外部脚本迁移后再退役。 |
| `README.md`、`CLAUDE.md`、`docs/vr_teleop_architecture.md`、硬件包说明及真机 launch | 旧 MPC、OCS2、DLS 描述需要与实际入口核对。包名 differential_ik 仍是当前 LQR 入口。 |

## 数据采集图

G 实际启用 8 个节点。robot_daemon → teleop → control_tiangong2pro 提供 VR 数据，data_buffer、planning、recorder 参与采集，ros2、ros2_response 处理接管和完成信号。解析所有 inputs 与 outputs 后有 **12 个输出在此图中没有下游**。

- robot_daemon 输出 `data/teleop_keyboard_event`。
- teleop 输出 `Action_Head`、`Fun_Button_A/B/X`、`Fun_JS_left_push_up/down`。
- planning 输出 `skill_info`、`skill_id`、`initial_condition`、`terminal_condition`、`exit`。

这些端口可按图精简。先核对生产端的 send_output 和其他 YAML，避免只删声明导致节点发送失败。保留 `Button_Y` 和 `Fun_Button_Y`，它们分别参与完成和停止事件。当前图没有连接 `ros2_response.py:101–114` 的头部控制输入，底盘开关为 0。

G 第 31–80 行的三路摄像头已注释，缓冲区图像输入也未启用。图头部描述与当前行为不符，`USE_VIDEOS=1` 不能证明正在采集图像。第 257 行说每次新建，但第 258 行仍设置旧 `RESUME_PATH`，容器内检查时该路径不存在。录制节点会把该值传给数据集根目录参数。明确续录或新建策略后再更改，保留原数据。上传开关为 0。

## 不宜按名称清理的依赖

- 入口为 `start_tiangong2pro_rviz.sh`、`start_livekit.sh`、`start_livekit_srv.sh`、`start_data_collection.sh`。位姿链从 `/reference/pose` 经仲裁到 `/reference/cmd`，再经 LQR 到 `/tiangong2pro_arm_forward_position_controller/commands`。保留基础 YAML、RViz 覆盖 YAML、LQR 自测及真机和仿真分支。
- `build.sh` 的五个目标加上 Pinocchio、Coal 共七个包。保留 bodyctrl_msgs、硬件、URDF、仲裁和 LQR。模型检查工具、MJCF、带手模型、独立显示、夹爪、头腰、标定、DDS、udev 及电机工具需按用途判断。
- `src/replay_ee_pose.py` 被仿真和真机脚本第 43 行选用。容器缺少默认回放虚拟环境和样本路径。第 43–46、199、245 行的复位目标仍会发送，真机使用前需核对坐标和夹爪类型。`start_gripper.sh` 的旧绝对路径在该容器中也不存在。
- `P/robot_common/dora_nodes/astrabot/filter.py`、`utils/astrabot/{transform_util,utils}.py` 在导入链上。`robot_setups/__init__.py:32–96` 还会导入其他机器人配置。先解耦注册和导入，再裁剪其他机型。
- `P/robot_runtime/src/robotd` 提供 robot_daemon 的 Cargo 构建目标。采集根目录与 x86 发布包的 robot_daemon 校验和一致，但前者是运行入口，后者同目录提供必需的 libdatachannel。ARM 版本按部署架构保留。
- 其他图、fake 图、UMI、策略训练和部署、openpi-client、patch、archive、旧版与 copy 脚本可作为独立任务拆分。先检查 uv/Cargo 工作区、构建脚本和动态导入。例：`robot_common/dataset/dataset_configs.py` 引用 policy_learning 下的工具，当前静态入口遍历未到达该文件。

## 覆盖范围和验证边界

CSV 覆盖 Git 索引及未被忽略的未跟踪文件，排除本次报告和清单，共 9,346 条，其中 9,153 条仍在工作区。依赖包按包归类。以当前图和 LiveKit 服务为入口，递归检查 Python 导入、相对路径、同目录模块和包初始化，记录 72 个静态导入文件的首个引用方。条件导入可能高估，动态加载、外部调用及硬件专用路径可能漏报。「未确认使用」的 1,596 项不构成删除建议。忽略目录中的安装产物只做了针对性检查。

建议先解决仲裁接口，再在隔离目录构建七包，运行 LQR 自测、RViz 握键及双臂跟踪测试，验证录制、停止、重启和样本读取。最后分批隔离旧包并重复验证。本次未做删后重建、真机动作或写入数据集测试。

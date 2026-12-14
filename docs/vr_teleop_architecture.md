> 历史架构说明。当前控制路径为 VR → /reference/pose → 仲裁 → /reference/cmd → LQR → 双臂关节指令。文中 MPC、MRT 和旧轨迹服务已退役。

# VR 遥操作 天工2.0 Pro —— 架构与坑位

本文描述"用 VR 手柄遥操作天工2.0 Pro"的完整代码链路。所有 `文件:行号` 都在本机磁盘上核实过;
行号会随代码改动漂移,**优先按符号名搜索**(文档同时给了两者)。

---

## 1. 两套系统,一条边界

这是理解整套代码最重要的一件事:**VR 相关代码不在 `src/` 里**。

| 系统 | 位置 | 框架 | 职责 |
|---|---|---|---|
| MPC 控制栈 | `src/` | C++17,ROS 2 Jazzy,OCS2 | 仲裁 → MPC 求解 → ros2_control 硬件接口 |
| 遥操作 / 数采栈 | `astrabot_data_collection-cn_data_collection_0303/` | Python 3.12 + Rust,dora-rs 0.3.9 | 头显接入、VR 帧解析、重定向、LeRobot 录制 |
| 网络 | `start_livekit.sh` / `start_livekit_srv.sh` | LiveKit | 头显 ↔ 主机实时数据传输 |
| 厂商固件 | `body_control @ 192.168.41.1` | 闭源 | 14 个臂关节电机 |

两套系统**编译期零依赖**,运行时通过以下 ROS 话题耦合:

- **`/reference/pose`** —— 下行指令,`std_msgs/String` 里装 JSON
- **`/joint_states`** —— 上行状态
- **`/{left,right}_gripper_controller/commands`** —— 夹爪动作
- **`/{left,right}_gripper_controller/states`** —— 夹爪反馈观测

dora monorepo 不链接 OCS2;`src/` 里没有任何节点读写 VR 数据。排查"手柄动了机器人不动"时,
先确认卡在边界的哪一侧。

---

## 2. 端到端数据流

```
Quest3 头显 (Unity / OpenXR App,私有字符串协议)
  │  LiveKit DataPacket, topic="teleop"
  ▼  ws://<LIVEKIT_SERVER_IP>:7882      房间 "room",identity "Quest" → "ASTRABOT"
[LiveKit Server]  start_livekit.sh: livekit-server --dev --bind 0.0.0.0 --port 7882
  ▲  token: http://<ip>:5000/token      start_livekit_srv.sh → livekit_server.py
  │
  ▼
[robot_daemon]   Rust 二进制 (源码 projects/robot_runtime/src/robotd/src/robotd.rs)
  │  handle_room_event() :530 → RoomEvent::DataReceived :574
  │  process_received_data() :726  —— topic 以 "teleop" 开头的 payload 当 UTF-8 字符串
  ▼  dora 输出 data/teleop_ASTRABOT
[teleop]   …/node/teleop/teleop_livekit_node.py      (5ms tick)
  │  process_raw_data() :324
  │  → TeleopFrame.from_vr_data()  livekit_teleop_handler.py :25   (按 '|' ';' 切 31 个字段)
  ▼  Action_L / Action_R / Action_Head  (各 8 维 = pos3 + quat4 + gripper1) + Button_* / Fun_*
  ├──────────────────────────► [planning]  Button_X 推进技能
  ▼  Action_L / Action_R + Button_* / Fun_*
[control_tiangong2pro]   …/robot_common/dora_nodes/tiangong2pro/robot_control_tiangong2pro_node.py
  │  Tiangong2ProRobotNode :49  → _handle_teleop_action() :116 → _handle_state_tick() :150
  │  observation: 实测关节/TF 位姿 + 夹爪控制器 feedback
  │  action_left/right: 10 维绝对 EE 目标 = xyz + rotation_6d + gripper
  ├──────────────────────────► [data_buffer] → [recorder]  LeRobot 落盘
  ▼
Tiangong2ProRobotController   robot_control_tiangong2pro.py
  │  abs_quat_to_rot6d() :228
  │     └─ 核心一行 :262   abs_vr_pose = ee_states[side]['origin'] * tf_teleop
  │  SlidingWindowPoseFilter (window=20, Markley 平均)   受 OUTPUT_FILTERED_VR 控制
  │  step_teleop() :344   组 JSON 并 publish
  ▼  ROS 2
/reference/pose   std_msgs/String
  │   {"left_arm":{"position":[x,y,z],"orientation":[x,y,z,w]},
  │    "right_arm":{...}}
  ▼
[astrabot_arbitration]   src/astrabot_arbitration/src/astrabot_arbitration.cpp
  │  referenceCmdCallback() :44  → referenceCmdCallback1() :163
  │     └─ Arbitration::apply()  arbitration.hpp :109
  ▼  /reference/cmd  (同样的 JSON)
[tiangong2pro_mrt_node]  Tiangong2ProController::referenceCallback()
  │  src/tiangong2pro_controller_bringup/src/control/tiangong2pro_controller.cpp :305
  │     ├─ 死区: |Δxyz| > 0.2 才更新参考   :342 / :364
  │     └─ 参考有效性 isReferenceValid() :295 (2 s 超时)
  ▼  TargetTrajectories
[tiangong2pro_mpc_node]  100 Hz   GaussNewtonDDP_MPC (求解器配置在 task.info 的 sqp/ddp 段)
  ▼  /mobile_manipulator_mpc_policy
[MRT 200 Hz]   Tiangong2ProMrtLoop  modifyObservation()
  │  仅在 isReferenceValid() == false(没有有效参考)时,用 /joint_states 的实测臂关节角
  │  覆盖观测的 state.tail(armDim) —— 即"没命令时别乱动"
  ▼  sendFollowControl()  tiangong2pro_controller.cpp :685
  │   std_msgs/Float64MultiArray (14 维)
/tiangong2pro_arm_forward_position_controller/commands
  │  ★ 名字来自 task.info 的 model_information.follow_topic_name / controller_name
  ▼
forward_command_controller/ForwardCommandController   (real_controllers.yaml, 200 Hz, 14 关节)
  ▼  command interface "position"
Tiangong2ProBodyHW   src/tiangong2pro_hardware/src/body_hw.cpp
  │  write() 是**纯转发**: 读 command interface → 填消息 → publish,
  │  每个 write() 周期都发 (约 200 Hz)。不限幅、不限速、不做软启动、
  │  不看指令看门狗 —— 那些由本层之上的 MPC/仲裁与本层之下的驱动器负责。
  │  仅剩一条与"转发"正交的门: 软急停闩锁 (estop_latched_ 时停止下发,
  │  ~/clear_estop 复位)。
  │  ★ 因此没有 arming —— 激活后第一个 write() 就按控制器初值下发,
  │    上游必须先就绪并把参考置为当前位姿。
  ▼
/arm/cmd_pos   bodyctrl_msgs/CmdSetMotorPosition   (左臂 motor_id 11-17,右臂 21-27)
  ▼
★ 厂商 SDK body_control @192.168.41.1  →  14 个臂关节电机
```

**状态回读环:**

```
电机 → /arm/status (MotorStatusMsg: name/motor_id, pos, vel)
  → body_hw read()  → 硬件 state interface
  → joint_state_broadcaster → /joint_states
  → Tiangong2ProRobotState → MRT 观测 (并被用来覆盖 MPC 观测)
  → robot_state_publisher 发 TF
```

`/arm/status` 同时也是"厂商 SDK 是否在线"的唯一判据 —— `start_tiangong2pro_real.sh:190` 用
`ros2 topic echo --once /arm/status` 做阶段 0 探活。

---

## 3. dora 数据流图节点

图文件:`astrabot_data_collection-cn_data_collection_0303/projects/robot_data_collection/graph/tiangong2pro_data_collection.yaml`

启动:`./start_data_collection.sh`(`dora run tiangong2pro_data_collection.yaml`)。
该脚本会先 `source .venv/bin/activate` 再 `source /opt/ros/jazzy/setup.bash` ——
节点既要 `import dora`(只存在于 `.venv`),又要 `rclpy`。

| 节点 id | 源 | 作用 |
|---|---|---|
| `robot_daemon` | `../../../robot_daemon`(Rust 预编译二进制) | LiveKit 头显数据 → dora,输出 `data/teleop_ASTRABOT` |
| `teleop` | `../node/teleop/teleop_livekit_node.py` | 5 ms tick,把 VR 原始帧解成 `Action_L/R/Head` + 按钮 |
| `control_tiangong2pro` | `robot_common/dora_nodes/tiangong2pro/robot_control_tiangong2pro_node.py` | 重定向;输出关节角/EE 位姿/夹爪/action;**publish `/reference/pose`** |
| `data_buffer` | `robot_common/dora_nodes/data_buffer/data_buffer_node.py` | 67 ms tick(≈15 Hz)同步观测,`MODE=data_collection` |
| `planning` | `robot_planning/nodes/simple_planning_node.py` | 技能排序 |
| `recorder` | `../node/recorders/dataset_recorder_node.py` | LeRobot 落盘 |
| `ros2` | `robot_common/dora_nodes/ros2_source.py` | 远程接管:下发 task/skill 指令 |
| `ros2_response` | `robot_common/dora_nodes/ros2_response.py` | 回传 done;`CHASSIS_CMD_ENABLE=0`(本机无底盘) |

**`control_tiangong2pro` 的关键 env:**

| 变量 | 当前值 | 说明 |
|---|---|---|
| `TELEOP_MODE` | `1` | 遥操作模式 |
| `OUTPUT_RAW_VR` / `OUTPUT_FILTERED_VR` | `1` / `0` | 当前录制原始 VR 目标;设 `OUTPUT_FILTERED_VR=1` 则录制滤波目标 |
| `GRIPPER_CMD_TOPIC_LEFT/RIGHT` | `/left_gripper_controller/commands` 等 | 夹爪动作命令话题 |
| `GRIPPER_STATE_TOPIC_LEFT/RIGHT` | `/left_gripper_controller/states` 等 | 夹爪反馈观测话题,`0=张开`、`1=闭合`,连续归一化 |

**`recorder` 的关键 env:** `USE_VIDEOS: 1`(三路视频观测)、`FPS: 15`、`LIVE_UPLOAD: 0`、
无 `RESUME_PATH`(每次运行新建一份 `_pose` 数据集)。

**按键映射(VR 侧 → dora):**

| 按键 | 作用 |
|---|---|
| `Button_A` | 切换录制 |
| `Button_B` | 长按 >1 s(松手触发)双臂复位:初始关节角以 14 维绝对关节指令(左臂 7 + 右臂 7)发到 `/tiangong2pro_arm_forward_position_controller/commands`,并把本地状态锚点(左右臂关节角 / origin / VR 目标)重写为初始位姿 |
| `Button_X` | 推进到下一个技能 |
| `Button_Y` / `Fun_Button_Y` | 终止程序 |
| 右摇杆 ↑ / ↓ / ← / → | 给 episode 打标签:smooth / fail / corrected / abort |

> ⚠️ B 键复位走的是 forward position controller 的话题,只在没有别的指令源时才有意义:
> MPC/MRT 的 `sendFollowControl()` 以 100 Hz 往同一话题发,会把这一帧覆盖 —— 复位要在
> MPC/MRT 没在推参考时用。初始关节角与初始 TCP 位姿硬编码在
> `robot_control_tiangong2pro.py`(数值来自根目录 `init_pos` 记录)。

无头显时用同目录的 `tiangong2pro_data_collection_fake.yaml`(替换 `robot_daemon` 为
`fake_teleop_node.py`)。

---

## 4. 四条关键约定

### 4.1 xyzw 四元数贯穿全程

从 VR 帧到 MPC 参考,唯一的姿态交接格式是 **xyzw**。`astrabot_arbitration.cpp:77` 的
`Eigen::Quaterniond ref_l_rot(left_ori[3], left_ori[0], left_ori[1], left_ori[2])`
就是从 `[x,y,z,w]` 构造的。任何新增的 `/reference/pose` 生产者都必须遵守,
否则会得到"姿态看起来在转但转错方向"的诡异现象。

### 4.2 VR 发的是**相对**增量,节点把它合成绝对位姿

`robot_control_tiangong2pro.py:262`:

```python
abs_vr_pose = self.ee_states[side]['origin'] * tf_teleop
```

`origin` 由 `set_new_origin()`(:475)在**动作失效 / 握手扳机松开**时锚定为当前真实 EE 位姿。
这解释了操作上的直觉:**松开扳机再握 = 重新对齐,手不会跳**。调试时如果发现"松手再握位置漂了",
问题在 `set_new_origin()` 的触发条件,而不是 MPC。

录制动作(`action_{left,right}`,10 维 = xyz + rotation_6d + gripper)是控制节点算出的绝对 EE
目标位姿,只用于录制;驱动机器人的是发送到 `/reference/pose` 的同一位姿。
最后一维 `gripper` 是二值命令;`observation_states_gripper_*` 则记录夹爪控制器的连续反馈位置。

### 4.3 ⚠ 手柄增量被当成 **TCP 系**增量用 —— 方向不一致的根源

**结论(机制层,高置信)**:`origin * tf_teleop` 是**右乘**,而 `Transform.__mul__`
(`utils/astrabot/transform_util.py:519`)的平移项是 `self.rotation.apply(other.translation) + self.translation`,
所以真实算式是

```
p_cmd = p_origin + R_pelvis_tcp · p_delta
                          ^^^^^^^^^^^^^ 这一步在链路里没有任何依据
```

`p_delta` 被 `R_pelvis_tcp`(握扳机那一刻**机器人末端自己的朝向**)旋转了一次。
整条链路 —— `livekit_teleop_handler.py:43` → `teleop_livekit_node.py:218` → 这里 ——
**没有任何一处把手柄系/头显系重表达进机器人系**。手柄的轴就是手柄的轴,
直到撞上 `R_pelvis_tcp` 才第一次被旋转,而那个旋转来自机械臂当时的姿态,
不是"手柄装在哪"这个常量。

**这个旋转远不是单位阵。** 由真机 URDF 做正运动学(`pelvis → left_tcp_link`)实测:

| 姿态 | `push forward` 在 pelvis 系里落到的方向 | 偏差 |
|---|---|---|
| 全关节 = 0(手臂自然下垂) | `[+1.00, 0, 0]` = **正前方** | 0°(链上唯一的非零原点 rpy 是 `shoulder_pitch_l_joint` 的 5°) |
| 前伸、肘略弯(肩 pitch ≈ −57°) | `[+0.316, −0.107, +0.943]` = **93% 朝上偏右** | **71.6°** |
| 同上、再把手腕 roll 转 90° | 方向再摆 ~90° | — |

也就是说:**臂一旦抬到正常作业高度,"前推"就基本变成"上抬"** —— 这正是用户报的
"轴串位"。

**两个佐证**:

1. 同一个仓库里 `xarm_robot_control.py:44,140` 和 `realman_single_robot.py:45,131`
   都在**这一行**插了一个 per-robot 常量 `fixed_teleop_to_ee`
   (`origin * F⁻¹ * tf_teleop * F`),xarm 是 `ZYX(-90,-90,-90)`、realman 是 `ZYX(0,90,0)`。
   两个不同机器人需要两个**不同的非单位** F ⇒ "手柄系 ≠ 机器人 EE 系"是这条链路的常态;
   `tiangong2pro`(`:262`)和 `astrabot`(`robot_control.py:266`)把它留成了 identity。
2. 用同一份代码做 FK,tg2p 与 XR1 的 tcp 工具系在**同一标称姿态**下相差 **155–180°**
   (零位 165°/180°)。所以"XR1 上能跑"**不能**推出"tg2p 上能跑" ——
   两台机器的 tcp 系朝向惯例不同(URDF:tg2p `wrist_roll_l_joint axis="1 0 0"`、
   tcp 沿 −z 伸出;XR1 `left_arm_7_joint axis="0 0 1"`、tcp 沿 +z 伸出)。

**注意:tg2p 两条臂是严格镜像的**(`R_R = diag(1,−1,1)·R_L·diag(1,−1,1)`,残差 0.000000°)。
由此:若进入 `R_pelvis_tcp` 的向量**没有 y 分量**,两条臂的位移必然 y 反号(一只往右另一只往左);
只有向量**带 y 分量**时才同向。**现场核对"两只臂是朝同一侧走,还是对称地散开/靠拢",
是区分"固定帧常量错"和"位姿相关的 R_origin 错"的第一刀。**

**为什么只能现场测**:手柄各轴的绝对约定在 Quest App 里(Unity/OpenXR),**不在本仓库**;
`Action_R/L` 一路透传,`metadata` 只打了 `is_relative: True`,没有 frame 声明。
所以"该补的 F 具体是哪个旋转"没有离线答案,但**两次实验就能解出来**:

```text
# 终端 A: 只起硬件,不要起 MPC —— 臂不会动,但话题/TF 全在
./start_control.sh
ros2 run tf2_ros tf2_echo pelvis left_tcp_link          # 拿 R_o
ros2 topic echo /tiangong2pro/left_ee_vr/pose           # pelvis 系的目标位姿
```

**注意 `/tiangong2pro/*_ee_vr/pose` 只在滤波关闭(`OUTPUT_FILTERED_VR=0`)时才发**,
滤波开着时那条命令收不到东西 —— 用 `flow` 里的 TF 帧更省事:
`robot_control_tiangong2pro.py` 把 `abs_vr_pose` 广播成 `pelvis → left_vr_target` /
`right_vr_target`(滤波后的位姿则挂成 `left_vr_target_filtered` /
`right_vr_target_filtered`,由 20 ms 节流,滤波关闭时不再更新)。
RViz 里把 `left_vr_target` 和 `left_tcp_link` 的 Axes 摆在一起,"轴串位"一眼可见:

```bash
ros2 run tf2_ros tf2_echo pelvis left_vr_target         # 目标位姿(含四元数)
```

操作者**手臂完全不动,只推手柄**,沿前/左/上各推 ~5 cm、每次回中;
每次记 `Δ = position − position(松扳机时)`,并把三次的物理方向拼成矩阵
`U = [u_f u_l u_u]`、实测位移 `P = [Δ_f Δ_l Δ_u]`,则

```text
F = U · P⁻¹ · R_o        # 就是要插进 :262 的那个常量
```

**判读**:

| 现象 | 结论 |
|---|---|
| 上肢垂到零位再前推,方向**变正确**;抬起手臂才错 | 病因是 `R_origin` 随姿态变 —— 修法是换掉 `R_o`,不是加常量 |
| 无论什么姿态,错的方向**始终一样** | 缺的是固定常量 F(xarm/realman 那一族),按上式解出即可 |
| 换姿态重测,解出的 `F` 不变 | 补常量就够 |
| 换姿态重测,解出的 `F` 跟着变 | 两层都有,先修常量再看 `R_o` |

改法(xarm 的写法,插在 `:262`):

```python
abs_vr_pose = (self.ee_states[side]['origin']
               * self.fixed_teleop_to_ee.inverse()
               * tf_teleop
               * self.fixed_teleop_to_ee)
```

**已经排除的**:四元数 xyzw/wxyz 顺序(输入四元数在位置通道里根本不出现,
`p_cmd` 只依赖 `p_delta` 和 `R_o`);MPC / 仲裁 / 硬件侧(误差在
`/tiangong2pro/*_ee_vr/pose` 上就已存在,上面实验不用起 MPC 就能复现);
URDF 关节轴向与原点 rpy(两份从零手写的独立 FK 实现互差 `max|dR| = 1.9e-9`);
两段可复跑的脚本放在 `docs/teleop_frame_probe/`(`fk_tg2p_xr1.py` 解析真机 URDF 算 FK,
`verify-fk-independent.py` 是不依赖 scipy/urdf 库的独立复算,用来交叉验证前者);
滤波开关与通信延迟(误差是**旋转**不是滞后:1 mm 与 200 mm 推距下方向逐位相同)。

### 4.4 固定基座模型 —— 腰必须回零

`task.info` 里 `manipulatorModelType 0`(`DefaultManipulator`,固定基座),`removeJoints` 固定了
12 条腿 + `body_yaw_joint` + 3 个头关节。因此:

- **上电后必须先把腰摆到零位**再启动 MPC;
- 本机**没有脖子控制器**,`ros2_response.py` 里 head_up/head_down 被刻意去掉。

---

## 5. 真机启动顺序

```bash
./start_livekit.sh          # livekit-server --dev --bind 0.0.0.0 --port 7882
./start_livekit_srv.sh      # token 服务 :5000(依赖 .venv)
./start_control.sh          # 只有硬件:real_robot.launch.py,flock 单实例
./start_mpc.sh              # MPC/MRT + 仲裁(默认**不**起 RViz/robot_state_publisher,需 debug:=true):tiangong2pro_arm.launch.py
./start_data_collection.sh  # dora run tiangong2pro_data_collection.yaml
```

顺序的理由:头显需要先能拿到 token 与信令;硬件接口在 `/arm/status` 静默时**一条指令都不发**,
所以厂商 SDK 必须先跑;MPC/MRT 需要 `/joint_states`,由硬件栈提供。

`start_tiangong2pro_real.sh` 是更完整的一键替代,额外做了:

- **阶段 0 探活** `/arm/status`(:190-212),不通过就绝不往下走;
- 等控制器 active(:233)、等 `mobile_manipulator_mpc_policy` 出现(:290);
- **绝不去杀真机 SDK (`body_control`) 的进程**(:83)—— 那是机器人本体;
- `--staged` 只起硬件核对电机 ID。

> ⚠️ **不要手动 `ros2 topic pub /arm/cmd_pos`**。硬件插件以 100 Hz 持续下发,
> 手动 pub 会与之打架。`start_tiangong2pro_real.sh:260-261` 有明文警告。
> 根目录未跟踪的 `pro_arm_motors.py` 正是这样一个手动点动工具,用它之前先停掉硬件栈。

---

## 6. 坑位清单(均已核实)

### 6.1 仲裁契约是**隐式**的 —— 最容易踩

`/reference/pose` 的生产者**不发 `ctrl_name`**,于是:

1. `ctrlNameToPriority("")` 走 else 分支返回 `WBMPC_OTHER_CTRL`(30) —— `arbitration.hpp:66`
2. 构造函数已把 `WBMPC_OTHER_CTRL` 压栈 —— `arbitration.hpp:95`
3. 于是 `getCurrentPriority() == priority`,走 `default` 分支直接放行 —— `arbitration.hpp:186`

**后果一**:每条 VR 消息都会刷一条 `Invalid control name:` 的 WARN(`arbitration.hpp:118`),
日志噪音,不是故障。

**后果二(重要)**:优先级枚举里 1-9 的值**全都小于 30**,而 `apply()` 的
`default` 分支在 `getCurrentPriority() < priority` 时 `return -1`(丢弃,`arbitration.hpp:193`)。
也就是说**任何显式声明 `ctrl_name` 的控制源(优先级 1-9)都会被 VR 压住**。
将来接入 human_intervention / policy 时,这是第一处要改的地方。

### 6.2 控制模式没有实际语义

`cmd_config.yaml` 顶部注释里定义的 MotionLess=0 / PassiveMotion=1 / QuickFollow=2 /
SlowFollow=3 / FollowPoint=4 五种模式,以及 `human_interv` / `remote_operation` /
`automated_ctrl` / `policy_ctrl` 四个场景 —— **在当前代码中完全不起作用**:

- `loadCmdConfig()`(`astrabot_arbitration.cpp:195`)把 `cmd_config.json` 读进 `ctrl_config_`;
- 但 `ctrl_config_` 此后**从未被读取**;
- 发布控制模式的 `pubCtrlMode()` 调用点被注释掉了 —— `astrabot_arbitration.cpp:189`。

现在仲裁只做两件事:优先级栈 + 位姿原样转发。

### 6.3 launch 传的 `configPath` 是死参数

`launch/include/robot.launch.py:81-82` 给仲裁节点传的 `configPath` 默认指向
`<astrabot_arbitration>/config/config.json` —— 该目录下**只有 `cmd_config.json` 和
`cmd_config.yaml`,`config.json` 并不存在**;而且节点根本没读这个参数。
实际生效的是包内的 `config/cmd_config.json`(硬编码在 `astrabot_arbitration.cpp:198-199`)。

顺带一提,`.yaml` 并不是 `.json` 的同构副本:`json` 用嵌套的
`{"mode":{"left_arm":2,...},"config":{...},"delay_time":0.5}`(正好对应
`loadCmdConfig()` 的 `mode_data["mode"]` / `["config"]` 取值),而 `.yaml` 写成扁平的
`left_arm_mode: 2`。所以**改 `.yaml` 不会有任何效果** —— 它只是给人看的说明。

### 6.4 `bodyctrl_msgs/CMakeLists.txt` 里有一条已被证伪的注释

`src/bodyctrl_msgs/CMakeLists.txt` 关于 `MotorCtrl` 的注释仍写着:

> 位置模式 (`/arm/cmd_pos`) 在真机上机械臂不跟随, 这是备选通道。

而同一批未提交改动已在 `tiangong2pro_hardware/include/tiangong2pro_hardware/body_hw.hpp`
与 `tiangong2pro_real_control.xacro` 里注明:该结论已于 2026-09-20 被证伪 ——
当时是探针测量脚本的 bug,位置模式实际工作正常(`/arm/cmd_pos` 是**唯一**下发通道)。

**这条残留注释会误导下一个人去试"备选通道",建议清掉。**

### 6.5 `start_mpc.sh` 没有单实例锁

`start_control.sh:4-8` 有 `flock /tmp/astrabot-start-control.lock`,
但 `start_mpc.sh` **没有锁**,两者不互斥。重复执行可能起出两套 MPC/仲裁。

### 6.6 `ROS_DOMAIN_ID` 必须两栈一致

`start_data_collection.sh:4` 有一行被注释掉的 `#export ROS_DOMAIN_ID=4`。
脚本自身不设置该变量,靠环境继承 —— 所以 dora 栈与 ROS 栈必须在**同一个 domain** 下,
否则 `/reference/pose` 看不见对方。真机上这个值不是 0,启动前先确认。

---

## 7. 当前未提交改动一览

分支 `tiangong2pro-data-collection`。整批改动的意图很集中:
**从上一代 X1/astrabot 切到 tiangong2pro 真机,并把下发通道收敛为唯一的 `/arm/cmd_pos`。**

| 文件 | 改动 | 意图 |
|---|---|---|
| `start_control.sh` / `start_mpc.sh` | `source /opt/ros/astrabot/setup.bash` → `./install/setup.bash`;launch 换成 `real_robot.launch.py` / `tiangong2pro_arm.launch.py` | 脱离厂商预编译包,走本工作区自建的 tiangong2pro 栈 |
| `body_hw.cpp:123-137` | `arm_cmd_mode != "pos"` 直接报错返回 false,插件拒绝启动 | 把"以为还有第二条通道"的陈旧配置变成硬失败,而不是静默按位置模式跑 |
| `body_hw.hpp` / `tiangong2pro_real_control.xacro` | 只加注释 | 记录位置模式实测特性(稳态误差 0.00000 rad、恒定滞后 ~0.37°、停发即保持)与速度通道被删的理由 |
| `real_robot.launch.py:67-107` | xacro 展开后用 `re.subn` 把 `body_yaw_joint` 由 revolute 改成 fixed,`n != 1` 抛异常 | 见下方详解 |
| `bodyctrl_msgs/CMakeLists.txt` | 新增注册 7 条消息 | 为 `/bodycontrol_state` 诊断和三条备选通道留类型(插件一条都没实现) |
| `tiangong2pro_data_collection.yaml` | `LIVEKIT_SERVER_IP` 改为 `192.168.241.248` | DHCP 变址 |

### `body_yaw_joint` 改 fixed 的原因(值得单独理解)

硬件接口只注册 14 个臂关节,`/joint_states` 里**没有** `body_yaw_joint`
→ `robot_state_publisher` 不会发 `pelvis → waist_yaw_link` 这一段 TF
→ **整条 TF 链断开,双臂 TCP 取不到**。

改 fixed 后走 `/tf_static`,无条件发布,TF 链恢复。

- 代价:引入"腰在零位"的隐含前提,与 `task.info` 的 `removeJoints` 假设一致;
- 不改共享 URDF 的原因:仿真把 `body_yaw` 注册成受控关节,改了会破坏 Gazebo。

---

## 8. 相关文档

| 文档 | 内容 |
|---|---|
| `CLAUDE.md` | 工作区总览、构建、包职责 |
| `astrabot_data_collection-.../projects/robot_common/docs/astrabot_obs_action_api.md` | 395 行,含 mermaid 图,逐行讲 VR → `/reference/pose` 路径与 JSON 协议 |
| `astrabot_data_collection-.../projects/robot_data_collection/node/teleop/teleop_outputs.md` | VR 输出字段规格(`Action_R/L/Head` 8 维含义、所有按钮/轴/安全位) |
| `astrabot_data_collection-.../AGENTS.md` | dora monorepo 自身的工作说明 |
| `天工2.0 Pro上身 ROS2 SDK-250901.pdf` | 厂商 SDK 文档(`/arm/cmd_pos` 等话题定义) |

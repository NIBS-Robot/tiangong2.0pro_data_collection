# 天工 2.0 Pro 固定统一臂角解析逆解

独立 C++17 库。使用 Eigen 3.4，测试时用 Pinocchio 读取天工 URDF。库不发布关节指令。

## 使用

在下游 CMake 中使用 `find_package(tiangong2pro_analytical_ik REQUIRED)`，链接
`tiangong2pro_analytical_ik::arm_ik`。关节顺序为肩 pitch/roll/yaw、肘 pitch/yaw、腕 pitch/roll。角度使用弧度，距离使用米。输入位姿相对于 `waist_yaw_link`，旋转矩阵把 TCP 坐标向量转换到腰坐标系。

```cpp
#include <tiangong2pro_analytical_ik/arm_ik.hpp>
int main()
{
  using namespace tiangong2pro::analytical_ik;
  Joints q = Joints::Zero();
  q[3] = -1.0471975511965976;
  const State current = forward(Side::Left, q);
  if (!current.arm_angle) return 1;
  // Example per-frame cap in radians, supplied by the caller.
  const auto result = inverseContinuous(Side::Left, current.tcp, *current.arm_angle, q, 0.01);
  if (!result.joints) return 1;
  return result.status == Status::Success ? 0 : 1;
}
```

`forward` 支持计算限位外的有限关节角，供几何分析使用。非有限关节角抛出异常。
`inverse` 区分非法输入、几何不可达、共线时臂角无定义、指定臂角无合法分支和成功。
候选解未按连续性排序，不能把第一组解直接用于逐帧控制。肩部万向锁只返回一组等分代表解。

## 构型与连续选解

对任一合法候选关节向量调用 `configuration(q)` 可取得三个分支标识。下标从 1 开始，正负号对应旋转分解的分支，零表示分支合并。

| 字段 | 计算 | 含义 |
|---|---|---|
| shoulder | sign(cos q2) | YXZ 肩部构型，±90° 处合并 |
| elbow | sign(sin(q4 − phase)) | phase 约 −8.519°，根据实际偏置求得 |
| wrist | sign(cos q6) | ZYX 腕部构型，天工 J6 限位内恒为 +1 |

`inverseContinuous(side, tcp, arm_angle, previous, max_step)` 不保存内部状态。左右臂分别传入当前关节反馈或上次接受的解。调用方提供正的单帧步长上限，单位 rad，每个关节独立检查。臂角允许跨越 ±π，有限位的物理关节直接计算差值，不穿越限位绕行。

1. 先求指定臂角的合法候选。肩部万向锁处按 J1、J3 的耦合关系投影上一帧，检查相差整圈的可行分配。
2. 剔除任一关节超过步长的解。在剩余候选中优先保留原分支，分支合并处允许连续通过。相同优先级选择关节差平方和最小的解。
3. 成功时读取 `result.joints` 和 `result.configuration`。有解但全部超步长时返回 `StepExceeded`，不输出关节指令。所有失败均保留调用方上次有效状态，调用方应保持或重新规划目标，不要直接回退到首个候选。

该接口不搜索其他臂角，不插值或施加加速度约束。肩腕轴穿越竖直参考面切换点时仍可能拒绝大步长，肘完全伸直时仍返回 `UndefinedArmAngle`。

## 几何约定

- S 为肩三轴交点，E 为肘 pitch 原点，W 为腕 pitch 原点。按 URDF 保留两侧安装角 ±0.087266 和 68 mm 轴向平移。
- 局部向量 a = (0.020, 0, −0.300)，b = (−0.020, 0, −0.243)。在肩部旋转后，SW = a + Ry(q4)b。由点积求 q4 = atan2(a·(ŷ×b), a·b) ± acos((|SW|²−|a|²−|b|²)/(2|a||b|))。用真实三角形构造肩旋转，保留两处肘偏移。
- 采用 Fang 等（2025，第 3.3 节）跨肘分支统一定向参考面的思想。这里明确选腰坐标 +Z 在 SW 法平面上的投影为零臂角方向 v，u 为 S 指向 W 的单位向量。κ = atan2((E−S)·(u×v), (E−S)·v)。两个肘分支使用同一个 v。竖直时改用 +X，切换处不保证角度连续。与使用其他零位的算法交换 κ 前需换算。
- 简化模型令 W = TCP + 0.1048 R_TCP ẑ。将局部 SW 与肘径向基对齐至目标基后，肩按 YXZ 分解，腕按 ZYX 分解。J6 的另一分支必然越界。
- 同一组关节角下，真实与简化 TCP 位置差为 0.040 |sin(q7/2)| 米。J7 为零时两者一致，±95° 时约差 29.49 mm。姿态相同。此版本未补偿腕偏置，也未自动选择臂角或处理碰撞。

## 离线验证

在已构建 Pinocchio 和模型包的 Jazzy 容器工作区执行：

```bash
source /opt/ros/jazzy/setup.bash
source install/local_setup.bash
colcon build --base-paths src --packages-select tiangong2pro_analytical_ik --cmake-args -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
ctest --test-dir build/tiangong2pro_analytical_ik -V --no-tests=error
```

测试从 URDF 读取真实关节限位和几何。按实际腕 pitch 原点和 TCP 旋转生成简化目标，检查合法分支、原始构型恢复、臂角和正解误差。单独核对真实 TCP 位置差。模型或关节限位变更后应重新验证。

## 统一臂角可行区间

在固定 TCP 位姿下，使用 `feasibleArmAngles(side, tcp)` 获取所有满足关节限位的统一臂角。无需指定上一帧或角度步长。

```cpp
const auto domain = feasibleArmAngles(Side::Left, current.tcp);
if (domain.status == Status::Success) {
  for (const auto & branch : domain.branches) {
    for (const auto & range : branch.intervals) {
      if (current.arm_angle && range.contains(*current.arm_angle)) {
        // branch.configuration 是该臂角可用的一个全局构型。
      }
    }
  }
}
```

- `domain.intervals` 是所有构型的并集，按下界从小到大排列。`domain.branches` 保留每个构型的可行区间。
- 单位为弧度，跨越 ±π 的圆弧分成两段。用 `contains` 检查周期角度，端点容差 1e-12 rad。`include_lower`、`include_upper` 表示端点是否包含。上下界相等且两端均包含时为孤立解。
- 固定一个肘分支后，J4 与臂角无关，肩、腕旋转矩阵元素均为 A cos κ + B sin κ + C。利用 0、π/2、π 三处的值恢复系数。对 atan2(y,x) 型关节求 y cos θ − x sin θ = 0，对俯仰或横滚分解中的正弦项直接求限位交点。分割后逐段检查中点和每个边界，排除反向射线及不满足其他关节限位的根。
- 此处可行仅指当前等效球形腕模型的点位逆解满足关节限位。未计入碰撞、轨迹速度及腕偏置。肩部万向锁可单独形成构型 0 的孤立解。臂角无定义、超出几何工作空间、没有合法构型和非法输入分别返回对应状态及空区间。

## 自动选择臂角

`inverseOptimal` 从目标 TCP 位姿和上一帧关节角直接求下一帧，无需手动提供 κ。接口无状态，双臂分别保存参考关节角。以下示例假设 `target` 已经是腰坐标系下的下一帧目标。

```cpp
AngleWeights weights;
const auto next = inverseOptimal(Side::Left, target, previous, 0.015, weights);
if (next.joints) {
  previous = *next.joints;
  // next.arm_angle、next.configuration、next.cost 均有效。
}
```

单帧每个关节允许的最大变化量由调用者指定，单位 rad。0.015 是测试值。首先用关节硬限位与上一帧 ± 步长切分可行区间，再逐构型比较加权代价。普通关节位移直接相减。仅 κ 的变化使用最短圆周差。上次臂角在几何伸直处无定义时跳过该项。

| AngleWeights 字段 | 默认权重 | 代价项 |
|---|---:|---|
| motion | 1.0 | 七关节位移平方和 |
| arm_angle | 0.1 | 臂角变化平方 |
| limits | 0.01 | 距离关节限位不足 10° 时的归一化平方惩罚 |
| singularity | 0.01 | 肩、肘、腕分支合并附近的三角函数裕度惩罚，未计算雅可比条件数 |
| posture | 0.002 | 肩 Roll 参考左 +0.17、右 −0.17，肘 Pitch 参考 −π/3，其余参考 0 且系数为 1/4 |
| branch_change | 0.1 | 与上一帧相比发生非零构型符号翻转时加一次 |

权重需有限、非负，motion 必须大于零。构型切换是软惩罚。固定 TCP 下姿态仍可能逐帧调整，若需静止保持，可在上层冻结指令。肩部万向锁沿用连续选解的最近投影代表解。

每个区间评估可用端点、上次臂角、间距不超过 5° 的样点和孤立解，对采样局部极小值附近用黄金分割细化到 1e-6 rad 区间宽度。返回评估到的最低代价，非凸代价下不保证严格全局最优。几何或限位无解沿用原有状态码，存在合法构型但没有可用单帧解时返回 `StepExceeded`。不自动扩大步长，不对超限解截断。大幅目标需上层插值。此接口不发布控制命令。

## ROS 2 控制节点

在 Jazzy 容器的 /home/ws 目录执行 `bash start_tiangong2pro_rviz.sh solver:=analytical`。这会启动模拟关节反馈、robot_state_publisher、RViz 和一个控制节点。切换前退出已有仿真。省略 solver 或传入 `solver:=lqr` 使用 LQR。两个 launch 入口都在启动时选定同一个节点的求解模式，不能同时启动两个入口控制同一话题。

- 控制节点直接发布 `/reference/cmd`。String 中的 left_arm、right_arm 可独立更新，position 为 `waist_yaw_link` 坐标系下的绝对米制目标，orientation 为 xyzw 四元数。握键相对位姿已由上游处理。
- 解析模式要求 `/joint_states` 单帧含 14 个手臂关节。用 Pinocchio 计算上身到真实 TCP 的相对变换，无需腰角反馈。输出为 `/tiangong2pro_arm_forward_position_controller/commands` 的 Float64MultiArray，先左后右。
- 以实测 J7 估计 20 mm 腕偏置，将目标转换为等效球形腕模型输入。控制节点不施加线速度、角速度或关节速度限制，直接求解目标位姿；目标与当前指令位姿的位置差不超过 `position_deadband`（默认 0.5 mm）且姿态差不超过 `orientation_deadband`（默认 0.001 rad）时保持当前指令。全局搜索使用 `branch_change_weight`（默认 2.0）提高切换代价，且不同构型需连续 `branch_switch_cycles`（默认 5）个周期才允许切换；分支合并点的零符号视为连续。
- 200 Hz 是默认定时器频率，未提供硬实时调度保证。状态超过 state_timeout 时保持双臂，目标超过 reference_timeout 时保持相应手臂。角度优化使用 AngleWeights 默认值。LQR 权重与零空间配置只对 LQR 有效。
- 普通 `tiangong2pro_differential_ik.launch.py` 默认 publish_enabled=false。离线回归测试在构建该包时启用 BUILD_TESTING 后运行 `ctest --test-dir build/tiangong2pro_differential_ik --output-on-failure`。测试使用独立话题，无需启动真实机器人。

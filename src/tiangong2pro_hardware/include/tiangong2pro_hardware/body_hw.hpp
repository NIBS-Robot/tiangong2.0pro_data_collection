// Copyright (c) 2026
//
// 天工2.0 Pro 上身真机 ros2_control 硬件接口
//
// 把天工官方 SDK (bodyctrl_msgs) 包成 hardware_interface::SystemInterface,
// 复用 ForwardCommandController。启动时禁止写入，现场显式使能后才发送位置指令。
#ifndef TIANGONG2PRO_HARDWARE__BODY_HW_HPP_
#define TIANGONG2PRO_HARDWARE__BODY_HW_HPP_

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <hardware_interface/handle.hpp>
#include <hardware_interface/hardware_info.hpp>
#include <hardware_interface/system_interface.hpp>
#include <hardware_interface/types/hardware_component_interface_params.hpp>
#include <hardware_interface/types/hardware_interface_return_values.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/state.hpp>

#include <bodyctrl_msgs/msg/cmd_set_motor_position.hpp>
#include <bodyctrl_msgs/msg/motor_status_msg.hpp>
#include <bodyctrl_msgs/msg/power_board_key_status.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

namespace tiangong2pro_hardware
{

/// 关节数上界 (当前机型双臂 14 = 左 7 + 右 7, 常量本身留 2 个余量)。
/// 数组按此上界静态分配, 避免 RT 路径上的堆操作。
constexpr std::size_t kMaxJoints = 16;

/**
 * @brief 单个关节的配置, 全部来自 URDF 的逐关节 <param>。
 *
 * 三个量都挂在 <command_interface name="position"> 下 —— 这样参数天然与关节
 * 绑定, 不会错位, 且上机发现电机 ID 不对时只改 xacro、不用重编。
 */
struct JointConfig
{
  std::string name;
  std::uint16_t motor_id{0};   ///< 天工电机 ID (左臂 11..17, 右臂 21..27)
  double spd{0.5};             ///< 原样写进下发消息的 spd 字段 (驱动器侧限速)
  double cur{5.0};             ///< 原样写进下发消息的 cur 字段 [A]
};

class Tiangong2ProBodyHW : public hardware_interface::SystemInterface
{
public:
  RCLCPP_SHARED_PTR_DEFINITIONS(Tiangong2ProBodyHW)

  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareComponentInterfaceParams & params) override;

  hardware_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::return_type read(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;
  hardware_interface::return_type write(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  // ---- 参数解析 ----
  bool readCommonParams(const std::unordered_map<std::string, std::string> & p);
  bool readJointParams();

  /// 缓存接口句柄。**不能放在 on_init 里** —— 框架是在 on_init 返回之后才
  /// 依据 URDF 导出 state/command 接口的, 那时查找必然抛 "interface not found"。
  /// 因此这里做成惰性的: 第一次 read()/write() 调用时缓存, 之后只是一个 bool。
  bool ensureInterfaceHandles();

  // ---- ROS 回调 ----
  void statusCallback(const bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr msg);
  void estopCallback(const bodyctrl_msgs::msg::PowerBoardKeyStatus::SharedPtr msg);
  void clearEstopCallback(
    const std_srvs::srv::Trigger::Request::SharedPtr req,
    std_srvs::srv::Trigger::Response::SharedPtr res);

  /// 把 <param> 表里的条目取成 double/uint16, 缺省则返回 fallback 并告警。
  std::string paramOr(
    const std::unordered_map<std::string, std::string> & p, const std::string & key,
    const std::string & fallback);
  double paramDouble(
    const std::unordered_map<std::string, std::string> & p, const std::string & key,
    double fallback);
  std::uint16_t paramU16(
    const std::unordered_map<std::string, std::string> & p, const std::string & key,
    std::uint16_t fallback);

  /// seqlock 读出一致快照。pos 至少容纳 joints_.size() 个元素。
  void snapshotPositions(double * pos);

  // ---- 配置 (on_init 填充, 之后只读) ----
  std::vector<JointConfig> joints_;
  std::string arm_status_topic_{"/arm/status"};
  std::string arm_cmd_topic_{"/arm/cmd_pos"};
  std::string estop_topic_{"/power/board/key_status"};
  std::string clear_estop_service_{"~/clear_estop"};

  bool readyForOutput() const;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr enable_srv_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr command_watch_;
  std::atomic<std::int64_t> power_ns_{0}, command_ns_{0};
  std::atomic<bool> enabled_{false}, reset_output_{false};
  bool first_write_{true};  // 仅控制循环访问

  double status_timeout_ms_{500.0};   ///< 运行中 /arm/status 断流判据 (激活之后)
  /// 启动期"一帧都没收到"的宽限期。要比 status_timeout_ms_ 宽松得多:
  /// 运行中断流是紧急故障, 而启动期还夹着 DDS 发现, 几百毫秒根本不够。
  double status_startup_timeout_ms_{5000.0};

  // ---- ROS 实体 ----
  rclcpp::Executor::WeakPtr executor_;   ///< on_init 存下, on_configure 用来挂 node
  rclcpp::Node::SharedPtr node_;
  rclcpp::Publisher<bodyctrl_msgs::msg::CmdSetMotorPosition>::SharedPtr cmd_pub_;
  rclcpp::Subscription<bodyctrl_msgs::msg::MotorStatusMsg>::SharedPtr status_sub_;
  rclcpp::Subscription<bodyctrl_msgs::msg::PowerBoardKeyStatus>::SharedPtr estop_sub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr clear_estop_srv_;
  bodyctrl_msgs::msg::CmdSetMotorPosition cmd_msg_;   ///< 预分配, RT 路径复用

  // ---- 接口句柄 (首次 read()/write() 缓存, 之后 RT 路径上零字符串查找) ----
  std::array<hardware_interface::StateInterface::SharedPtr, kMaxJoints> pos_state_handle_;
  std::array<hardware_interface::StateInterface::SharedPtr, kMaxJoints> vel_state_handle_;
  std::array<hardware_interface::CommandInterface::SharedPtr, kMaxJoints> pos_cmd_handle_;
  bool handles_cached_{false};

  // ---- 状态方向: /arm/status 回调写 -> read() 读 (seqlock) ----
  std::atomic<std::uint32_t> status_seq_{0};
  std::array<std::atomic<double>, kMaxJoints> rx_pos_{};
  std::array<std::atomic<double>, kMaxJoints> rx_vel_{};
  std::atomic<std::int64_t> status_stamp_ns_{0};
  std::atomic<bool> status_seen_{false};

  // ---- 急停与激活状态 ----
  std::atomic<bool> estop_latched_{false};   ///< 闩锁, 只能手动 ~/clear_estop 复位
  std::atomic<bool> estop_active_{false};    ///< 当前 is_estop || is_remote_estop
  std::atomic<bool> active_{false};
  std::atomic<std::int64_t> t_activated_ns_{0};   ///< 0 = 未激活
};

}  // namespace tiangong2pro_hardware

#endif  // TIANGONG2PRO_HARDWARE__BODY_HW_HPP_

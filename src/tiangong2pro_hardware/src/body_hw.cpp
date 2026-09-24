// Copyright (c) 2026
//
// 天工2.0 Pro 上身真机 ros2_control 硬件接口实现。
// 设计取舍与"纯转发层"的边界说明见 include/tiangong2pro_hardware/body_hw.hpp。

#include "tiangong2pro_hardware/body_hw.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include <hardware_interface/types/hardware_interface_type_values.hpp>
#include <pluginlib/class_list_macros.hpp>

namespace tiangong2pro_hardware
{

namespace
{
/// 取当前时刻的纳秒计数, 用系统时钟 (回调线程与 RT 线程都能安全调用)。
std::int64_t nowNs()
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
           std::chrono::system_clock::now().time_since_epoch())
    .count();
}
}  // namespace

// ============================================================================
// 参数解析
// ============================================================================

std::string Tiangong2ProBodyHW::paramOr(
  const std::unordered_map<std::string, std::string> & p, const std::string & key,
  const std::string & fallback)
{
  const auto it = p.find(key);
  if (it == p.end() || it->second.empty()) {
    return fallback;
  }
  return it->second;
}

double Tiangong2ProBodyHW::paramDouble(
  const std::unordered_map<std::string, std::string> & p, const std::string & key,
  double fallback)
{
  const auto it = p.find(key);
  if (it == p.end() || it->second.empty()) {
    RCLCPP_WARN(
      get_logger(), "缺少参数 '%s', 取默认值 %g。请检查 URDF 的 <param> 配置。",
      key.c_str(), fallback);
    return fallback;
  }
  try {
    return std::stod(it->second);
  } catch (const std::exception &) {
    RCLCPP_ERROR(
      get_logger(), "参数 '%s' = '%s' 无法解析为浮点数, 取默认值 %g。",
      key.c_str(), it->second.c_str(), fallback);
    return fallback;
  }
}

std::uint16_t Tiangong2ProBodyHW::paramU16(
  const std::unordered_map<std::string, std::string> & p, const std::string & key,
  std::uint16_t fallback)
{
  const auto it = p.find(key);
  if (it == p.end() || it->second.empty()) {
    RCLCPP_WARN(
      get_logger(), "缺少参数 '%s', 取默认值 %u。请检查 URDF 的 <param> 配置。",
      key.c_str(), static_cast<unsigned>(fallback));
    return fallback;
  }
  try {
    const auto v = std::stoul(it->second);
    if (v > 0xFFFFu) {
      RCLCPP_ERROR(
        get_logger(), "参数 '%s' = '%s' 超出 uint16 范围, 取默认值 %u。",
        key.c_str(), it->second.c_str(), static_cast<unsigned>(fallback));
      return fallback;
    }
    return static_cast<std::uint16_t>(v);
  } catch (const std::exception &) {
    RCLCPP_ERROR(
      get_logger(), "参数 '%s' = '%s' 无法解析为整数, 取默认值 %u。",
      key.c_str(), it->second.c_str(), static_cast<unsigned>(fallback));
    return fallback;
  }
}

bool Tiangong2ProBodyHW::readCommonParams(
  const std::unordered_map<std::string, std::string> & p)
{
  arm_status_topic_ = paramOr(p, "arm_status_topic", arm_status_topic_);
  arm_cmd_topic_ = paramOr(p, "arm_cmd_topic", arm_cmd_topic_);
  estop_topic_ = paramOr(p, "estop_topic", estop_topic_);
  clear_estop_service_ = paramOr(p, "clear_estop_service", clear_estop_service_);
  status_timeout_ms_ = paramDouble(p, "status_timeout_ms", status_timeout_ms_);
  status_startup_timeout_ms_ =
    paramDouble(p, "status_startup_timeout_ms", status_startup_timeout_ms_);
  return true;
}

bool Tiangong2ProBodyHW::readJointParams()
{
  if (info_.joints.empty()) {
    RCLCPP_ERROR(get_logger(), "URDF 中没有声明任何关节。");
    return false;
  }
  if (info_.joints.size() > kMaxJoints) {
    RCLCPP_ERROR(
      get_logger(), "关节数 %zu 超过本插件上界 %zu。", info_.joints.size(), kMaxJoints);
    return false;
  }

  joints_.clear();
  joints_.reserve(info_.joints.size());
  std::vector<std::uint16_t> seen_ids;

  for (const auto & joint : info_.joints) {
    JointConfig cfg;
    cfg.name = joint.name;

    const hardware_interface::InterfaceInfo * pos_if = nullptr;
    for (const auto & ci : joint.command_interfaces) {
      if (ci.name == hardware_interface::HW_IF_POSITION) {
        pos_if = &ci;
        break;
      }
    }
    if (pos_if == nullptr) {
      RCLCPP_ERROR(
        get_logger(), "关节 '%s' 没有声明 position command interface。", joint.name.c_str());
      return false;
    }

    const auto & p = pos_if->parameters;
    cfg.motor_id = paramU16(p, "motor_id", 0);
    cfg.spd = paramDouble(p, "spd", cfg.spd);
    cfg.cur = paramDouble(p, "cur", cfg.cur);

    // motor_id = 0 意味着参数没配上。发 name=0 会打到不存在的电机上, 必须拦住。
    if (cfg.motor_id == 0) {
      RCLCPP_ERROR(
        get_logger(),
        "关节 '%s' 的 motor_id 未配置 (为 0)。请在 URDF 的 "
        "<command_interface name=\"position\"> 下加 <param name=\"motor_id\">。",
        joint.name.c_str());
      return false;
    }
    for (const auto id : seen_ids) {
      if (id == cfg.motor_id) {
        RCLCPP_ERROR(
          get_logger(), "motor_id %u 被多个关节重复使用 (至少 '%s')。",
          static_cast<unsigned>(cfg.motor_id), joint.name.c_str());
        return false;
      }
    }
    seen_ids.push_back(cfg.motor_id);

    RCLCPP_INFO(
      get_logger(), "关节[%zu] %-24s motor_id=%-3u spd=%.4f cur=%.2f",
      joints_.size(), cfg.name.c_str(), static_cast<unsigned>(cfg.motor_id),
      cfg.spd, cfg.cur);

    joints_.push_back(cfg);
  }
  return true;
}

bool Tiangong2ProBodyHW::ensureInterfaceHandles()
{
  if (handles_cached_) {
    return true;
  }
  try {
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      const auto & n = joints_[i].name;
      // 找不到时抛 std::runtime_error (例如 URDF 里漏声明了 state_interface)。
      pos_state_handle_[i] = get_state_interface_handle(
        n + "/" + hardware_interface::HW_IF_POSITION);
      vel_state_handle_[i] = get_state_interface_handle(
        n + "/" + hardware_interface::HW_IF_VELOCITY);
      pos_cmd_handle_[i] = get_command_interface_handle(
        n + "/" + hardware_interface::HW_IF_POSITION);
    }
  } catch (const std::exception & e) {
    RCLCPP_ERROR_THROTTLE(
      get_logger(), *get_clock(), 5000,
      "查找接口句柄失败 (会重试): %s —— 检查 URDF 是否为每个关节声明了 "
      "position/velocity state_interface 与 position command_interface。",
      e.what());
    return false;
  }
  handles_cached_ = true;
  RCLCPP_INFO(get_logger(), "接口句柄已缓存 (%zu 个关节)", joints_.size());
  return true;
}

// ============================================================================
// 生命周期
// ============================================================================

hardware_interface::CallbackReturn Tiangong2ProBodyHW::on_init(
  const hardware_interface::HardwareComponentInterfaceParams & params)
{
  // 基类默认实现会把 params.hardware_info 落到 info_; 这里再显式赋一次作为兜底。
  const auto base_ret = hardware_interface::SystemInterface::on_init(params);
  if (base_ret != hardware_interface::CallbackReturn::SUCCESS) {
    return base_ret;
  }
  info_ = params.hardware_info;
  executor_ = params.executor;   // on_configure 里要用它把 node 挂进 CM 的执行器

  if (!readCommonParams(info_.hardware_parameters)) {
    return hardware_interface::CallbackReturn::ERROR;
  }
  if (!readJointParams()) {
    return hardware_interface::CallbackReturn::ERROR;
  }

  // 注: 接口句柄不在这里查 —— 框架是 on_init 返回之后才导出 state/command 接口的,
  //     此刻查必然 "interface not found"。改由 ensureInterfaceHandles() 在
  //     首次 read()/write() 时惰性缓存。

  for (std::size_t i = 0; i < kMaxJoints; ++i) {
    // "未知" 用 NaN 表示, **不能**用 0.0: /arm/status 里缺哪个电机, 那个关节就
    // 一直是 NaN, 而 0.0 是一个看起来完全合理的角度。NaN 会被下游识别为"不知道",
    // 0.0 不会。
    rx_pos_[i].store(std::numeric_limits<double>::quiet_NaN(), std::memory_order_relaxed);
    rx_vel_[i].store(std::numeric_limits<double>::quiet_NaN(), std::memory_order_relaxed);
  }

  RCLCPP_INFO(
    get_logger(),
    "初始化完成: %zu 个臂关节 | status=%s cmd=%s estop=%s 断流阈值=%.0f ms (启动期 %.0f ms)",
    joints_.size(), arm_status_topic_.c_str(), arm_cmd_topic_.c_str(), estop_topic_.c_str(),
    status_timeout_ms_, status_startup_timeout_ms_);
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn Tiangong2ProBodyHW::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  node_ = get_node();
  if (!node_) {
    RCLCPP_ERROR(
      get_logger(),
      "get_node() 返回空, 无法创建 ROS 实体。请确认 ros2_control 版本支持 "
      "HardwareComponentInterface::get_node()。");
    return hardware_interface::CallbackReturn::ERROR;
  }

  // 订阅一律 best-effort: 它对 reliable 和 best-effort 的发布者都兼容,
  // 而 reliable 订阅者遇到 best-effort 发布者会静默不建连。
  const auto sub_qos = rclcpp::QoS(10).best_effort();
  // 发布用 reliable: reliable 发布者能匹配任意订阅者, 兼容性最好。
  const auto pub_qos = rclcpp::QoS(10).reliable();

  cmd_pub_ = node_->create_publisher<bodyctrl_msgs::msg::CmdSetMotorPosition>(
    arm_cmd_topic_, pub_qos);
  cmd_msg_.cmds.resize(joints_.size());   // 预分配, write() 里不再分配

  status_sub_ = node_->create_subscription<bodyctrl_msgs::msg::MotorStatusMsg>(
    arm_status_topic_, sub_qos,
    [this](bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr msg) { statusCallback(msg); });

  if (!estop_topic_.empty()) {
    estop_sub_ = node_->create_subscription<bodyctrl_msgs::msg::PowerBoardKeyStatus>(
      estop_topic_, sub_qos,
      [this](bodyctrl_msgs::msg::PowerBoardKeyStatus::SharedPtr msg) { estopCallback(msg); });
  }

  clear_estop_srv_ = node_->create_service<std_srvs::srv::Trigger>(
    clear_estop_service_,
    [this](
      const std_srvs::srv::Trigger::Request::SharedPtr req,
      std_srvs::srv::Trigger::Response::SharedPtr res) { clearEstopCallback(req, res); });

  // 把本组件的 node 挂到 controller_manager 的执行器上, 回调才会被 spin 到。
  // 基类不会自动做这件事 —— params.executor 就是为此提供的。
  if (auto executor = executor_.lock()) {
    try {
      executor->add_node(node_);
    } catch (const std::exception & e) {
      // 已经加过会抛, 不算错误。但必须留下可见记录: node 没被 spin 的表现是
      // "订阅建好了却永远收不到数据", 极难排查, 不能只写 DEBUG。
      RCLCPP_WARN(get_logger(), "executor->add_node 未生效 (通常表示已添加): %s", e.what());
    }
  } else {
    RCLCPP_ERROR(
      get_logger(),
      "controller_manager 的 executor 已失效, 无法挂载 node —— 回调不会被 spin, "
      "状态与软急停都不会生效。");
    return hardware_interface::CallbackReturn::ERROR;
  }

  RCLCPP_INFO(
    get_logger(), "已配置: node='%s' 订阅 %s / %s, 发布 %s, 服务 %s",
    node_->get_name(), arm_status_topic_.c_str(), estop_topic_.c_str(),
    arm_cmd_topic_.c_str(), clear_estop_service_.c_str());
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn Tiangong2ProBodyHW::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  // 激活是接口句柄的最后一道保证点: 到这里框架一定已经导出完接口了。
  if (!ensureInterfaceHandles()) {
    RCLCPP_ERROR(get_logger(), "拒绝激活: 接口句柄不可用 (见上一条错误)。");
    return hardware_interface::CallbackReturn::ERROR;
  }

  // 注: 这里**不能**因为"还没收到 /arm/status"就拒绝激活。
  //   controller_manager 在启动时连续调用 configure() 与 activate()
  //   (实测间隔 ~20 µs), 任何订阅回调都来不及跑, status_seen_ 必然是 false ——
  //   拒绝激活会让真机链路永远起不来。而且 activate() 是在 CM 自己的回调线程上
  //   跑的, 在这里阻塞等待会和 /arm/status 回调抢同一个执行器, 直接死锁。
  //
  //   本层不做 arming (首条指令不取实测位置), 所以没有"拿到实测位置之前不发指令"
  //   这条保护 —— write() 激活后立刻按 command interface 上的值下发。若 SDK 压根
  //   没跑, read() 会在激活后 status_startup_timeout_ms_ (默认 5 s) 内报 ERROR。
  if (!status_seen_.load(std::memory_order_acquire)) {
    RCLCPP_WARN(
      get_logger(),
      "激活时尚未收到 '%s' 的数据: 还没有实测关节角。本层不做 arming, write() 会"
      "立即按 command interface 上的初值下发 —— 请确认上游 (MPC/MRT) 已就绪并把"
      "参考置为当前位姿, 否则首个周期机械臂会朝控制器初值跳。同时确认真机 SDK "
      "(body_control) 已在运行。",
      arm_status_topic_.c_str());
  }

  t_activated_ns_.store(nowNs(), std::memory_order_relaxed);
  estop_latched_.store(false, std::memory_order_relaxed);
  active_.store(true, std::memory_order_release);

  RCLCPP_INFO(get_logger(), "已激活: 每个 write() 周期原样转发位置指令到 %s。",
    arm_cmd_topic_.c_str());
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn Tiangong2ProBodyHW::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  active_.store(false, std::memory_order_release);
  t_activated_ns_.store(0, std::memory_order_relaxed);

  // 位置模式在这里不需要补发任何东西: 它是绝对目标, 停发指令臂就停在最后位置,
  // 连被 kill -9 强杀也一样安全。
  RCLCPP_WARN(
    get_logger(), "已失活: 停止向 %s 发送指令, 真机将保持最后一条指令的位置。",
    arm_cmd_topic_.c_str());
  return hardware_interface::CallbackReturn::SUCCESS;
}

// ============================================================================
// ROS 回调
// ============================================================================

void Tiangong2ProBodyHW::statusCallback(const bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr msg)
{
  // 先在本线程栈上按 motor_id 归位, 再一次性写进 seqlock 保护的共享区。
  double pos[kMaxJoints] = {};
  double vel[kMaxJoints] = {};
  bool seen[kMaxJoints] = {};

  for (const auto & s : msg->status) {
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      if (joints_[i].motor_id == s.name) {
        if (std::isfinite(s.pos)) {
          pos[i] = s.pos;
          vel[i] = std::isfinite(s.speed) ? s.speed : 0.0;
          seen[i] = true;
        }
        break;
      }
    }
  }

  status_seq_.fetch_add(1, std::memory_order_release);
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    // 本条消息里没出现的关节保留上一次的值 (不是清零)。
    if (seen[i]) {
      rx_pos_[i].store(pos[i], std::memory_order_relaxed);
      rx_vel_[i].store(vel[i], std::memory_order_relaxed);
    }
  }
  status_seq_.fetch_add(1, std::memory_order_release);
  status_stamp_ns_.store(nowNs(), std::memory_order_release);
  status_seen_.store(true, std::memory_order_release);
}

void Tiangong2ProBodyHW::estopCallback(
  const bodyctrl_msgs::msg::PowerBoardKeyStatus::SharedPtr msg)
{
  const bool active = msg->is_estop.data || msg->is_remote_estop.data;
  estop_active_.store(active, std::memory_order_relaxed);

  if (active && !estop_latched_.exchange(true, std::memory_order_acq_rel)) {
    RCLCPP_ERROR(
      get_logger(),
      "检测到急停 (is_estop=%d is_remote_estop=%d): 已闩锁并停止下发指令。"
      "排除后需手动调用 '%s' 复位。",
      static_cast<int>(msg->is_estop.data), static_cast<int>(msg->is_remote_estop.data),
      clear_estop_service_.c_str());
  }
  if (!msg->is_power_on.data) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000, "%s 报告 is_power_on=false (机体未上电)。",
      estop_topic_.c_str());
  }
}

void Tiangong2ProBodyHW::clearEstopCallback(
  const std_srvs::srv::Trigger::Request::SharedPtr /*req*/,
  std_srvs::srv::Trigger::Response::SharedPtr res)
{
  const bool still_active = estop_active_.load(std::memory_order_relaxed);
  estop_latched_.store(false, std::memory_order_release);
  res->success = true;
  res->message = still_active
    ? "急停闩锁已清除, 但 " + estop_topic_ + " 仍报告急停有效 —— 指令会再次被冻结。"
    : "急停闩锁已清除。";
  RCLCPP_WARN(get_logger(), "%s", res->message.c_str());
}

// ============================================================================
// RT 循环
// ============================================================================

void Tiangong2ProBodyHW::snapshotPositions(double * pos)
{
  // seqlock 读: 奇数序号表示写者正在写; 前后两次序号相同才认为读到的是一致快照。
  for (;;) {
    const std::uint32_t s1 = status_seq_.load(std::memory_order_acquire);
    if (s1 & 1u) {
      continue;   // 写者进行中, 重试
    }
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      pos[i] = rx_pos_[i].load(std::memory_order_relaxed);
    }
    if (status_seq_.load(std::memory_order_acquire) == s1) {
      break;
    }
  }
}

hardware_interface::return_type Tiangong2ProBodyHW::read(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  if (!ensureInterfaceHandles()) {
    return hardware_interface::return_type::ERROR;
  }

  const auto stamp = status_stamp_ns_.load(std::memory_order_acquire);
  if (stamp == 0) {
    // 一条数据都还没收到。激活前不算故障 (启动期间订阅刚建好是正常的);
    // 激活后超过宽限期还是收不到, 就是真机 SDK 没跑 / 话题名不对 /
    // DDS 类型不匹配 —— 这时必须报 ERROR 让 CM 停下来, 而不是静静坐着。
    // 宽限期用 status_startup_timeout_ms_ 而不是 status_timeout_ms_:
    // 启动期还要等 DDS 发现, 拿运行中断流的 500 ms 去卡会误杀。
    const auto t_act = t_activated_ns_.load(std::memory_order_relaxed);
    if (active_.load(std::memory_order_acquire) && t_act != 0 &&
      static_cast<double>(nowNs() - t_act) / 1e6 > status_startup_timeout_ms_)
    {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "激活后已超过 %.0f ms 收不到 '%s' 的任何数据: 真机 SDK (body_control) 未运行, "
        "或话题名/QoS/DDS 类型不匹配。",
        status_startup_timeout_ms_, arm_status_topic_.c_str());
      return hardware_interface::return_type::ERROR;
    }
    return hardware_interface::return_type::OK;
  }
  const double age_ms = static_cast<double>(nowNs() - stamp) / 1e6;
  if (age_ms > status_timeout_ms_) {
    // 只有在已经激活之后丢数据才算故障 (此时停止更新循环是正确的安全动作);
    // 激活前丢数据不该阻止启动流程。
    if (active_.load(std::memory_order_acquire)) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 1000, "'%s' 已 %.0f ms 无数据 (阈值 %.0f ms)。",
        arm_status_topic_.c_str(), age_ms, status_timeout_ms_);
      return hardware_interface::return_type::ERROR;
    }
    return hardware_interface::return_type::OK;
  }

  double pos[kMaxJoints];
  double vel[kMaxJoints];
  snapshotPositions(pos);
  // 速度与位置在同一次快照内一致性要求不高, 单独再取一次即可。
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    vel[i] = rx_vel_[i].load(std::memory_order_relaxed);
  }

  for (std::size_t i = 0; i < joints_.size(); ++i) {
    // wait_until_set=false: 非阻塞, 这是 RT 路径。
    set_state(pos_state_handle_[i], pos[i], false);
    set_state(vel_state_handle_[i], vel[i], false);
  }
  return hardware_interface::return_type::OK;
}

hardware_interface::return_type Tiangong2ProBodyHW::write(
  const rclcpp::Time & time, const rclcpp::Duration & /*period*/)
{
  if (!active_.load(std::memory_order_acquire)) {
    return hardware_interface::return_type::OK;
  }
  if (!ensureInterfaceHandles()) {
    return hardware_interface::return_type::ERROR;
  }

<<<<<<< HEAD
  // 软急停闩锁: 冻结下发。位置模式是绝对目标, 不发布 = 臂停在原处, 因此这里
  // 直接 return, 不需要补发任何"保持"指令。
  if (estop_latched_.load(std::memory_order_relaxed)) {
    RCLCPP_ERROR_THROTTLE(
      get_logger(), *get_clock(), 2000,
      "急停闩锁中: 已停止下发指令 (调用 '%s' 复位)。", clear_estop_service_.c_str());
=======
  const double t = time.seconds();
  const double dt = period.seconds();

  // ---- 门 1: 软急停闩锁 ----
  const bool estop = estop_latched_.load(std::memory_order_relaxed);

  // ---- 门 2: 指令看门狗 (堵住"MPC 挂了但控制器还在按旧值发指令"这条路) ----
  bool watchdog = false;
  if (command_watchdog_ms_ > 0.0) {
    const auto hb = last_hb_ns_.load(std::memory_order_acquire);
    // hb == 0 表示上游从没发过指令 (MPC 还没起), 这与"发过又断了"要区分开:
    // 两者的安全动作都是保持当前位置, 但后者才是真故障、值得报 ERROR。
    const bool never_started = (hb == 0);
    watchdog = never_started ||
      (static_cast<double>(nowNs() - hb) / 1e6 > command_watchdog_ms_);
    if (watchdog && !watchdog_tripped_.exchange(true, std::memory_order_acq_rel)) {
      if (never_started) {
        RCLCPP_WARN(
          get_logger(), "'%s' 尚无数据 (上游 MPC/MRT 未启动): 保持当前位置。",
          cmd_listen_topic_.c_str());
      } else {
        RCLCPP_ERROR(
          get_logger(), "'%s' 超过 %.0f ms 无数据: 冻结指令, 等待上游恢复。",
          cmd_listen_topic_.c_str(), command_watchdog_ms_);
      }
    } else if (!watchdog && watchdog_tripped_.exchange(false, std::memory_order_acq_rel)) {
      RCLCPP_WARN(get_logger(), "'%s' 恢复, 解除冻结。", cmd_listen_topic_.c_str());
    }
  }

  // ---- 门 3 + 4: 取指令并限幅 ----
  // hold (estop / watchdog / 未 armed) 时不推进 last_sent_, 指令冻结在最后一个安全值。
  // 注意两种"冻结"的下游行为不同:
  //   * 未 armed: 下面的抽帧发布段直接 return, 一条指令都不发 —— 没有"重发"这回事;
  //   * estop / watchdog: 仍以 command_publish_rate_ 重发这个冻结值。
  // 重发只是为了让真机侧始终握有最新的绝对目标: estop 解除、驱动器重连之后无需额外的恢复指令。
  const bool hold = estop || watchdog || !armed_.load(std::memory_order_relaxed);

  if (armed_.load(std::memory_order_relaxed)) {
    const double scale = rampScale(t);
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      double target = 0.0;
      if (!get_command(pos_cmd_handle_[i], target, false)) {
        continue;
      }
      if (!std::isfinite(target)) {
        continue;
      }
      const auto & cfg = joints_[i];
      target = std::clamp(target, cfg.pos_min, cfg.pos_max);
      if (!hold) {
        if (dt > 0.0) {
          // 限速取 min(关节物理上限, default_spd_limit):
          // 让 default_spd_limit 同时管住"上位机允许的步长"和"下发给驱动器的
          // spd 字段", 操作员只需要调一个旋钮。
          const double v_max = std::min(cfg.max_vel, default_spd_limit_);
          // dt 加个上界: 万一 controller_manager 循环卡了 1 s, 不能因此允许
          // 一个 1 秒份量的大跳变。
          const double step_dt = std::min(dt, 0.1);
          const double max_step = v_max * scale * step_dt;
          target = std::clamp(target, last_sent_[i] - max_step, last_sent_[i] + max_step);
        } else {
          target = last_sent_[i];   // dt 异常时不推进, 保持
        }
      } else {
        target = last_sent_[i];
      }
      last_sent_[i] = target;
    }
  }

  // ---- 抽帧发布 ----
  const double min_period = 1.0 / command_publish_rate_;
  if (last_pub_t_ >= 0.0 && (t - last_pub_t_) < min_period) {
>>>>>>> 8b8a8dd (修改了过时的注释,修改了错误的CMake配置)
    return hardware_interface::return_type::OK;
  }

  // 纯转发: command interface 上有什么就发什么, 不限幅、不限速、不做斜坡。
  // 取不到句柄/句柄未就绪的关节保留上一周期的值 (cmd_msg_ 是复用的)。
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    double target = 0.0;
    if (!get_command(pos_cmd_handle_[i], target, false)) {
      continue;
    }
    const auto & cfg = joints_[i];
    auto & c = cmd_msg_.cmds[i];
    c.name = cfg.motor_id;
    c.pos = static_cast<float>(target);
    c.spd = static_cast<float>(cfg.spd);
    c.cur = static_cast<float>(cfg.cur);
  }

  cmd_msg_.header.stamp = time;
  cmd_pub_->publish(cmd_msg_);
  return hardware_interface::return_type::OK;
}

}  // namespace tiangong2pro_hardware

PLUGINLIB_EXPORT_CLASS(
  tiangong2pro_hardware::Tiangong2ProBodyHW, hardware_interface::SystemInterface)

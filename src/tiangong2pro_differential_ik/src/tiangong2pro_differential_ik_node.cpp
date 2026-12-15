#include "tiangong2pro_differential_ik/differential_ik_lqr.hpp"

#include "tiangong2pro_analytical_ik/arm_ik.hpp"

#include <Eigen/Geometry>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{

namespace ik = tiangong2pro::analytical_ik;
using tiangong2pro::differential_ik::LqrConfig;
using boost::property_tree::ptree;

constexpr std::size_t kArmJointCount = 7;
constexpr std::size_t kCommandCount = 14;

const std::array<std::string, kCommandCount> kArmJointNames = {
  "shoulder_pitch_l_joint", "shoulder_roll_l_joint", "shoulder_yaw_l_joint",
  "elbow_pitch_l_joint", "elbow_yaw_l_joint", "wrist_pitch_l_joint",
  "wrist_roll_l_joint", "shoulder_pitch_r_joint", "shoulder_roll_r_joint",
  "shoulder_yaw_r_joint", "elbow_pitch_r_joint", "elbow_yaw_r_joint",
  "wrist_pitch_r_joint", "wrist_roll_r_joint"};

struct PoseTarget
{
  Eigen::Vector3d position;
  Eigen::Quaterniond orientation;
  std::chrono::steady_clock::time_point received_at;
};

struct ArmChain
{
  std::string name;
  pinocchio::FrameIndex frame_id{0};
  std::vector<double> posture_reference;
  std::vector<Eigen::Index> q_indices;
  std::vector<Eigen::Index> v_indices;
};

double clampJoint(double value, double lower, double upper)
{
  return std::max(lower, std::min(value, upper));
}

Eigen::Vector3d rotationError(const Eigen::Matrix3d & desired, const Eigen::Matrix3d & current)
{
  const Eigen::AngleAxisd error(desired * current.transpose());
  return error.angle() * error.axis();
}

}  // namespace

class DifferentialIkNode final : public rclcpp::Node
{
public:
  DifferentialIkNode()
  : Node("tiangong2pro_differential_ik")
  {
    const auto solver = declare_parameter<std::string>("solver", "lqr");
    if (solver != "lqr" && solver != "analytical") {
      throw std::invalid_argument("solver must be lqr or analytical");
    }
    analytical_ = solver == "analytical";
    urdf_file_ = declare_parameter<std::string>("urdfFile", "");
    command_topic_ = declare_parameter<std::string>(
      "command_topic", "/tiangong2pro_arm_forward_position_controller/commands");
    publish_enabled_ = declare_parameter<bool>("publish_enabled", false);
    const double rate_hz = declare_parameter<double>("rate", 200.0);
    state_timeout_ = declare_parameter<double>("state_timeout", 0.10);
    reference_timeout_ = declare_parameter<double>("reference_timeout", 0.20);

    lqr_config_.position_weight = declare_parameter<double>("position_weight", lqr_config_.position_weight);
    lqr_config_.orientation_weight = declare_parameter<double>("orientation_weight", lqr_config_.orientation_weight);
    lqr_config_.velocity_weight = declare_parameter<double>("velocity_weight", lqr_config_.velocity_weight);
    lqr_config_.max_linear_speed = declare_parameter<double>("max_linear_speed", 0.25);
    lqr_config_.max_angular_speed = declare_parameter<double>("max_angular_speed", 0.75);
    lqr_config_.max_joint_speed = declare_parameter<double>("max_joint_speed", 2.0);

    if (urdf_file_.empty()) {
      throw std::invalid_argument("urdfFile must point to the robot URDF");
    }
    if (!std::isfinite(rate_hz) || rate_hz <= 0.0 || state_timeout_ <= 0.0 || reference_timeout_ <= 0.0) {
      throw std::invalid_argument("rate and timeout parameters must be positive");
    }
    for (double value : {state_timeout_, reference_timeout_, lqr_config_.max_joint_speed,
        lqr_config_.max_linear_speed, lqr_config_.max_angular_speed}) {
      if (!std::isfinite(value) || value <= 0) {
        throw std::invalid_argument("Timeouts and speed limits must be finite and positive");
      }
    }
    control_period_ = 1.0 / rate_hz;

    pinocchio::urdf::buildModel(urdf_file_, model_);
    data_ = pinocchio::Data(model_);
    q_state_ = pinocchio::neutral(model_);
    q_command_ = q_state_;

    left_arm_ = makeChain(
      "left_arm", "left_tcp_link",
      std::vector<std::string>(
        kArmJointNames.begin(), kArmJointNames.begin() + kArmJointCount));
    right_arm_ = makeChain(
      "right_arm", "right_tcp_link",
      std::vector<std::string>(
        kArmJointNames.begin() + kArmJointCount, kArmJointNames.end()));
    buildJointIndex();
    if (analytical_) {
      waist_frame_ = model_.getFrameId("waist_yaw_link");
      if (waist_frame_ == model_.nframes || !joint_q_index_.count("body_yaw_joint")) {
        throw std::invalid_argument("Analytical IK requires Tiangong waist feedback");
      }
    }
    const bool enabled = declare_parameter<bool>("nullspace_enabled", false);
    const double gain = declare_parameter<double>("nullspace_gain", 1.5);
    lqr_config_.nullspace_max_speed = declare_parameter<double>("nullspace_max_speed", 0.5);
    posture_weights_ = declare_parameter<std::vector<double>>(
      "posture_weights", {0.2, 0.4, 0.3, 1.0, 0.2, 0.1, 0.1});
    left_arm_->posture_reference = declare_parameter<std::vector<double>>(
      "left_posture_reference", {0.0, 0.17, 0.0, -1.047, 0.0, 0.0, 0.0});
    right_arm_->posture_reference = declare_parameter<std::vector<double>>(
      "right_posture_reference", {0.0, -0.17, 0.0, -1.047, 0.0, 0.0, 0.0});
    if (enabled && !analytical_) {
      if (!std::isfinite(gain) || gain < 0.0 ||
        !std::isfinite(lqr_config_.nullspace_max_speed) || lqr_config_.nullspace_max_speed <= 0.0 ||
        posture_weights_.size() != kArmJointCount)
      {
        throw std::invalid_argument("Invalid nullspace gain, speed or weight count");
      }
      for (const auto * arm : {&*left_arm_, &*right_arm_}) {
        if (arm->posture_reference.size() != kArmJointCount) {
          throw std::invalid_argument(arm->name + " requires seven posture angles");
        }
        for (std::size_t i = 0; i < kArmJointCount; ++i) {
          const auto q = arm->q_indices[i];
          const double ref = arm->posture_reference[i];
          if (!std::isfinite(ref) || ref < model_.lowerPositionLimit[q] ||
            ref > model_.upperPositionLimit[q] || !std::isfinite(posture_weights_[i]) ||
            posture_weights_[i] < 0.0)
          {
            throw std::invalid_argument(arm->name + " invalid posture reference or weight");
          }
        }
      }
      nullspace_gain_ = gain;
    }


    command_publisher_ =
      create_publisher<std_msgs::msg::Float64MultiArray>(command_topic_, 10);
    joint_state_subscription_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", 10,
      [this](const sensor_msgs::msg::JointState::SharedPtr message) {
        jointStateCallback(message);
      });
    reference_subscription_ = create_subscription<std_msgs::msg::String>(
      "/reference/cmd", 10,
      [this](const std_msgs::msg::String::SharedPtr message) {
        referenceCallback(message);
      });
    timer_ = create_wall_timer(
      std::chrono::duration<double>(control_period_),
      [this]() { controlLoop(); });

    if (analytical_) {
      RCLCPP_INFO(get_logger(), "Analytical IK ready: %.1f Hz, publish_enabled=%s, topic %s",
        rate_hz, publish_enabled_ ? "true" : "false", command_topic_.c_str());
      return;
    }
    RCLCPP_INFO(get_logger(), "Nullspace gain %.3f, speed limit %.3f rad/s",
      nullspace_gain_, lqr_config_.nullspace_max_speed);
    RCLCPP_INFO(
      get_logger(),
      "LQR ready: rate %.1f Hz, publish_enabled=%s, command topic '%s'",
      rate_hz, publish_enabled_ ? "true" : "false", command_topic_.c_str());
    RCLCPP_INFO(
      get_logger(),
      "LQR weights: position %.1f, orientation %.1f, velocity_weight %.3f; limits: %.2f m/s, "
      "%.2f rad/s, %.2f rad/s joint",
      lqr_config_.position_weight, lqr_config_.orientation_weight, lqr_config_.velocity_weight,
      lqr_config_.max_linear_speed, lqr_config_.max_angular_speed,
      lqr_config_.max_joint_speed);
  }

private:
  ArmChain makeChain(
    const std::string & name, const std::string & frame_name,
    const std::vector<std::string> & joint_names)
  {
    ArmChain chain;
    chain.name = name;
    chain.frame_id = model_.getFrameId(frame_name);
    if (chain.frame_id == model_.nframes) {
      throw std::invalid_argument("URDF frame not found: " + frame_name);
    }
    for (const auto & joint_name : joint_names) {
      if (!model_.existJointName(joint_name)) {
        throw std::invalid_argument("URDF joint not found: " + joint_name);
      }
      const auto joint_id = model_.getJointId(joint_name);
      const auto & joint = model_.joints[joint_id];
      if (joint.nq() != 1 || joint.nv() != 1) {
        throw std::invalid_argument("LQR currently requires 1-DOF arm joints: " + joint_name);
      }
      chain.q_indices.push_back(joint.idx_q());
      chain.v_indices.push_back(joint.idx_v());
    }
    return chain;
  }

  void buildJointIndex()
  {
    for (pinocchio::JointIndex joint_id = 1; joint_id < model_.joints.size(); ++joint_id) {
      const auto & joint = model_.joints[joint_id];
      if (joint.nq() == 1) {
        joint_q_index_[model_.names[joint_id]] = joint.idx_q();
      }
    }
  }

  void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr message)
  {
    if (message->name.size() != message->position.size()) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000, "/joint_states name and position sizes differ");
      return;
    }

    std::lock_guard<std::mutex> lock(state_mutex_);
    Eigen::VectorXd next = q_state_;
    bool waist_present = false;
    std::array<bool, kCommandCount> arm_positions_present{};
    for (std::size_t i = 0; i < message->name.size(); ++i) {
      const auto joint = joint_q_index_.find(message->name[i]);
      if (joint != joint_q_index_.end() && std::isfinite(message->position[i])) {
        next[joint->second] = message->position[i];
        waist_present |= message->name[i] == "body_yaw_joint";
      }
      for (std::size_t arm_index = 0; arm_index < kCommandCount; ++arm_index) {
        if (message->name[i] == kArmJointNames[arm_index] &&
          std::isfinite(message->position[i]))
        {
          arm_positions_present[arm_index] = true;
        }
      }
    } 
    if (!std::all_of(
        arm_positions_present.begin(), arm_positions_present.end(),
        [](bool present) { return present; }))
    {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "/joint_states does not contain all 14 finite arm joint positions");
      return;
    }
    if (analytical_ && !waist_present) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Missing body_yaw_joint");
      return;
    }
    q_state_.swap(next);
    state_received_at_ = std::chrono::steady_clock::now();
    if (!state_ready_) {
      q_command_ = q_state_;
      state_ready_ = true;
      RCLCPP_INFO(get_logger(), "Initialized joint command from measured state");
    }
  }

  static std::optional<PoseTarget> parseTarget(const ptree & arm)
  {
    std::vector<double> position;
    std::vector<double> orientation;
    for (const auto & value : arm.get_child("position")) {
      position.push_back(value.second.get_value<double>());
    }
    for (const auto & value : arm.get_child("orientation")) {
      orientation.push_back(value.second.get_value<double>());
    }
    if (position.size() != 3 || orientation.size() != 4) {
      throw std::invalid_argument("pose arrays must contain xyz and xyzw");
    }
    PoseTarget target;
    target.position << position[0], position[1], position[2];
    target.orientation =
      Eigen::Quaterniond(orientation[3], orientation[0], orientation[1], orientation[2]);
    if (!target.position.allFinite() || !target.orientation.coeffs().allFinite()) {
      throw std::invalid_argument("pose contains non-finite values");
    }
    if (!std::isfinite(target.orientation.norm()) || target.orientation.norm() < 1e-9) {
      throw std::invalid_argument("orientation quaternion is zero");
    }
    target.orientation.normalize();
    target.received_at = std::chrono::steady_clock::now();
    return target;
  }

  void referenceCallback(const std_msgs::msg::String::SharedPtr message)
  {
    try {
      ptree data;
      std::istringstream stream(message->data);
      boost::property_tree::read_json(stream, data);
      std::optional<PoseTarget> new_left, new_right;
      if (const auto left = data.get_child_optional("left_arm")) {
        new_left = parseTarget(*left);
      }
      if (const auto right = data.get_child_optional("right_arm")) {
        new_right = parseTarget(*right);
      }
      std::lock_guard<std::mutex> lock(reference_mutex_);
      if (new_left) { left_target_ = new_left; }
      if (new_right) { right_target_ = new_right; }
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000, "Rejected /reference/cmd: %s", error.what());
    }
  }

  void updateAnalytical(
    const ArmChain & chain, const PoseTarget & target, const Eigen::VectorXd & state,
    Eigen::VectorXd & command)
  {
    const auto side = chain.name == "left_arm" ? ik::Side::Left : ik::Side::Right;
    const auto & waist = data_.oMf[waist_frame_];
    const auto & tcp = data_.oMf[chain.frame_id];
    ik::Joints seed, last, bounds;
    const double max_step = control_period_ * lqr_config_.max_joint_speed;
    for (int i = 0; i < 7; ++i) {
      seed[i] = state[chain.q_indices[i]];
      last[i] = command[chain.q_indices[i]];
      bounds[i] = std::min(max_step, control_period_ * model_.velocityLimit[chain.v_indices[i]]);
    }

    // References are absolute pelvis-frame poses after VR grip anchoring.
    const Eigen::Vector3d delta = target.position - tcp.translation();
    const Eigen::Quaterniond start(tcp.rotation());
    const double distance = delta.norm();
    const double angle = start.angularDistance(target.orientation);
    if (!std::isfinite(distance) || (distance < 1e-5 && angle < 1e-4)) {
      return;
    }
    double fraction = 1.0;
    if (distance > 0) {
      fraction = std::min(fraction, control_period_ * lqr_config_.max_linear_speed / distance);
    }
    if (angle > 0) {
      fraction = std::min(fraction, control_period_ * lqr_config_.max_angular_speed / angle);
    }

    // Approximate the real 20 mm wrist offset with the measured J7 for this tick.
    // At zero increment the equivalent spherical TCP matches analytical FK exactly.
    const Eigen::Vector3d offset = 0.020 * (
      Eigen::AngleAxisd(-seed[6], Eigen::Vector3d::UnitX()) * Eigen::Vector3d::UnitZ() -
      Eigen::Vector3d::UnitZ());
    for (int attempt = 0; attempt < 5; ++attempt, fraction *= 0.5) {
      ik::Pose goal;
      goal.rotation = waist.rotation().transpose() *
        start.slerp(fraction, target.orientation).toRotationMatrix();
      goal.position = waist.rotation().transpose() *
        (tcp.translation() + fraction * delta - waist.translation()) + goal.rotation * offset;
      const auto result = ik::inverseOptimal(side, goal, seed, bounds.minCoeff());
      if (!result.joints) {
        if (result.status == ik::Status::InvalidInput) {
          break;
        }
        continue;
      }
      // Limit both the feedback-relative update and successive published commands.
      const ik::Joints change = *result.joints - last;
      double scale = tiangong2pro::differential_ik::normLimitScale(change, max_step);
      for (int i = 0; i < 7; ++i) {
        if (std::abs(change[i]) > bounds[i]) {
          scale = std::min(scale, bounds[i] / std::abs(change[i]));
        }
      }
      const ik::Joints next = last + scale * change;
      if ((next - seed).norm() > max_step + 1e-10 ||
        ((next - seed).cwiseAbs().array() > bounds.array() + 1e-10).any()) {
        continue;
      }
      for (int i = 0; i < 7; ++i) {
        command[chain.q_indices[i]] = next[i];
      }
      RCLCPP_DEBUG_THROTTLE(get_logger(), *get_clock(), 1000,
        "%s kappa=%.4f GC=(%d,%d,%d) error=%.5f m, %.5f rad", chain.name.c_str(),
        result.arm_angle, result.configuration.shoulder, result.configuration.elbow,
        result.configuration.wrist, distance, angle);
      return;
    }
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
      "%s: no feasible analytical step, holding position", chain.name.c_str());
  }

  bool updateArm(
    const ArmChain & chain, const PoseTarget & target, const Eigen::VectorXd & q_state,
    Eigen::VectorXd & q_command,
    double & position_error, double & orientation_error_out, double & min_singular_value)
  {
    const auto & current_pose = data_.oMf[chain.frame_id];
    Eigen::VectorXd task_error(6);
    task_error.head<3>() = target.position - current_pose.translation();
    task_error.tail<3>() = rotationError(target.orientation.toRotationMatrix(), current_pose.rotation());

    Eigen::MatrixXd full_jacobian = Eigen::MatrixXd::Zero(6, model_.nv);
    pinocchio::getFrameJacobian(
      model_, data_, chain.frame_id, pinocchio::LOCAL_WORLD_ALIGNED, full_jacobian);
    Eigen::MatrixXd arm_jacobian(6, static_cast<Eigen::Index>(chain.v_indices.size()));
    Eigen::VectorXd lower(arm_jacobian.cols()), upper(arm_jacobian.cols());
    for (std::size_t i = 0; i < chain.v_indices.size(); ++i) {
      const auto q = chain.q_indices[i];
      const double speed = model_.velocityLimit[chain.v_indices[i]];
      // Allow only inward motion if feedback is already outside the URDF range.
      lower[i] = std::max(-speed, std::min(0.0,
        (model_.lowerPositionLimit[q] - q_state[q]) / control_period_));
      upper[i] = std::min(speed, std::max(0.0,
        (model_.upperPositionLimit[q] - q_state[q]) / control_period_));
      arm_jacobian.col(static_cast<Eigen::Index>(i)) =
        full_jacobian.col(chain.v_indices[i]);
    }

    Eigen::VectorXd posture_velocity;
    if (nullspace_gain_ > 0.0) {
      posture_velocity.resize(chain.q_indices.size());
      for (std::size_t i = 0; i < chain.q_indices.size(); ++i) {
        posture_velocity[i] = nullspace_gain_ * posture_weights_[i] *
          (chain.posture_reference[i] - q_state[chain.q_indices[i]]);
      }
    }
    const auto result = tiangong2pro::differential_ik::computeLqrStep(
      arm_jacobian, task_error, lqr_config_, control_period_, lower, upper, posture_velocity);
    RCLCPP_DEBUG_THROTTLE(get_logger(), *get_clock(), 1000,
      "%s elbow=%.3f rad, nullspace=%.4f rad/s", chain.name.c_str(),
      q_state[chain.q_indices[3]], result.nullspace_speed);
    for (std::size_t i = 0; i < chain.q_indices.size(); ++i) {
      const auto q_index = chain.q_indices[i];
      q_command[q_index] = clampJoint(
        q_state[q_index] + result.dq[static_cast<Eigen::Index>(i)] * control_period_,
        model_.lowerPositionLimit[q_index], model_.upperPositionLimit[q_index]);
    }

    position_error = task_error.head<3>().norm();
    orientation_error_out = task_error.tail<3>().norm();
    min_singular_value = result.min_singular_value;
    return result.saturated;
  }

  void controlLoop()
  {
    Eigen::VectorXd q_state;
    Eigen::VectorXd q_command;
    std::chrono::steady_clock::time_point state_time;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!state_ready_) {
        return;
      }
      q_state = q_state_;
      q_command = q_command_;
      state_time = state_received_at_;
    }

    const auto now = std::chrono::steady_clock::now();
    const double state_age =
      std::chrono::duration<double>(now - state_time).count();
    if (state_age > state_timeout_) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "Joint state is stale (%.0f ms); holding last position command", state_age * 1000.0);
      publishCommand(q_command);
      return;
    }

    pinocchio::forwardKinematics(model_, data_, q_state);
    pinocchio::updateFramePlacements(model_, data_);
    if (!analytical_) {
      pinocchio::computeJointJacobians(model_, data_, q_state);
    }

    std::optional<PoseTarget> left_target;
    std::optional<PoseTarget> right_target;
    {
      std::lock_guard<std::mutex> lock(reference_mutex_);
      left_target = left_target_;
      right_target = right_target_;
    }

    updateArmIfFresh(*left_arm_, left_target, now, q_state, q_command);
    updateArmIfFresh(*right_arm_, right_target, now, q_state, q_command);

    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      q_command_ = q_command;
    }
    publishCommand(q_command);
  }

  void updateArmIfFresh(
    const ArmChain & chain, const std::optional<PoseTarget> & target,
    const std::chrono::steady_clock::time_point & now, const Eigen::VectorXd & q_state,
    Eigen::VectorXd & q_command)
  {
    if (!target) {
      return;
    }
    const double age =
      std::chrono::duration<double>(now - target->received_at).count();
    if (age > reference_timeout_) {
      return;
    }
    try {
      if (analytical_) {
        updateAnalytical(chain, *target, q_state, q_command);
        return;
      }
      double position_error = 0.0;
      double orientation_error = 0.0;
      double min_singular_value = 0.0;
      const bool saturated = updateArm(
        chain, *target, q_state, q_command,
        position_error, orientation_error, min_singular_value);
      RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "%s: pos_err=%.4f m, rot_err=%.4f rad, sigma_min=%.5f%s",
        chain.name.c_str(), position_error, orientation_error, min_singular_value,
        saturated ? " (limited)" : "");
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 1000, "%s IK failed: %s", chain.name.c_str(), error.what());
    }
  }

  void publishCommand(const Eigen::VectorXd & q_command)
  {
    if (!publish_enabled_) {
      return;
    }
    std_msgs::msg::Float64MultiArray message;
    message.data.resize(kCommandCount);
    for (std::size_t i = 0; i < kCommandCount; ++i) {
      const auto joint_id = model_.getJointId(kArmJointNames[i]);
      message.data[i] = q_command[model_.joints[joint_id].idx_q()];
    }
    command_publisher_->publish(message);
  }

  std::string urdf_file_;
  std::string command_topic_;
  bool publish_enabled_{false};
  bool analytical_{false};
  pinocchio::FrameIndex waist_frame_{};
  double control_period_{0.005};
  double state_timeout_{0.10};
  double reference_timeout_{0.20};
  LqrConfig lqr_config_;
  double nullspace_gain_{0.0};
  std::vector<double> posture_weights_;

  pinocchio::Model model_;
  pinocchio::Data data_;
  std::unordered_map<std::string, Eigen::Index> joint_q_index_;
  std::optional<ArmChain> left_arm_;
  std::optional<ArmChain> right_arm_;

  std::mutex state_mutex_;
  Eigen::VectorXd q_state_;
  Eigen::VectorXd q_command_;
  bool state_ready_{false};
  std::chrono::steady_clock::time_point state_received_at_;

  std::mutex reference_mutex_;
  std::optional<PoseTarget> left_target_;
  std::optional<PoseTarget> right_target_;

  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr command_publisher_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_subscription_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr reference_subscription_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<DifferentialIkNode>());
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("tiangong2pro_differential_ik"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
}

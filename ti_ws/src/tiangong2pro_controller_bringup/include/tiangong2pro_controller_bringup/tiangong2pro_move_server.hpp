#pragma once

#include <memory>
#include <string>
#include <sstream>
#include <vector>
#include <mutex>
#include <atomic>
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_msgs/msg/header.hpp"
#include "geometry_msgs/msg/pose.hpp"
#include "tf2_ros/transform_listener.h"
#include "tf2_ros/buffer.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

#include "astrabot_controller_interface/action/mpc_control_command.hpp"

namespace tiangong2pro_controller {

class Tiangong2ProMoveActionServer {
public:
  using Move = astrabot_controller_interface::action::MPCControlCommand;
  using GoalHandleMove = rclcpp_action::ServerGoalHandle<Move>;

  explicit Tiangong2ProMoveActionServer(rclcpp::Node::SharedPtr node);
  virtual ~Tiangong2ProMoveActionServer() = default;

private:
  // Action server callbacks
  rclcpp_action::GoalResponse handle_goal(
    const rclcpp_action::GoalUUID & uuid,
    std::shared_ptr<const Move::Goal> goal);

  rclcpp_action::CancelResponse handle_cancel(
    const std::shared_ptr<GoalHandleMove> goal_handle);

  void handle_accepted(const std::shared_ptr<GoalHandleMove> goal_handle);

  // Helper functions
  std::string pose_to_json(const std::string& name, const geometry_msgs::msg::Pose& pose);
  void execute(const std::shared_ptr<GoalHandleMove> goal_handle);
  
  // TF相关函数
  bool check_pose_reached(const geometry_msgs::msg::Pose& target_pose, 
                         const std::string& frame_id,
                         double position_tolerance = 0.01,   // 1cm
                         double orientation_tolerance = 0.1); // ~5.7度
  
  double calculate_pose_error(const geometry_msgs::msg::Pose& target_pose,
                            const geometry_msgs::msg::Pose& current_pose);

  // 获取当前执行器状态的函数
  void publishCurrentState(const std::string& action_type);
  geometry_msgs::msg::Pose getCurrentArmLeftPose();
  geometry_msgs::msg::Pose getCurrentArmRightPose();
  geometry_msgs::msg::Pose getCurrentTrunkPose();
  geometry_msgs::msg::Pose getCurrentChassisPose();

  // Class members
  rclcpp::Node::SharedPtr node_;
  rclcpp_action::Server<Move>::SharedPtr action_server_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr reference_pose_publisher_;
  
  // 取消功能相关
  std::mutex goal_handle_mutex_;
  std::shared_ptr<GoalHandleMove> current_goal_handle_;
  std::atomic<bool> cancel_requested_{false};

  // TF相关
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  
  // 监控参数
  static constexpr double POSITION_TOLERANCE = 0.05;    // 1cm
  static constexpr double ORIENTATION_TOLERANCE = 0.1;  // ~5.7度
  static constexpr double CHECK_FREQUENCY = 10.0;       // 10Hz
  static constexpr double MAX_EXECUTION_TIME = 10.0;    // 10秒超时
};

} // namespace tiangong2pro_controller 

#include "astrabot_controller_bringup/astrabot_robot_state.hpp"

namespace Astrabot_motion
{


AstrabotRobotState::AstrabotRobotState(
  const ocs2::mobile_manipulator::MobileManipulatorInterface& interface, bool debug)
  : interface_(interface), debug_(debug)
{
  launchNode();
  real_robot_arm_state_.setZero(interface_.getManipulatorModelInfo().armDim);
  real_robot_chassis_state_.setZero(interface_.getManipulatorModelInfo().chassisDim);
  real_robot_state_.setZero(interface_.getManipulatorModelInfo().stateDim);
  thread_work_ = std::make_shared<std::thread>(&AstrabotRobotState::threadWork, this);
  spin_thread_ = std::make_shared<std::thread>(&AstrabotRobotState::spinThread, this);
}


void AstrabotRobotState::launchNode()
{
  node_ = rclcpp::Node::make_shared("astrabot_robot_state");
  dual_arm_state_sub_ = node_->create_subscription<sensor_msgs::msg::JointState>(
    // "/astrabot/joint_states", 1,
    "/joint_states", 1,
    std::bind(&AstrabotRobotState::realArmStateCallback, this, std::placeholders::_1));
  chassis_state_sub_ = node_->create_subscription<nav_msgs::msg::Odometry>(
    "/odom",10, 
    std::bind(&AstrabotRobotState::realChassisStateCallback, this, std::placeholders::_1));
  
}


void AstrabotRobotState::threadWork()
{
  rclcpp::Clock::SharedPtr clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  static rclcpp::Time start_time = clock->now();
  static rclcpp::Duration timeout = rclcpp::Duration::from_seconds(5.0);
  rclcpp::Rate rate(50);
  while (rclcpp::ok())
  {
    if (debug_) {
      if (clock->now() - start_time > timeout)
      {
        RCLCPP_WARN(node_->get_logger(), "Astrabot real robot state timeout: Did not receive state within 5 seconds.");
        break;
      }
    }
    else {
      // 每1秒打印log
      static rclcpp::Time last_log_time = clock->now();
      if ((clock->now() - last_log_time).seconds() >= 1.0) {
        RCLCPP_INFO(node_->get_logger(), "Waiting for real robot state ...");
        last_log_time = clock->now();
      }
    }
    // if (has_received_joint_state_ && has_received_chassis_state_)
    if (has_received_joint_state_)
    {
      RCLCPP_INFO(node_->get_logger(), "Astrabot real robot state: joint state data successfully received ...");
      break;
    }
    rate.sleep();
  }
}


void AstrabotRobotState::realArmStateCallback(const sensor_msgs::msg::JointState::ConstPtr &msg)
{
  if (msg->position.empty())
    return;
  
  for (size_t i = 0; i < interface_.getManipulatorModelInfo().dofNames.size(); i++) {
    for (size_t j = 0; j < msg->name.size(); j++) {
      if (msg->name[j] == interface_.getManipulatorModelInfo().dofNames[i]) {
        real_robot_arm_state_(i) = msg->position[j];
        break;
      }
    }
  }
  has_received_joint_state_ = true;
}



void AstrabotRobotState::realChassisStateCallback(const nav_msgs::msg::Odometry::ConstSharedPtr& msg)
{
  if (msg == nullptr)
  {
    throw std::out_of_range("No chassis state message received!");
  }
  if (real_robot_chassis_state_.size() == 0) { return;}
  Eigen::Quaterniond quat(msg->pose.pose.orientation.w, msg->pose.pose.orientation.x,
                          msg->pose.pose.orientation.y, msg->pose.pose.orientation.z);
  Eigen::Vector3d rpy = quat.toRotationMatrix().eulerAngles(0, 1, 2);
  real_robot_chassis_state_(0) = msg->pose.pose.position.x;
  real_robot_chassis_state_(1) = msg->pose.pose.position.y;
  real_robot_chassis_state_(2) = rpy(2);
  if (!has_received_chassis_state_) {
    init_robot_chassis_state_ = real_robot_chassis_state_;
  }
  real_robot_chassis_state_ = real_robot_chassis_state_ - init_robot_chassis_state_;
  has_received_chassis_state_ = true;

}


}


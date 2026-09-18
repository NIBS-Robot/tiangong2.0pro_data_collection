#pragma once

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include "nav_msgs/msg/odometry.hpp"

#include <ocs2_core/Types.h>
#include <tiangong2pro_controller/MobileManipulatorInterface.h>


namespace Tiangong2Pro_motion {


class Tiangong2ProRobotState 
{
 public:
  Tiangong2ProRobotState(
    const ocs2::mobile_manipulator::MobileManipulatorInterface& interface, bool debug = false);
  ~Tiangong2ProRobotState() {};

  void launchNode();
  void threadWork();

  ocs2::vector_t getRealRobotArmState() { return real_robot_arm_state_; };
  ocs2::vector_t getRealRobotChassisState() {return  real_robot_chassis_state_; };
  ocs2::vector_t getRealRobotState() {
    real_robot_state_ << real_robot_chassis_state_, real_robot_arm_state_;
    return  real_robot_state_; 
  };

  bool hasReceivedJointState() { return has_received_joint_state_; };
  bool hasReceivedChassisState() { return has_received_chassis_state_; };

  void realArmStateCallback(const sensor_msgs::msg::JointState::ConstPtr &msg);
  void realChassisStateCallback(const nav_msgs::msg::Odometry::ConstSharedPtr& msg);

 public:
  rclcpp::Node::SharedPtr node_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr dual_arm_state_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr chassis_state_sub_;
  std::shared_ptr<std::thread> thread_work_;
  std::shared_ptr<std::thread> spin_thread_;

 private:
  const ocs2::mobile_manipulator::MobileManipulatorInterface& interface_;
  ocs2::vector_t real_robot_arm_state_;
  ocs2::vector_t real_robot_chassis_state_;
  ocs2::vector_t init_robot_chassis_state_;
  ocs2::vector_t real_robot_state_;
  bool has_received_joint_state_ = false;
  bool has_received_chassis_state_ = false;
  void spinThread() { rclcpp::spin(node_); };
  bool debug_ = false;
};
}

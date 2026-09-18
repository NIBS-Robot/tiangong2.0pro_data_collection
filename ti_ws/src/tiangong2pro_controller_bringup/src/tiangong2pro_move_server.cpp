#include "tiangong2pro_controller_bringup/tiangong2pro_move_server.hpp"
#include <sstream>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>

namespace tiangong2pro_controller {

Tiangong2ProMoveActionServer::Tiangong2ProMoveActionServer(rclcpp::Node::SharedPtr node)
: node_(node) {
  using namespace std::placeholders;

  this->action_server_ = rclcpp_action::create_server<Move>(
    node_,
    "tiangong2pro_move",
    std::bind(&Tiangong2ProMoveActionServer::handle_goal, this, _1, _2),
    std::bind(&Tiangong2ProMoveActionServer::handle_cancel, this, _1),
    std::bind(&Tiangong2ProMoveActionServer::handle_accepted, this, _1));

  reference_pose_publisher_ = node_->create_publisher<std_msgs::msg::String>("/reference/pose", 10);
  
  // 初始化TF监听器
  tf_buffer_ = std::make_unique<tf2_ros::Buffer>(node_->get_clock());
  tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
  
  RCLCPP_INFO(node_->get_logger(), "Tiangong2Pro Move Action Server has been started");
}

rclcpp_action::GoalResponse Tiangong2ProMoveActionServer::handle_goal(
  const rclcpp_action::GoalUUID & uuid,
  std::shared_ptr<const Move::Goal> goal) {
  RCLCPP_INFO(node_->get_logger(), "Received goal request with action: %s", goal->action.c_str());
  (void)uuid;
  
  // 如果已经有正在执行的目标，拒绝新的请求
  std::lock_guard<std::mutex> lock(goal_handle_mutex_);
  if (current_goal_handle_ != nullptr && current_goal_handle_->is_active()) {
    RCLCPP_WARN(node_->get_logger(), "Rejecting new goal, current goal is still active");
    return rclcpp_action::GoalResponse::REJECT;
  }
  
  return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
}

rclcpp_action::CancelResponse Tiangong2ProMoveActionServer::handle_cancel(
  const std::shared_ptr<GoalHandleMove> goal_handle) {
  RCLCPP_INFO(node_->get_logger(), "Received request to cancel goal");
  
  std::lock_guard<std::mutex> lock(goal_handle_mutex_);
  if (current_goal_handle_ != nullptr && 
      current_goal_handle_->get_goal_id() == goal_handle->get_goal_id()) {
    cancel_requested_ = true;
    RCLCPP_INFO(node_->get_logger(), "Cancel request accepted");
    return rclcpp_action::CancelResponse::ACCEPT;
  }
  
  RCLCPP_WARN(node_->get_logger(), "Cancel request rejected (goal not found or already completed)");
  return rclcpp_action::CancelResponse::REJECT;
}

void Tiangong2ProMoveActionServer::handle_accepted(const std::shared_ptr<GoalHandleMove> goal_handle) {
  std::lock_guard<std::mutex> lock(goal_handle_mutex_);
  current_goal_handle_ = goal_handle;
  cancel_requested_ = false;
  
  // 在新线程中执行目标
  std::thread{[this, goal_handle]() { this->execute(goal_handle); }}.detach();
}

std::string Tiangong2ProMoveActionServer::pose_to_json(const std::string& name, const geometry_msgs::msg::Pose& pose) {
  std::stringstream ss;
  ss << "\"" << name << "\":{\"orientation\":[" 
     << pose.orientation.x << "," 
     << pose.orientation.y << "," 
     << pose.orientation.z << "," 
     << pose.orientation.w << "],"
     << "\"position\":[" 
     << pose.position.x << "," 
     << pose.position.y << "," 
     << pose.position.z << "]}";
  return ss.str();
}

bool Tiangong2ProMoveActionServer::check_pose_reached(
  const geometry_msgs::msg::Pose& target_pose,
  const std::string& frame_id,
  double position_tolerance,
  double orientation_tolerance) {
  
  try {
    // 获取当前frame相对于base_link的变换
    geometry_msgs::msg::TransformStamped transform = 
      tf_buffer_->lookupTransform("base_link", frame_id, tf2::TimePointZero);
    
    // 将变换转换为Pose消息
    geometry_msgs::msg::Pose current_pose;
    current_pose.position.x = transform.transform.translation.x;
    current_pose.position.y = transform.transform.translation.y;
    current_pose.position.z = transform.transform.translation.z;
    current_pose.orientation = transform.transform.rotation;
    
    // 计算位置误差
    double position_error = std::sqrt(
      std::pow(current_pose.position.x - target_pose.position.x, 2) +
      std::pow(current_pose.position.y - target_pose.position.y, 2) +
      std::pow(current_pose.position.z - target_pose.position.z, 2));
    
    // 计算方向误差（使用四元数点积）
    double orientation_error = 1.0 - std::abs(
      current_pose.orientation.x * target_pose.orientation.x +
      current_pose.orientation.y * target_pose.orientation.y +
      current_pose.orientation.z * target_pose.orientation.z +
      current_pose.orientation.w * target_pose.orientation.w);
    std::cerr << "name " << frame_id << " position_error " << position_error << " orientation_error " << orientation_error << std::endl;
    return position_error <= position_tolerance && orientation_error <= orientation_tolerance;
  }
  catch (const tf2::TransformException& ex) {
    RCLCPP_WARN(node_->get_logger(), "Could not get transform: %s", ex.what());
    return false;
  }
}

double Tiangong2ProMoveActionServer::calculate_pose_error(
  const geometry_msgs::msg::Pose& target_pose,
  const geometry_msgs::msg::Pose& current_pose) {
  
  // 计算位置误差（归一化到0-1范围）
  double position_error = std::sqrt(
    std::pow(current_pose.position.x - target_pose.position.x, 2) +
    std::pow(current_pose.position.y - target_pose.position.y, 2) +
    std::pow(current_pose.position.z - target_pose.position.z, 2)) / 0.1; // 假设最大误差为10cm
  
  // 计算方向误差（四元数点积，已经在0-1范围）
  double orientation_error = 1.0 - std::abs(
    current_pose.orientation.x * target_pose.orientation.x +
    current_pose.orientation.y * target_pose.orientation.y +
    current_pose.orientation.z * target_pose.orientation.z +
    current_pose.orientation.w * target_pose.orientation.w);
  
  // 返回综合误差（0-1范围）
  return (position_error + orientation_error) / 2.0;
}

void Tiangong2ProMoveActionServer::publishCurrentState(const std::string& action_type) {
  try {
    std::stringstream json;
    json << "{";
    bool first = true;
    
    if (action_type == "dual_arm" || action_type == "move_all") {
      json << pose_to_json("left_arm", getCurrentArmLeftPose());
      first = false;
      json << "," << pose_to_json("right_arm", getCurrentArmRightPose());
    }
    
    if (action_type == "trunk" || action_type == "move_all") {
      if (!first) json << ",";
      json << pose_to_json("trunk", getCurrentTrunkPose());
      first = false;
    }
    
    if (action_type == "chassis" || action_type == "move_all") {
      if (!first) json << ",";
      json << pose_to_json("base_chassis", getCurrentChassisPose());
    }
    
    json << "}";
    
    std_msgs::msg::String pose_msg;
    pose_msg.data = json.str();
    reference_pose_publisher_->publish(pose_msg);
    
  } catch (const tf2::TransformException & ex) {
    RCLCPP_ERROR(node_->get_logger(), "Could not get current transforms: %s", ex.what());
    throw;
  }
}

geometry_msgs::msg::Pose Tiangong2ProMoveActionServer::getCurrentArmLeftPose() {
  geometry_msgs::msg::Pose pose;
  try {
    geometry_msgs::msg::TransformStamped transform = 
      tf_buffer_->lookupTransform("base_link", "left_tcp_link", tf2::TimePointZero);
    
    pose.position.x = transform.transform.translation.x;
    pose.position.y = transform.transform.translation.y;
    pose.position.z = transform.transform.translation.z;
    pose.orientation = transform.transform.rotation;
  } catch (const tf2::TransformException & ex) {
    RCLCPP_ERROR(node_->get_logger(), "Could not get left arm transform: %s", ex.what());
    throw;
  }
  return pose;
}

geometry_msgs::msg::Pose Tiangong2ProMoveActionServer::getCurrentArmRightPose() {
  geometry_msgs::msg::Pose pose;
  try {
    geometry_msgs::msg::TransformStamped transform = 
      tf_buffer_->lookupTransform("base_link", "right_tcp_link", tf2::TimePointZero);
    
    pose.position.x = transform.transform.translation.x;
    pose.position.y = transform.transform.translation.y;
    pose.position.z = transform.transform.translation.z;
    pose.orientation = transform.transform.rotation;
  } catch (const tf2::TransformException & ex) {
    RCLCPP_ERROR(node_->get_logger(), "Could not get right arm transform: %s", ex.what());
    throw;
  }
  return pose;
}

geometry_msgs::msg::Pose Tiangong2ProMoveActionServer::getCurrentTrunkPose() {
  geometry_msgs::msg::Pose pose;
  try {
    geometry_msgs::msg::TransformStamped transform = 
      tf_buffer_->lookupTransform("base_link", "trunk_link", tf2::TimePointZero);
    
    pose.position.x = transform.transform.translation.x;
    pose.position.y = transform.transform.translation.y;
    pose.position.z = transform.transform.translation.z;
    pose.orientation = transform.transform.rotation;
  } catch (const tf2::TransformException & ex) {
    RCLCPP_ERROR(node_->get_logger(), "Could not get trunk transform: %s", ex.what());
    throw;
  }
  return pose;
}

geometry_msgs::msg::Pose Tiangong2ProMoveActionServer::getCurrentChassisPose() {
  geometry_msgs::msg::Pose pose;
  try {
    geometry_msgs::msg::TransformStamped transform = 
      tf_buffer_->lookupTransform("map", "base_link", tf2::TimePointZero);
    
    pose.position.x = transform.transform.translation.x;
    pose.position.y = transform.transform.translation.y;
    pose.position.z = transform.transform.translation.z;
    pose.orientation = transform.transform.rotation;
  } catch (const tf2::TransformException & ex) {
    RCLCPP_ERROR(node_->get_logger(), "Could not get chassis transform: %s", ex.what());
    throw;
  }
  return pose;
}

void Tiangong2ProMoveActionServer::execute(const std::shared_ptr<GoalHandleMove> goal_handle) {
  RCLCPP_INFO(node_->get_logger(), "Executing goal");
  const auto goal = goal_handle->get_goal();
  auto result = std::make_shared<Move::Result>();
  auto feedback = std::make_shared<Move::Feedback>();

  // 构建JSON格式的消息
  std::stringstream json;
  json << "{";
  
  bool first = true;
  // 根据action类型添加相应的位姿信息
  if (goal->action == "dual_arm" || goal->action == "move_all") {
    json << pose_to_json("left_arm", goal->left_arm);
    first = false;
    json << "," << pose_to_json("right_arm", goal->right_arm);
  }
  if (goal->action == "trunk" || goal->action == "move_all") {
    if (!first) json << ",";
    json << pose_to_json("trunk", goal->trunk);
    first = false;
  }
  if (goal->action == "chassis" || goal->action == "move_all") {
    if (!first) json << ",";
    json << pose_to_json("base_chassis", goal->chassis);
  }
  json << "}";

  // 发布目标位姿到reference_pose话题
  auto msg = std_msgs::msg::String();
  msg.data = json.str();
  reference_pose_publisher_->publish(msg);

  feedback->completion_percentage = 0.0;
  feedback->current_state = "Started";
  goal_handle->publish_feedback(feedback);

  rclcpp::Rate rate(CHECK_FREQUENCY);
  rclcpp::Time start_time = node_->now();
  bool success = false;

  // 监控执行进度
  while (rclcpp::ok() && !cancel_requested_) {
    bool all_reached = true;
    double total_error = 0.0;
    int num_poses = 0;

    try {
      // 检查手臂位置
      if (goal->action == "dual_arm" || goal->action == "move_all") {
        // 获取左臂当前位姿
        geometry_msgs::msg::TransformStamped left_transform = 
          tf_buffer_->lookupTransform("base_link", "left_tcp_link", tf2::TimePointZero);
        geometry_msgs::msg::Pose left_current_pose;
        left_current_pose.position.x = left_transform.transform.translation.x;
        left_current_pose.position.y = left_transform.transform.translation.y;
        left_current_pose.position.z = left_transform.transform.translation.z;
        left_current_pose.orientation = left_transform.transform.rotation;
        
        // 获取右臂当前位姿
        geometry_msgs::msg::TransformStamped right_transform = 
          tf_buffer_->lookupTransform("base_link", "right_tcp_link", tf2::TimePointZero);
        geometry_msgs::msg::Pose right_current_pose;
        right_current_pose.position.x = right_transform.transform.translation.x;
        right_current_pose.position.y = right_transform.transform.translation.y;
        right_current_pose.position.z = right_transform.transform.translation.z;
        right_current_pose.orientation = right_transform.transform.rotation;

        // 计算误差并更新状态
        double left_error = calculate_pose_error(goal->left_arm, left_current_pose);
        double right_error = calculate_pose_error(goal->right_arm, right_current_pose);
        total_error += (left_error + right_error);
        num_poses += 2;

        // 检查是否达到目标位置
        all_reached &= check_pose_reached(goal->left_arm, "left_tcp_link", POSITION_TOLERANCE, ORIENTATION_TOLERANCE);
        all_reached &= check_pose_reached(goal->right_arm, "right_tcp_link", POSITION_TOLERANCE, ORIENTATION_TOLERANCE);
      }
      
      // 检查躯干位置
      if (goal->action == "trunk" || goal->action == "move_all") {
        // 获取躯干当前位姿
        geometry_msgs::msg::TransformStamped trunk_transform = 
          tf_buffer_->lookupTransform("base_link", "trunk_4_link", tf2::TimePointZero);
        geometry_msgs::msg::Pose trunk_current_pose;
        trunk_current_pose.position.x = trunk_transform.transform.translation.x;
        trunk_current_pose.position.y = trunk_transform.transform.translation.y;
        trunk_current_pose.position.z = trunk_transform.transform.translation.z;
        trunk_current_pose.orientation = trunk_transform.transform.rotation;

        // 计算误差并更新状态
        double trunk_error = calculate_pose_error(goal->trunk, trunk_current_pose);
        total_error += trunk_error;
        num_poses += 1;

        // 检查是否达到目标位置
        all_reached &= check_pose_reached(goal->trunk, "trunk_4_link", POSITION_TOLERANCE, ORIENTATION_TOLERANCE);
      }

      // 检查底盘位置
      if (goal->action == "chassis" || goal->action == "move_all") {
        // 获取base_link相对于world的当前位姿
        geometry_msgs::msg::TransformStamped base_transform = 
          tf_buffer_->lookupTransform("map", "base_link", tf2::TimePointZero);
        geometry_msgs::msg::Pose base_current_pose;
        base_current_pose.position.x = base_transform.transform.translation.x;
        base_current_pose.position.y = base_transform.transform.translation.y;
        base_current_pose.position.z = base_transform.transform.translation.z;
        base_current_pose.orientation = base_transform.transform.rotation;

        // 计算误差并更新状态
        double base_error = calculate_pose_error(goal->chassis, base_current_pose);
        total_error += base_error;
        num_poses += 1;

        // 检查是否达到目标位置
        double position_error = std::sqrt(
          std::pow(base_current_pose.position.x - goal->chassis.position.x, 2) +
          std::pow(base_current_pose.position.y - goal->chassis.position.y, 2) +
          std::pow(base_current_pose.position.z - goal->chassis.position.z, 2));

        // 计算z轴方向误差
        tf2::Quaternion q1, q2;
        tf2::fromMsg(base_current_pose.orientation, q1);
        tf2::fromMsg(goal->chassis.orientation, q2);
        tf2::Quaternion q_diff = q1.inverse() * q2;
        double roll, pitch, yaw;
        tf2::Matrix3x3(q_diff).getRPY(roll, pitch, yaw);
        double orientation_error = std::abs(yaw);  // 只关注z轴旋转误差
        RCLCPP_INFO(node_->get_logger(), "yaw error: %f", orientation_error);
        all_reached &= (position_error <= POSITION_TOLERANCE && orientation_error <= ORIENTATION_TOLERANCE);
      }

      // 更新反馈
      if (num_poses > 0) {
        // 计算平均误差并转换为完成度百分比
        double avg_error = total_error / num_poses;
        // feedback->completion_percentage = (1.0 - avg_error) * 100.0;
        feedback->current_state = "Moving";
        goal_handle->publish_feedback(feedback);
      }

    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN(node_->get_logger(), "Failed to get transform: %s", ex.what());
      rate.sleep();
      continue;
    }

    // 检查是否完成或超时
    if (all_reached) {
      success = true;
      break;
    }

    if ((node_->now() - start_time).seconds() > MAX_EXECUTION_TIME) {
      RCLCPP_WARN(node_->get_logger(), "Motion execution timeout");
      break;
    }

    rate.sleep();
  }

  if (cancel_requested_) {
    try {
      // 获取并发布当前状态
      publishCurrentState(goal->action);
      
      result->result = Move::Result::RESULT_FAIL;
      result->message = "Goal was canceled";
      goal_handle->canceled(result);
      RCLCPP_INFO(node_->get_logger(), "Goal was canceled, current poses published");
    } catch (const std::exception& e) {
      result->result = Move::Result::RESULT_FAIL;
      result->message = "Failed to get current poses during cancellation";
      goal_handle->canceled(result);
    }
  } else if (success) {
    result->result = Move::Result::RESULT_SUCCESS;
    result->message = "Goal achieved successfully";
    goal_handle->succeed(result);
    RCLCPP_INFO(node_->get_logger(), "Goal succeeded");
  } else {
    result->result = Move::Result::RESULT_FAIL;
    result->message = "Failed to reach target pose within timeout";
    goal_handle->abort(result);
    RCLCPP_INFO(node_->get_logger(), "Goal failed");
  }
  
  // 清理当前目标
  std::lock_guard<std::mutex> lock(goal_handle_mutex_);
  if (current_goal_handle_ == goal_handle) {
    current_goal_handle_.reset();
  }
}

} // namespace tiangong2pro_controller 

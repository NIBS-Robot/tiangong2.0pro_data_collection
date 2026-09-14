#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <control_msgs/action/follow_joint_trajectory.hpp>

class TrajectoryActionClient : public rclcpp::Node 
{
public:
  using FollowJointTrajectoryAction = control_msgs::action::FollowJointTrajectory;
  using GoalHandleTrajectory = rclcpp_action::ClientGoalHandle<FollowJointTrajectoryAction>;

  TrajectoryActionClient(const std::string &action_name) : Node("trajectory_action_client")
  {
    // 创建动作客户端
    // action_client_ = rclcpp_action::create_client<FollowJointTrajectoryAction>(
    //   this, "/qg/body_pos_controller/follow_joint_trajectory");
    action_client_ = rclcpp_action::create_client<FollowJointTrajectoryAction>(
      this, action_name);
    // 等待服务器连接
    if (!action_client_->wait_for_action_server(std::chrono::seconds(3))) 
    {
      RCLCPP_ERROR(this->get_logger(), "Action server did not start within the expected time.");
    }
    else 
    {
      RCLCPP_INFO(this->get_logger(), "Action server started.");
    }
  }

  void sendGoal(const trajectory_msgs::msg::JointTrajectory& traj)
  { // 准备目标
    auto goal_msg = FollowJointTrajectoryAction::Goal();
    goal_msg.trajectory = traj;
    // 发送目标
    auto send_goal_options = rclcpp_action::Client<FollowJointTrajectoryAction>::SendGoalOptions();
    send_goal_options.goal_response_callback = 
      [this](GoalHandleTrajectory::SharedPtr goal_handle) {
        if (!goal_handle)
        {
          RCLCPP_ERROR(this->get_logger(), "Goal was rejected by server");
        }
      };

    send_goal_options.result_callback = 
      [this](const GoalHandleTrajectory::WrappedResult& result) {
        switch (result.code)
        {
          case rclcpp_action::ResultCode::SUCCEEDED:
            RCLCPP_INFO(this->get_logger(), "Goal reached successfully.");
            break;
          case rclcpp_action::ResultCode::ABORTED:
            RCLCPP_ERROR(this->get_logger(), "Goal was aborted.");
            break;
          case rclcpp_action::ResultCode::CANCELED:
            RCLCPP_ERROR(this->get_logger(), "Goal was canceled.");
            break;
          default:
            RCLCPP_ERROR(this->get_logger(), "Unknown result code.");
            break;
        }
        if (result.result)
        {
          RCLCPP_INFO(this->get_logger(), "Error Code: %d", result.result->error_code);
        }
      };

    // 发送目标
    action_client_->async_send_goal(goal_msg, send_goal_options);
  }

private:
  rclcpp_action::Client<FollowJointTrajectoryAction>::SharedPtr action_client_;
};

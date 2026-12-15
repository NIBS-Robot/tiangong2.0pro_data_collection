#include <geometry_msgs/msg/pose.hpp>
#include <interactive_markers/interactive_marker_server.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <visualization_msgs/msg/interactive_marker.hpp>
#include <visualization_msgs/msg/interactive_marker_control.hpp>
#include <visualization_msgs/msg/marker.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>

namespace
{

constexpr std::size_t kArmJointCount = 14;
constexpr std::size_t kZeroJointCount = 16;

const std::array<std::string, kArmJointCount> kArmJointNames = {
  "shoulder_pitch_l_joint", "shoulder_roll_l_joint", "shoulder_yaw_l_joint",
  "elbow_pitch_l_joint", "elbow_yaw_l_joint", "wrist_pitch_l_joint",
  "wrist_roll_l_joint", "shoulder_pitch_r_joint", "shoulder_roll_r_joint",
  "shoulder_yaw_r_joint", "elbow_pitch_r_joint", "elbow_yaw_r_joint",
  "wrist_pitch_r_joint", "wrist_roll_r_joint"};

const std::array<std::string, kZeroJointCount> kZeroJointNames = {
  "hip_roll_l_joint", "hip_pitch_l_joint", "hip_yaw_l_joint",
  "knee_pitch_l_joint", "ankle_pitch_l_joint", "ankle_roll_l_joint",
  "hip_roll_r_joint", "hip_pitch_r_joint", "hip_yaw_r_joint",
  "knee_pitch_r_joint", "ankle_pitch_r_joint", "ankle_roll_r_joint",
  "body_yaw_joint", "head_yaw_joint", "head_pitch_joint", "head_roll_joint"};

geometry_msgs::msg::Pose defaultPose(double y)
{
  geometry_msgs::msg::Pose pose;
  pose.position.x = 0.35;
  pose.position.y = y;
  pose.position.z = 0.90;
  pose.orientation.x = -0.5;
  pose.orientation.y = 0.5;
  pose.orientation.z = -0.5;
  pose.orientation.w = 0.5;
  return pose;
}

}  // namespace

class Tiangong2ProRvizPlayground final : public rclcpp::Node
{
public:
  Tiangong2ProRvizPlayground()
  : Node("tiangong2pro_rviz_playground")
  {
    marker_server_ = std::make_shared<interactive_markers::InteractiveMarkerServer>(
      "tiangong2pro_markers", this);
    createMarker("left_goal", defaultPose(0.30));
    createMarker("right_goal", defaultPose(-0.30));
    marker_server_->applyChanges();

    joint_state_publisher_ =
      create_publisher<sensor_msgs::msg::JointState>("/joint_states", 10);
    command_subscription_ =
      create_subscription<std_msgs::msg::Float64MultiArray>(
      "/tiangong2pro_arm_forward_position_controller/commands", 10,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr message) {
        commandCallback(message);
      });

    joint_state_timer_ = create_wall_timer(
      std::chrono::milliseconds(5), [this]() { publishJointState(); });
  }

private:
  visualization_msgs::msg::InteractiveMarker makeMarker(
    const std::string & name, const geometry_msgs::msg::Pose & pose)
  {
    visualization_msgs::msg::InteractiveMarker marker;
    marker.header.frame_id = "waist_yaw_link";
    marker.name = name;
    marker.description = name;
    marker.scale = 0.15;
    marker.pose = pose;

    visualization_msgs::msg::Marker cube;
    cube.type = visualization_msgs::msg::Marker::CUBE;
    cube.scale.x = cube.scale.y = cube.scale.z = 0.08;
    cube.color.r = cube.color.g = cube.color.b = 0.2;
    cube.color.a = 0.7;

    visualization_msgs::msg::InteractiveMarkerControl move;
    move.always_visible = true;
    move.interaction_mode =
      visualization_msgs::msg::InteractiveMarkerControl::MOVE_ROTATE_3D;
    move.markers.push_back(cube);
    marker.controls.push_back(move);

    for (const auto & axis : {"x", "y", "z"}) {
      visualization_msgs::msg::InteractiveMarkerControl rotate;
      rotate.name = std::string("rotate_") + axis + "_";
      rotate.interaction_mode =
        visualization_msgs::msg::InteractiveMarkerControl::ROTATE_AXIS;
      rotate.orientation.w = 1.0;
      if (std::string(axis) == "x") {
        rotate.orientation.x = 1.0;
      } else if (std::string(axis) == "y") {
        rotate.orientation.y = 1.0;
      } else {
        rotate.orientation.z = 1.0;
      }
      marker.controls.push_back(rotate);

      visualization_msgs::msg::InteractiveMarkerControl translate;
      translate.name = std::string("move_") + axis + "_";
      translate.interaction_mode =
        visualization_msgs::msg::InteractiveMarkerControl::MOVE_AXIS;
      marker.controls.push_back(translate);
    }
    return marker;
  }

  void createMarker(const std::string & name, const geometry_msgs::msg::Pose & pose)
  {
    marker_server_->insert(makeMarker(name, pose));
  }

  void commandCallback(const std_msgs::msg::Float64MultiArray::SharedPtr message)
  {
    if (message->data.size() != kArmJointCount) {
      return;
    }
    std::lock_guard<std::mutex> lock(data_mutex_);
    for (std::size_t i = 0; i < kArmJointCount; ++i) {
      if (!std::isfinite(message->data[i])) {
        return;
      }
      joint_positions_[i] = message->data[i];
    }
  }

  void publishJointState()
  {
    sensor_msgs::msg::JointState message;
    message.header.stamp = now();
    message.name.assign(kArmJointNames.begin(), kArmJointNames.end());
    message.name.insert(
      message.name.end(), kZeroJointNames.begin(), kZeroJointNames.end());
    {
      std::lock_guard<std::mutex> lock(data_mutex_);
      message.position.assign(joint_positions_.begin(), joint_positions_.end());
    }
    message.position.resize(kArmJointCount + kZeroJointCount, 0.0);
    joint_state_publisher_->publish(message);
  }

  std::shared_ptr<interactive_markers::InteractiveMarkerServer> marker_server_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_publisher_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr command_subscription_;
  rclcpp::TimerBase::SharedPtr joint_state_timer_;

  std::mutex data_mutex_;
  // Start both elbows at -60 degrees to avoid the near-straight IK branch.
  static constexpr double kInitialElbowPitch = -1.0471975511965976;
  std::array<double, kArmJointCount> joint_positions_{
    0.0, 0.0, 0.0, kInitialElbowPitch, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, kInitialElbowPitch, 0.0, 0.0, 0.0};
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Tiangong2ProRvizPlayground>());
  rclcpp::shutdown();
  return 0;
}

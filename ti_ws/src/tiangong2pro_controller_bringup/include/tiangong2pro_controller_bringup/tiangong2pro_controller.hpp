#pragma once

#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.h>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include "std_msgs/msg/float64_multi_array.hpp"

#include <ocs2_mpc/SystemObservation.h>
#include <ocs2_ros_interfaces/mrt/DummyObserver.h>
// #include <ocs2_ros_interfaces/command/TargetTrajectoriesRosPublisher.h>
#include <tiangong2pro_controller_bringup/TargetTrajectoriesRosRTPublisher.h>
#include <ocs2_core/misc/LoadData.h>
#include <ocs2_ros_interfaces/common/RosMsgHelpers.h>
#include <ocs2_pinocchio_interface/PinocchioInterface.h>
#include <ocs2_self_collision/PinocchioGeometryInterface.h>

#include <tiangong2pro_controller/AccessHelperFunctions.h>
#include <tiangong2pro_controller/ManipulatorModelInfo.h>
#include <tiangong2pro_controller/MobileManipulatorInterface.h>
#include <tiangong2pro_controller/MobileManipulatorPinocchioMapping.h>
#include <tiangong2pro_controller/kinematics/PinocchioWholeBodyKinematics.h>
#include "tiangong2pro_controller/nlohmann/json.hpp"
#include <tiangong2pro_controller_bringup/trajectory_action_client.hpp>
#include "tiangong2pro_controller_bringup/tiangong2pro_motion_monitor.hpp"
#include "tiangong2pro_controller_bringup/DiagnosticUpdaterTemplate.hpp"
#include "astrabot_controller_interface/srv/trajectory_command.hpp"
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/fwd.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/center-of-mass.hpp>

#include <pinocchio/multibody/geometry.hpp>

#include "nav_msgs/msg/path.hpp"


namespace ocs2 {
namespace mobile_manipulator {

struct CollisionCheckResult {
    scalar_t minDistance;              // 最小距离
    std::string firstLinkName;         // 第一个link的名称
    std::string secondLinkName;        // 第二个link的名称
    vector3_t nearestPoint1;           // 第一个link上的最近点
    vector3_t nearestPoint2;           // 第二个link上的最近点
};

struct CollisionCheckConfig {
    bool enableCollisionCheck{false};    // 是否启用碰撞检测
    scalar_t minimumDistance{0.0};       // 配置的最小允许距离
    bool loadSuccess{false};             // 配置文件加载是否成功
};

enum class ControlType : unsigned char
{
  trajectory_controller      = 0x00,
  follow_controller          = 0x01,
  mujoco                     = 0x02,
  unknown                    = 0x03,
};


enum class TaskState : unsigned char
{
  idle      = 0x00,
  ready     = 0x01,
  running   = 0x02,
  stop      = 0x03,
  reset     = 0x04,
  unknown   = 0x05,
};

typedef Eigen::Matrix<double, 7, 1> Vector7d;

class  Tiangong2ProController final : public DummyObserver {
public:
  using GaolPoseToTargetTrajectories = std::function<TargetTrajectories(
      const nav_msgs::msg::Path,
      const SystemObservation& observation)>;

  Tiangong2ProController(const rclcpp::Node::SharedPtr& node, 
                    const MobileManipulatorInterface& interface,
                    GaolPoseToTargetTrajectories gaol_pose_target_trajectories);
  ~Tiangong2ProController();

  void update(const SystemObservation& observation,
              const PrimalSolution& policy,
              const CommandData& command) override;
  bool isReferenceValid() const;

private:
  void setUp();
  void launchNode();
  void forwardKinematic(vector_t robot_state, size_t armIndex, Vector7d &cur_ee_pose);
  void publishCom();
  void publishObservation(const SystemObservation& observation);
  void publishEEPose(rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr publisher, 
                      Vector7d &left_ee_pose, Vector7d &right_ee_pose);
  void trigger();
  void sendJointStateToController();
  void publishChassisCmd(const Eigen::VectorXd &chassis_observation_state, const Eigen::VectorXd &chassis_observation_input);
  void realRobotStateCallback(const sensor_msgs::msg::JointState::ConstPtr &msg);
  void referenceCallback(const std_msgs::msg::String::SharedPtr msg);
  void sendGoal(const Eigen::VectorXd &arm_observation_state);
  void sendFollowControl(const Eigen::VectorXd &arm_observation_state);
  void sendGoalToMujoco(const Eigen::VectorXd &arm_observation_state, const Eigen::VectorXd &arm_observation_input);
  void publishTrajectories();
  void determineRobotState();
  void stateLoop();
  void pubTF(const Eigen::Vector3d &pose, const Eigen::Quaterniond &orientation, std::string base_frame, std::string child_frame);
  void pubCmd(rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr publisher,
              std::string frame_id, const Eigen::Vector3d &pose, const Eigen::Quaterniond &orientation);
  void rolloutPolicy(const SystemObservation& curObservation, const scalar_t& timeStep, const PrimalSolution& policy, SystemObservation& nextObservation);
  CollisionCheckResult checkSelfCollision(const SystemObservation& curObservation);
  void GenerateGeometryInterface(const PinocchioInterface &pinocchioInterface, const std::string &taskFile, const std::string &prefix);
private:
  void handleTrajectoryCommand(
    const std::shared_ptr<astrabot_controller_interface::srv::TrajectoryCommand::Request> request,
    std::shared_ptr<astrabot_controller_interface::srv::TrajectoryCommand::Response> response);
    TargetTrajectories CmdToTargetTrajectories(
      const nav_msgs::msg::Path& path);
  ocs2::vector_t PoseToVector(const geometry_msgs::msg::Pose& pose);
  private:
  rclcpp::Node::SharedPtr node_;
  std::unique_ptr<tf2_ros::Buffer> tfBuffer_;
  std::unique_ptr<tf2_ros::TransformListener> tfListener_;
  // std::unique_ptr<tf2_ros::TransformBroadcaster> tfBroadcaster_;
  tf2_ros::TransformBroadcaster tfBroadcaster_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr robot_state_subscriber_;
  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr ref_traj_subscriber_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr ref_subscription_;
  rclcpp::Subscription<ocs2_msgs::msg::MpcObservation>::SharedPtr observationSubscriber_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr mujoco_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr dual_arm_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr dual_arm_pub_cmd_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_cmd_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr pub_vel_cmd_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_pose_w2b_publisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr f_controller_publisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr f_mpc_cmd_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr pub_com_point_publisher_;
  std::map<std::string, rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr> cmd_publishers_;
  bool real_state_enable_ = false;
  // 诊断更新器
  std::shared_ptr<tiangong2pro::DiagnosticUpdater<std::shared_ptr<rclcpp::Node>>> diagnostic_updater_;
  std::unique_ptr<Tiangong2ProMotionMonitor> tiangong2pro_motion_monitor_;
  std::atomic<bool> stop_thread_{false};
  ManipulatorModelType model_type_;
  double send_goal_time_ = 0.1;

  bool visualize_;
  bool use_compensate_ = false;
  ControlType control_type_;
  std::shared_ptr<std::thread> pub_ref_traj_work_;
  std::shared_ptr<std::thread> trajectory_action_client_work_;
  std::shared_ptr<TrajectoryActionClient> trajectory_action_client_;
  GaolPoseToTargetTrajectories gaol_pose_target_trajectories_;
  vector_t cur_mpc_state_;
  vector_t cur_real_robot_state_;
  vector_t real_robot_pos_;
  vector_t real_robot_vel_;

  const MobileManipulatorInterface& interface_;
  PinocchioInterface pinocchio_interface_;
  MobileManipulatorPinocchioMapping pinocchio_mapping_;
  const ManipulatorModelInfo model_info_;
  std::unique_ptr<PinocchioGeometryInterface> pinocchio_geometry_interface_;  // 改为unique_ptr
  CollisionCheckConfig collision_check_config_;
  std::vector<std::string> remove_joint_names_;
  mutable std::mutex latest_observation_mutex_;
  SystemObservation latest_observation_;
  std::map<std::string, std::unique_ptr<TargetTrajectoriesRosRTPublisher>> traj_pubs_;

  std::mutex mtx_traj_qg_;
  bool ready_qg_ = false;
  std::condition_variable send_traj_qg_;

  std::atomic<TaskState> state_{TaskState::idle};
  std::unordered_map<std::string, std::pair<Eigen::Vector3d,Eigen::Quaterniond>> reference_trajectory_;
  std::unique_ptr<RolloutBase> rolloutPtr_;
  rclcpp::Service<astrabot_controller_interface::srv::TrajectoryCommand>::SharedPtr trajectory_service_;
  astrabot_controller_interface::srv::TrajectoryCommand trajectory_command_;
  std::unordered_map<std::string, nav_msgs::msg::Path> trajectory_cmd_;
  int reference_trajectory_seq_ = 0;
  int cmd_trajectory_seq_ = 0;
  std::atomic<bool> new_reference_data_{false};  
  std::atomic<bool> new_cmd_data_{false};  
  int last_reference_processed_seq_{-1};  
  int last_cmd_processed_seq_{-1};                    

  std::atomic<bool> reference_received_{false};
  std::chrono::steady_clock::time_point last_received_time_;
  mutable std::mutex reference_status_mutex_;
  std::chrono::seconds TIMEOUT_DURATION = std::chrono::seconds(2);

};
}
}

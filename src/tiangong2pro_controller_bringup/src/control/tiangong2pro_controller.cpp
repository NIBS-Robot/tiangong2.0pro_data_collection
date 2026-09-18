#include "tiangong2pro_controller_bringup/tiangong2pro_controller.hpp"
#include <ocs2_core/misc/LoadData.h>
#include <ocs2_core/misc/LoadStdVectorOfPair.h>

namespace ocs2 {
namespace mobile_manipulator {

Tiangong2ProController::Tiangong2ProController(const rclcpp::Node::SharedPtr& node, 
                                     const MobileManipulatorInterface& interface,
                                     GaolPoseToTargetTrajectories gaol_pose_target_trajectories
                                     ) 
  : node_(node),
  interface_(interface),
  pinocchio_interface_(interface.getPinocchioInterface()),
  pinocchio_mapping_(interface.getManipulatorModelInfo()),
  model_info_(interface.getManipulatorModelInfo()),
  gaol_pose_target_trajectories_(std::move(gaol_pose_target_trajectories)),
  tfBroadcaster_(node)
{
  launchNode();
  setUp();
  
  diagnostic_updater_ = std::make_shared<tiangong2pro::DiagnosticUpdater<std::shared_ptr<rclcpp::Node>>>();

  diagnostic_updater_->start(node_,     // 节点指针,node_ptr_
                            "Tiangong2Pro_EVT",  // 硬件ID,hardware_id_
                            "MPC",    // 当前诊断信息组名,group_
                            1.0,             // 诊断信息更新周期,update_period_
                            "1.0.0",           // 硬件版本,hardware_version_
                            "1.0.0",         // 软件版本,software_version_
                            "humble");       // ROS版本,ros_version_
  tiangong2pro_motion_monitor_ = std::make_unique<Tiangong2ProMotionMonitor>();
  diagnostic_updater_->add_status_update_call(
    "Init", std::bind(&Tiangong2ProMotionMonitor::updateMotionDiagnosticCb, tiangong2pro_motion_monitor_.get(),
                      std::placeholders::_1));
  pub_ref_traj_work_ = std::make_shared<std::thread>(&Tiangong2ProController::stateLoop, this);
  trajectory_action_client_work_ = std::make_shared<std::thread>(&Tiangong2ProController::sendJointStateToController, this);
  rolloutPtr_.reset(interface_.getRollout().clone());
  trajectory_service_ = node_->create_service<astrabot_controller_interface::srv::TrajectoryCommand>(
    "trajectory_command_mpc",
    std::bind(&Tiangong2ProController::handleTrajectoryCommand, this,
                std::placeholders::_1, std::placeholders::_2));

}


Tiangong2ProController::~Tiangong2ProController()
{
  stop_thread_ = true;
  send_traj_qg_.notify_one();
  
  if (pub_ref_traj_work_ && pub_ref_traj_work_->joinable())
  {
    pub_ref_traj_work_->join();
  }
  if (trajectory_action_client_work_ && trajectory_action_client_work_->joinable())
  {
    trajectory_action_client_work_->join();
  }
}


void Tiangong2ProController::launchNode()
{
  tfBuffer_ = std::make_unique<tf2_ros::Buffer>(node_->get_clock());
  tfListener_ = std::make_unique<tf2_ros::TransformListener>(*tfBuffer_);
  for (const auto& ee : model_info_.eeFrame) {
    traj_pubs_[ee].reset(new TargetTrajectoriesRosRTPublisher(node_, "mobile_manipulator_" + ee));
  }
  robot_state_subscriber_ = node_->create_subscription<sensor_msgs::msg::JointState>(
    "/joint_states", 1,
    std::bind(&Tiangong2ProController::realRobotStateCallback, this, std::placeholders::_1));
  ref_subscription_ = node_->create_subscription<std_msgs::msg::String>(
    "/reference/cmd", 1, 
    std::bind(&Tiangong2ProController::referenceCallback, this, std::placeholders::_1));

  dual_arm_pub_ = node_->create_publisher<geometry_msgs::msg::PoseArray>(
    "/ee/pose", 10);
  dual_arm_pub_cmd_ = node_->create_publisher<geometry_msgs::msg::PoseArray>(
    "/ee/pose_cmd", 10);
  pub_pose_w2b_publisher_ = node_->create_publisher<geometry_msgs::msg::PoseStamped>(
    "/qgrobot/pose_w2b", rclcpp::QoS(1000));
  pub_vel_cmd_publisher_ = node_->create_publisher<geometry_msgs::msg::TwistStamped>(
    "/ecu/cmd_vel", rclcpp::QoS(1000));
  joint_cmd_publisher_ = node_->create_publisher<sensor_msgs::msg::JointState>(
    "/joints_cmd_mujoco", rclcpp::QoS(1000));
  joint_publisher_ = node_->create_publisher<sensor_msgs::msg::JointState>(
    "joint_states", 1);
  mujoco_publisher_ = node_->create_publisher<sensor_msgs::msg::JointState>(
    "/tiangong2pro/joints_mujoco", 1);
  pub_com_point_publisher_ = node_->create_publisher<geometry_msgs::msg::PointStamped>(
    "/com_point", 1);
  std::vector<std::string> cmd_targets = {"left", "right", "base", "trunk"};
  for (const auto& target : cmd_targets) {
    std::string topic_name = "/tiangong2pro/" + target + "_cmd";
    cmd_publishers_[target] = node_->create_publisher<geometry_msgs::msg::PoseStamped>(
      topic_name, rclcpp::QoS(1000));
  }
}


void Tiangong2ProController::setUp()
{
  std::string taskFile = node_->get_parameter("taskFile").as_string();
  visualize_ = node_->get_parameter("visualize").as_bool();
  use_compensate_ = node_->get_parameter("time_compensate").as_bool();  
  int control_type = node_->get_parameter("control_type").as_int();
  if (control_type < 0 || control_type > static_cast<int>(ControlType::unknown))
  {
    throw std::out_of_range("control_type value is out of range for ControlType.");
  }
  control_type_ = static_cast<ControlType>(control_type);
  RCLCPP_INFO(node_->get_logger(), "control_type: %d", static_cast<int>(control_type_));
  model_type_ = mobile_manipulator::loadManipulatorType(
    taskFile, "model_information.manipulatorModelType");
  RCLCPP_INFO(node_->get_logger(), "model_type: %d", static_cast<int>(model_type_));
  loadData::loadStdVector<std::string>(
    taskFile, "model_information.removeJoints", remove_joint_names_, false);
  bool enableTrunk = false;
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);
  loadData::loadPtreeValue(pt, enableTrunk, "model_information.enableTrunk", false);
  if (!enableTrunk) {
    std::vector<std::string> trunk_joint_names;
    loadData::loadStdVector<std::string>(taskFile, "model_information.trunkJoints", trunk_joint_names, false);
    remove_joint_names_.insert(remove_joint_names_.end(), trunk_joint_names.begin(), trunk_joint_names.end());
  }
  std::string action_name = "/astrabot_body_controller/follow_joint_trajectory";
  loadData::loadPtreeValue(pt, action_name, "model_information.controller_name", false);
  RCLCPP_INFO(node_->get_logger(), "action_name: %s", action_name.c_str());
  trajectory_action_client_ = std::make_shared<TrajectoryActionClient>(action_name);
  send_goal_time_ = pt.get<scalar_t>("model_information.send_goal_time", 0.1);
  RCLCPP_INFO(node_->get_logger(), "send_goal_time: %f", send_goal_time_);

  std::string follow_topic_name = "/astrabot_body_controller/follow_joint_trajectory";
  loadData::loadPtreeValue(pt, follow_topic_name, "model_information.follow_topic_name", false);
  RCLCPP_INFO(node_->get_logger(), "follow_topic_name: %s", follow_topic_name.c_str());
  f_controller_publisher_ = node_->create_publisher<std_msgs::msg::Float64MultiArray>(
    follow_topic_name, 1);
  follow_topic_name += "1";
  f_mpc_cmd_publisher_= node_->create_publisher<std_msgs::msg::Float64MultiArray>(
    follow_topic_name, 1);
  cur_real_robot_state_.setZero(interface_.getManipulatorModelInfo().stateDim);

  GenerateGeometryInterface(pinocchio_interface_,taskFile,"selfCollision");
}


void Tiangong2ProController::update(
  const SystemObservation& observation, const PrimalSolution& policy, const CommandData& command)
{
  std::lock_guard<std::mutex> lock(latest_observation_mutex_);
  if(use_compensate_) {
    const scalar_t delta_time = 0.03;
    SystemObservation timeCompensationObservation = observation;
    rolloutPolicy(observation,delta_time,policy,timeCompensationObservation);
    latest_observation_ = timeCompensationObservation;
  } else {
    latest_observation_ = observation;
  }
 publishObservation(observation);
}


void Tiangong2ProController::realRobotStateCallback(
  const sensor_msgs::msg::JointState::ConstPtr &msg)
{
  if (msg->position.empty())
    return;
  auto start_index = interface_.getManipulatorModelInfo().stateDim - interface_.getManipulatorModelInfo().dofNames.size();
  for (size_t i = start_index; i < interface_.getManipulatorModelInfo().stateDim; i++) {
    for (size_t j = 0; j < msg->name.size(); j++) {
      if (msg->name[j] == interface_.getManipulatorModelInfo().dofNames[i - start_index]) {
        cur_real_robot_state_(i) = msg->position[j];
        break;
      }
    }
  }
  real_state_enable_ = true;
}


void Tiangong2ProController::publishObservation(const SystemObservation& observation)
{
  // const rclcpp::Time time_stamp = node_->get_clock()->now();
  // const auto r_world_base = getBasePosition(observation.state, model_info_);
  // const Eigen::Quaternion<scalar_t> q_world_base = getBaseOrientation(observation.state, model_info_);

  // geometry_msgs::msg::TransformStamped base_tf;
  // base_tf.header.stamp = time_stamp;
  // base_tf.header.frame_id = "world";
  // base_tf.child_frame_id = model_info_.baseFrame;
  // base_tf.transform.translation = ros_msg_helpers::getVectorMsg(r_world_base);
  // base_tf.transform.rotation = ros_msg_helpers::getOrientationMsg(q_world_base);
  // tfBroadcaster_.sendTransform(base_tf);

  publishCom();

  Eigen::VectorXd arm_observation_state;
  arm_observation_state = observation.state.tail(interface_.getManipulatorModelInfo().armDim);
  std_msgs::msg::Float64MultiArray double_arm_msg;
  double_arm_msg.data.resize(arm_observation_state.size());
  if (arm_observation_state.size() == 14) {
    for (int i = 0; i < 14; i++) {
      double_arm_msg.data[i] = arm_observation_state(i);
    }
  } else if (arm_observation_state.size() == 17) {
    for (int i = 0; i < 3; i++) {
      double_arm_msg.data[i + 14] = arm_observation_state(i);
    }
    for (int i = 0; i < 14; i++) {
      double_arm_msg.data[i] = arm_observation_state(i + 3);
    }
  }
  f_mpc_cmd_publisher_->publish(double_arm_msg);

  if (!visualize_)
    return;
  
  // publish joints transforms
  const auto j_arm = getArmJointAngles(observation.state, model_info_);
  sensor_msgs::msg::JointState joint_state;
  joint_state.header.stamp = node_->get_clock()->now();
  const auto dofNames_count = model_info_.dofNames.size();
  const auto joint_count = dofNames_count + remove_joint_names_.size();
  joint_state.name.resize(joint_count);
  joint_state.position.resize(joint_count);
  for (size_t i = 0; i < dofNames_count; i++)
  {
    joint_state.name[i] = model_info_.dofNames[i];
    joint_state.position[i] = j_arm(i);
  }
  auto joint_state_index = dofNames_count;
  for (const auto& name : remove_joint_names_)
  {
    joint_state.name[joint_state_index] = name;
    joint_state.position[joint_state_index] = 0.0;
    joint_state_index++;
  }
  joint_publisher_->publish(joint_state);
}


void Tiangong2ProController::forwardKinematic(vector_t robot_state, size_t armIndex, Vector7d &cur_ee_pose)
{
  EndEffectorKinematics<scalar_t>* eeKinematics = 
        interface_.getExtendedReferenceManagerPtr()->getEEKinematics(armIndex);
  PinocchioEndEffectorKinematics* armKinematics = 
        dynamic_cast<PinocchioEndEffectorKinematics*>(eeKinematics);
  armKinematics->setPinocchioInterface(pinocchio_interface_);

  static const auto& model = pinocchio_interface_.getModel();
  static auto& data = pinocchio_interface_.getData();
  const auto q = pinocchio_mapping_.getPinocchioJointPosition(robot_state);
  pinocchio::forwardKinematics(model, data, q);
  pinocchio::updateFramePlacements(model, data);

  auto pose = armKinematics->getPosition(robot_state).front();
  auto referenceOrientation = armKinematics->getOrientation(robot_state).front();
  cur_ee_pose << pose, referenceOrientation.coeffs();
}

void Tiangong2ProController::publishCom()
{
  WholeBodyKinematics<scalar_t>* eeKinematics = 
        interface_.getExtendedReferenceManagerPtr()->getWholeBodyKinematics(0);
  if (eeKinematics == nullptr)
    return;

  PinocchioWholeBodyKinematics* wholeBodyKinematics = 
        dynamic_cast<PinocchioWholeBodyKinematics*>(eeKinematics);
  wholeBodyKinematics->setPinocchioInterface(pinocchio_interface_);
  static auto& data = pinocchio_interface_.getData();
  static auto& model = pinocchio_interface_.getModel();

  pinocchio::forwardKinematics(model, data, latest_observation_.state);
  pinocchio::centerOfMass(model, data, true);
  pinocchio::jacobianCenterOfMass(model, data, false);
  pinocchio::updateFramePlacements(model, data);
  pinocchio::computeJointJacobians(model, data);
  pinocchio::updateGlobalPlacements(model, data);
  auto mass = wholeBodyKinematics->getMass(latest_observation_.state);

  geometry_msgs::msg::PointStamped com_point;
  com_point.header.stamp = node_->get_clock()->now();
  com_point.header.frame_id = "map";
  com_point.point.x = mass[0];
  com_point.point.y = mass[1];
  com_point.point.z = mass[2];
  pub_com_point_publisher_->publish(com_point);
  Eigen::Quaterniond ori(0,0,0,1);
  pubTF({mass[0], mass[1], mass[2]}, ori, "map", "com");
}

bool Tiangong2ProController::isReferenceValid() const
{
  std::lock_guard<std::mutex> lock(reference_status_mutex_);
  auto now = std::chrono::steady_clock::now();
  auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - last_received_time_);
  // return true;
  return reference_received_ && elapsed < TIMEOUT_DURATION;
}


void Tiangong2ProController::referenceCallback(const std_msgs::msg::String::SharedPtr msg)
{
  static rclcpp::Time last_larm_time = rclcpp::Clock().now();
  static rclcpp::Time last_rarm_time = rclcpp::Clock().now();
  rclcpp::Time now = rclcpp::Clock().now();
  if (reference_trajectory_seq_ == INT_MAX) {
    reference_trajectory_seq_ = 0;
    last_reference_processed_seq_ = -1;  
  }

  auto create_path_msg = [this](const Eigen::Vector3d& pos, const Eigen::Quaterniond& ori) {
    nav_msgs::msg::Path path;
    geometry_msgs::msg::PoseStamped pose_stamped;
    pose_stamped.pose.position.x = pos.x();
    pose_stamped.pose.position.y = pos.y();
    pose_stamped.pose.position.z = pos.z();
    pose_stamped.pose.orientation.x = ori.x();
    pose_stamped.pose.orientation.y = ori.y();
    pose_stamped.pose.orientation.z = ori.z();
    pose_stamped.pose.orientation.w = ori.w();
    path.poses.push_back(pose_stamped);
    return path;
  };
  try
  {
    std::lock_guard<std::mutex> lock(reference_status_mutex_);
    reference_received_ = true;
    TIMEOUT_DURATION = std::chrono::seconds(2);
    last_received_time_ = std::chrono::steady_clock::now();
    nlohmann::json data = nlohmann::json::parse(msg->data);
    if (data.contains("left_arm"))
    {
      auto left_arm = data["left_arm"];
      std::vector<double> left_pos = left_arm["position"];
      std::vector<double> left_ori = left_arm["orientation"];
      Eigen::Vector3d ref_l_pos(left_pos[0], left_pos[1], left_pos[2]);
      Eigen::Quaterniond ref_l_rot(left_ori[3], left_ori[0], left_ori[1], left_ori[2]);
      if (std::abs(ref_l_pos(0)) > 0.2 || std::abs(ref_l_pos(1)) > 0.2 || std::abs(ref_l_pos(2)) > 0.2) {
        trajectory_cmd_["left"] = create_path_msg(ref_l_pos, ref_l_rot);
      }
      rclcpp::Duration l_duration = now - last_larm_time;
      last_larm_time = now;
      if (l_duration.nanoseconds() > 150000000.0) {
        RCLCPP_WARN(node_->get_logger(),
                    "\n***********************************ref_cmd__larm: more than 150ms, duration %.3fms _+_+_+_#_#_#_-_-_-_",
                    (double)l_duration.seconds() * 1000.0);
        // RCLCPP_INFO(node_->get_logger(), 
        //             "left position: [%.2f, %.2f, %.2f], orientation: [%.2f, %.2f, %.2f, %.2f]",
        //             left_pos[0], left_pos[1], left_pos[2],
        //             left_ori[0], left_ori[1], left_ori[2], left_ori[3]);
      }
    }
    if (data.contains("right_arm"))
    {
      auto right_arm = data["right_arm"];
      std::vector<double> right_pos = right_arm["position"];
      std::vector<double> right_ori = right_arm["orientation"];
      Eigen::Vector3d ref_r_pos(right_pos[0], right_pos[1], right_pos[2]);
      Eigen::Quaterniond ref_r_rot(right_ori[3], right_ori[0], right_ori[1], right_ori[2]);
      if (std::abs(ref_r_pos(0)) > 0.2 || std::abs(ref_r_pos(1)) > 0.2 || std::abs(ref_r_pos(2)) > 0.2) {
        trajectory_cmd_["right"] = create_path_msg(ref_r_pos, ref_r_rot);
      }
      rclcpp::Duration r_duration = now - last_rarm_time;
      last_rarm_time = now;
      if (r_duration.nanoseconds() > 150000000.0) {
        RCLCPP_WARN(node_->get_logger(),
                    "\n***********************************ref_cmd__rarm: more than 150ms, duration %.3fms _+_+_+_#_#_#_-_-_-_",
                    (double)r_duration.seconds() * 1000.0);
        // RCLCPP_INFO(node_->get_logger(), 
        //             "right position: [%.2f, %.2f, %.2f], orientation: [%.2f, %.2f, %.2f, %.2f]",
        //             right_pos[0], right_pos[1], right_pos[2],
        //             right_ori[0], right_ori[1], right_ori[2], right_ori[3]);
      }
    }
    if (data.contains("base_chassis"))
    {
      auto base_chassis = data["base_chassis"];
      std::vector<double> chassis_pos = base_chassis["position"];
      std::vector<double> chassis_ori = base_chassis["orientation"];
      Eigen::Vector3d ref_b_pos(chassis_pos[0], chassis_pos[1], chassis_pos[2]);
      Eigen::Quaterniond ref_b_rot(chassis_ori[3], chassis_ori[0], chassis_ori[1], chassis_ori[2]);
      // if (!ref_b_pos.isZero())
      // {
        trajectory_cmd_["chassis"] = create_path_msg(ref_b_pos, ref_b_rot);
      // }
      RCLCPP_INFO(node_->get_logger(), 
          "base position: [%.2f, %.2f, %.2f], orientation: [%.2f, %.2f, %.2f, %.2f]",
          chassis_pos[0], chassis_pos[1], chassis_pos[2],
          chassis_ori[0], chassis_ori[1], chassis_ori[2], chassis_ori[3]);
    }
    if (data.contains("trunk"))
    {
      auto trunk = data["trunk"];
      std::vector<double> trunk_pos = trunk["position"];
      std::vector<double> trunk_ori = trunk["orientation"];
      // Eigen::Vector3d ref_t_pos(trunk_pos[0], trunk_pos[1], trunk_pos[2]);
      Eigen::Vector3d ref_t_pos(0, 0, trunk_pos[2]);
      Eigen::Quaterniond ref_t_rot(trunk_ori[3], trunk_ori[0], trunk_ori[1], trunk_ori[2]);
      // Eigen::Quaterniond ref_t_rot(1, 0, 0, 0);
      if (std::abs(ref_t_pos(0)) < 0.3 &&  std::abs(ref_t_pos(1)) < 0.3 && ref_t_pos(2) > 0.2) {
        trajectory_cmd_["trunk"] = create_path_msg(ref_t_pos, ref_t_rot);
      }
      RCLCPP_INFO(node_->get_logger(), 
          "trunk position: [%.2f, %.2f, %.2f], orientation: [%.2f, %.2f, %.2f, %.2f]",
          ref_t_pos[0], ref_t_pos[1], ref_t_pos[2],
          trunk_ori[0], trunk_ori[1], trunk_ori[2], trunk_ori[3]);
    }
    reference_trajectory_seq_++;
  }
  catch (nlohmann::json::parse_error& e)
  {
    RCLCPP_ERROR(node_->get_logger(), "cv pose parse failed : %s", e.what());
  }
}

void Tiangong2ProController::handleTrajectoryCommand(
  const std::shared_ptr<astrabot_controller_interface::srv::TrajectoryCommand::Request> request,
  std::shared_ptr<astrabot_controller_interface::srv::TrajectoryCommand::Response> response) {
  std::lock_guard<std::mutex> lock(reference_status_mutex_);
  reference_received_ = true;
  double max_time = 0;
  for(int i = 0; i < request->ctrl_chain.size(); i++) {
    double time_second = request->ctrl_pose[i].poses.back().header.stamp.sec + request->ctrl_pose[i].poses.back().header.stamp.nanosec*1e-9;
    if (time_second > max_time) {
      max_time = time_second;
    }
  }
  int timeout_seconds = static_cast<int>(std::ceil(max_time)) + 2;
  TIMEOUT_DURATION = std::chrono::seconds(timeout_seconds);
  last_received_time_ = std::chrono::steady_clock::now();
  if (cmd_trajectory_seq_ == INT_MAX) {
    cmd_trajectory_seq_ = 0;
    last_cmd_processed_seq_ = -1;  
  }  
  if(!request) {
    RCLCPP_ERROR(node_->get_logger(), "Received null request");
    response->success = false;
    return;
  }
  if (request->ctrl_chain.size() != request->ctrl_pose.size()) {
    RCLCPP_ERROR(node_->get_logger(), "ctrl_chain and ctrl_pose size not match");
    return;
  }
  response->success = true;  
  trajectory_cmd_.clear();
  for(int i = 0; i < request->ctrl_chain.size(); i++) {
    const std::string& ctrl_chain = request->ctrl_chain[i];
    trajectory_cmd_[ctrl_chain] = request->ctrl_pose[i];
  }
  cmd_trajectory_seq_++;
}

TargetTrajectories Tiangong2ProController::CmdToTargetTrajectories(
  const nav_msgs::msg::Path& path)
{
  SystemObservation observation;
  {
    std::lock_guard<std::mutex> lock(latest_observation_mutex_);
    observation = latest_observation_;
  }
  scalar_array_t time_trajectory;
  vector_array_t state_trajectory;
  vector_array_t input_trajectory;
  for(int i = 0; i < path.poses.size(); i++) {
    rclcpp::Time stamp(path.poses[i].header.stamp);
    double timestamp_sec = stamp.seconds();
    time_trajectory.push_back(timestamp_sec + observation.time);
    const vector_t target = PoseToVector(path.poses[i].pose);
    state_trajectory.push_back(target);
    input_trajectory.push_back(vector_t::Zero(observation.input.size()));
  }  
  return {time_trajectory, state_trajectory, input_trajectory};
}

ocs2::vector_t Tiangong2ProController::PoseToVector(const geometry_msgs::msg::Pose& pose) {
  return (ocs2::vector_t(7) << 
      pose.position.x, 
      pose.position.y, 
      pose.position.z,
      pose.orientation.x, 
      pose.orientation.y, 
      pose.orientation.z, 
      pose.orientation.w
  ).finished();
}

void Tiangong2ProController::trigger()
{
  {
    std::lock_guard<std::mutex> lock(mtx_traj_qg_);
    ready_qg_ = true;
  }
  send_traj_qg_.notify_one();
}


void Tiangong2ProController::sendJointStateToController()
{
  try
  {
    RCLCPP_INFO(node_->get_logger(), "Tiangong2Pro trajectory sending thread starts ...");
    while (rclcpp::ok() && !stop_thread_)
    {
      std::unique_lock<std::mutex> lock(mtx_traj_qg_);
      // send_traj_qg_.wait(lock, [this] { return ready_qg_; });
      bool wait_result = send_traj_qg_.wait_for(
        lock,  std::chrono::milliseconds(500), [this] { return ready_qg_ || stop_thread_; });
      if (!wait_result && stop_thread_) { break; }
      // if (!wait_result) { continue; }
      SystemObservation observation;
      {
        std::lock_guard<std::mutex> lock(latest_observation_mutex_);
        observation = latest_observation_;
      }
      if (observation.state.size() == 0 || observation.input.size() == 0) {
        continue;
      }
      Eigen::VectorXd arm_observation_state;
      Eigen::VectorXd arm_observation_input;
      Eigen::VectorXd trunk_observation_state;
      Eigen::VectorXd chassis_observation_input;
      Eigen::VectorXd chassis_observation_state;
      switch(model_type_) {
        case mobile_manipulator::ManipulatorModelType::DefaultManipulator: {
          arm_observation_state = observation.state.tail(interface_.getManipulatorModelInfo().armDim);
          arm_observation_input = observation.input.tail(interface_.getManipulatorModelInfo().armDim);
          trunk_observation_state.setZero(3);
          chassis_observation_state.setZero(3);
          break;
        }
        case mobile_manipulator::ManipulatorModelType::OmniWheelBasedMobileManipulator: {
          arm_observation_state = observation.state.tail(interface_.getManipulatorModelInfo().armDim);
          arm_observation_input = observation.input.tail(interface_.getManipulatorModelInfo().armDim);
          trunk_observation_state.setZero(3);
          chassis_observation_input = observation.input.head(3);
          const scalar_t theta = observation.state.head(3)[2];
          const scalar_t w_vx = chassis_observation_input[0];
          const scalar_t w_vy = chassis_observation_input[1];
          const scalar_t base_vx = w_vx * cos(theta) + w_vy * sin(theta);
          const scalar_t base_vy = w_vx * sin(-theta) +w_vy * cos(theta);
          chassis_observation_input[0] = base_vx;
          chassis_observation_input[1] = base_vy;
          chassis_observation_state = observation.state.head(3);
          const auto r_world_base = getBasePosition(observation.state, model_info_);
          const Eigen::Quaternion<scalar_t> q_world_base = getBaseOrientation(observation.state, model_info_);
          pubTF(r_world_base, q_world_base, "map", "base_link");
          Eigen::Quaterniond map_odom_q = Eigen::Quaterniond::Identity();
          Eigen::Vector3d map_odom_pose = Eigen::Vector3d::Zero();
          pubTF(map_odom_pose, map_odom_q, "map", "odom");
          publishChassisCmd(chassis_observation_state, chassis_observation_input);
          break;
        }
        default: {
          throw std::invalid_argument("Invalid manipulator model type provided.");
        }
      }
      // publishChassisCmd(chassis_observation_state, chassis_observation_input);
      if (real_state_enable_ && tiangong2pro_motion_monitor_) {
        std::vector<double> arm_observation_vector(arm_observation_state.data(), arm_observation_state.data() + arm_observation_state.size());
        size_t start_index = interface_.getManipulatorModelInfo().stateDim - interface_.getManipulatorModelInfo().dofNames.size();
        std::vector<double> cur_real_robot_state_vector(cur_real_robot_state_.data() + start_index, cur_real_robot_state_.data() + interface_.getManipulatorModelInfo().stateDim);
        tiangong2pro_motion_monitor_->checkJointControlStatus(arm_observation_vector, cur_real_robot_state_vector);
      }
      if (!isReferenceValid()) {
        // RCLCPP_WARN(node_->get_logger(), "Reference has timed out");
        continue;
      }

      switch (control_type_) {
        case ControlType::trajectory_controller: {
          sendGoal(arm_observation_state);
          sendGoalToMujoco(arm_observation_state, arm_observation_input);
        }
        break;
        case ControlType::follow_controller: {
          if (collision_check_config_.enableCollisionCheck) {
            auto res = checkSelfCollision(observation);
            // RCLCPP_INFO(node_->get_logger(), "Collision check: min_distance=%.3f, first_link=%s, second_link=%s",
            //             res.minDistance, res.firstLinkName.c_str(), res.secondLinkName.c_str());
            if(res.minDistance > collision_check_config_.minimumDistance) {
              sendFollowControl(arm_observation_state);
              Vector7d left_ee_pose, right_ee_pose;
              forwardKinematic(observation.state, 1, left_ee_pose);
              forwardKinematic(observation.state, 0, right_ee_pose);
              publishEEPose(dual_arm_pub_cmd_, left_ee_pose, right_ee_pose);
              sendGoalToMujoco(arm_observation_state, arm_observation_input);
            }
          } else {
            sendFollowControl(arm_observation_state);
            Vector7d left_ee_pose, right_ee_pose;
            forwardKinematic(observation.state, 1, left_ee_pose);
            forwardKinematic(observation.state, 0, right_ee_pose);
            publishEEPose(dual_arm_pub_cmd_, left_ee_pose, right_ee_pose);
            sendGoalToMujoco(arm_observation_state, arm_observation_input);
          }
        }
        break;
        case ControlType::mujoco: {
          sendGoalToMujoco(arm_observation_state, arm_observation_input);
        }
        break;
        default:
          RCLCPP_ERROR_STREAM(node_->get_logger(), "Tiangong2Pro control type: unknown");
          break;
      }
      ready_qg_ = false;
    }
    RCLCPP_ERROR_STREAM(node_->get_logger(), " Tiangong2Pro trajectory sending thread exit");
  }
  catch (const std::runtime_error &ex)
  {
    RCLCPP_ERROR_STREAM(node_->get_logger(), 
                "Exception in sendJointStateToController: " << ex.what());
  }
}


void Tiangong2ProController::publishChassisCmd(const Eigen::VectorXd &chassis_observation_state, const Eigen::VectorXd &chassis_observation_input)
{
  geometry_msgs::msg::PoseStamped pose_w2b;
  pose_w2b.header.stamp = rclcpp::Clock().now();
  pose_w2b.header.frame_id = "map";
  pose_w2b.pose.position.x = chassis_observation_state(0);
  pose_w2b.pose.position.y = chassis_observation_state(1);
  pose_w2b.pose.position.z = 0;
  Eigen::Vector3d rpy(0, 0, chassis_observation_state(2));
  Eigen::Quaterniond q = Eigen::AngleAxisd(rpy(2), Eigen::Vector3d::UnitZ()) * 
                        Eigen::AngleAxisd(rpy(1), Eigen::Vector3d::UnitY()) * 
                        Eigen::AngleAxisd(rpy(0), Eigen::Vector3d::UnitX());
  pose_w2b.pose.orientation.x = q.x();
  pose_w2b.pose.orientation.y = q.y();
  pose_w2b.pose.orientation.z = q.z();
  pose_w2b.pose.orientation.w = q.w();
  pub_pose_w2b_publisher_->publish(pose_w2b);


  if (chassis_observation_input.size() == 0)
    return;

  geometry_msgs::msg::TwistStamped chassisCmd;
  chassisCmd.header.stamp = rclcpp::Clock().now() + rclcpp::Duration::from_seconds(0.5);
  // chassisCmd.header.frame_id = "chassis_nav";
  chassisCmd.header.frame_id = "chassis_mpc";
  auto limitValue = [](double value, double limit) {
    if (value > abs(limit)) { return abs(limit); }
    else if (value < -abs(limit)) { return -abs(limit); }
    else { return value; }
  };
  chassisCmd.twist.linear.x = limitValue(chassis_observation_input(0), 0.3);
  chassisCmd.twist.linear.y = limitValue(chassis_observation_input(1), 0.3);
  chassisCmd.twist.angular.z = limitValue(chassis_observation_input(2), 0.5);
  pub_vel_cmd_publisher_->publish(chassisCmd);
}


void Tiangong2ProController::sendGoal(const Eigen::VectorXd &arm_observation_state)
{
  trajectory_msgs::msg::JointTrajectory trajectory;
  trajectory_msgs::msg::JointTrajectoryPoint point;
  std::vector<trajectory_msgs::msg::JointTrajectoryPoint> cache_points;
  trajectory.header.stamp = node_->get_clock()->now();
  if (model_info_.dofNames.size() < arm_observation_state.size()) {
    RCLCPP_ERROR_STREAM(node_->get_logger(), "dofNames size error");
    return;
  }
  trajectory.joint_names.clear();
  for (int i = 0; i < arm_observation_state.size(); i++) {
    trajectory.joint_names.push_back(model_info_.dofNames[model_info_.dofNames.size() - arm_observation_state.size() + i]);
  }
  point.positions.resize(arm_observation_state.size(), 0.0);
  for (int joint_idx = 0; joint_idx < arm_observation_state.size(); joint_idx++) {
    point.positions[joint_idx] = arm_observation_state(joint_idx);
  }
  point.time_from_start = rclcpp::Duration::from_seconds(0.1);
  cache_points.push_back(point);
  trajectory.points = cache_points;
  trajectory_action_client_->sendGoal(trajectory);
}


void Tiangong2ProController::sendFollowControl(const Eigen::VectorXd &arm_observation_state)
{
  std_msgs::msg::Float64MultiArray double_arm_msg;
  double_arm_msg.data.resize(arm_observation_state.size());
  if (arm_observation_state.size() == 14) {
    for (int i = 0; i < 14; i++) {
      double_arm_msg.data[i] = arm_observation_state(i);
    }
  } else if (arm_observation_state.size() == 17) {
    for (int i = 0; i < 3; i++) {
      double_arm_msg.data[i + 14] = arm_observation_state(i);
    }
    for (int i = 0; i < 14; i++) {
      double_arm_msg.data[i] = arm_observation_state(i + 3);
    }
  }
  f_controller_publisher_->publish(double_arm_msg);
}


void Tiangong2ProController::sendGoalToMujoco(const Eigen::VectorXd &arm_observation_state, const Eigen::VectorXd &arm_observation_input)
{
  sensor_msgs::msg::JointState joint_state;
  joint_state.header.stamp = node_->get_clock()->now();
  joint_state.name.resize(arm_observation_state.size());
  joint_state.position.resize(arm_observation_state.size());
  joint_state.velocity.resize(arm_observation_state.size());
  for (int i = 0; i < arm_observation_state.size(); i++) {
    joint_state.name[i] = model_info_.dofNames[model_info_.dofNames.size() - arm_observation_state.size() + i];
  }
  for (int joint_idx = 0; joint_idx < arm_observation_state.size(); joint_idx++) {
    joint_state.position[joint_idx] = arm_observation_state(joint_idx);
    joint_state.velocity[joint_idx] = arm_observation_input(joint_idx);
  }
  mujoco_publisher_->publish(joint_state);
}


void Tiangong2ProController::publishEEPose(rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr publisher, 
                                        Vector7d &left_ee_pose, Vector7d &right_ee_pose)
{
  geometry_msgs::msg::PoseArray pose_array_msg;
  pose_array_msg.header.stamp = node_->get_clock()->now();
  pose_array_msg.header.frame_id = "base_link";
  geometry_msgs::msg::Pose left_pose;
  left_pose.position.x = left_ee_pose[0];
  left_pose.position.y = left_ee_pose[1];
  left_pose.position.z = left_ee_pose[2];
  left_pose.orientation.x = left_ee_pose[3];
  left_pose.orientation.y = left_ee_pose[4];
  left_pose.orientation.z = left_ee_pose[5];
  left_pose.orientation.w = left_ee_pose[6];
  geometry_msgs::msg::Pose right_pose;
  right_pose.position.x = right_ee_pose[0];
  right_pose.position.y = right_ee_pose[1];
  right_pose.position.z = right_ee_pose[2];
  right_pose.orientation.x = right_ee_pose[3];
  right_pose.orientation.y = right_ee_pose[4];
  right_pose.orientation.z = right_ee_pose[5];
  right_pose.orientation.w = right_ee_pose[6];

  pose_array_msg.poses.push_back(left_pose);
  pose_array_msg.poses.push_back(right_pose);
  publisher->publish(pose_array_msg);
}


void Tiangong2ProController::publishTrajectories()
{
  std::lock_guard<std::mutex> lock(reference_status_mutex_);
  if (last_reference_processed_seq_ != reference_trajectory_seq_) {
    last_reference_processed_seq_ = reference_trajectory_seq_;
    new_reference_data_ = true;  
  } else {
    new_reference_data_ = false;  
  }

  if (last_cmd_processed_seq_ != cmd_trajectory_seq_) {
    last_cmd_processed_seq_ = cmd_trajectory_seq_;
    new_cmd_data_ = true;  
  } else {
    new_cmd_data_ = false;  
  }

  SystemObservation observation;
  {
    std::lock_guard<std::mutex> lock(latest_observation_mutex_);
    observation = latest_observation_;
  }
  if (1) {
    Vector7d left_ee_pose, right_ee_pose;
    forwardKinematic(cur_real_robot_state_, 0, right_ee_pose);
    forwardKinematic(cur_real_robot_state_, 1, left_ee_pose);
    publishEEPose(dual_arm_pub_, left_ee_pose, right_ee_pose);
  }
  if(!new_reference_data_ && !new_cmd_data_) {
    return;
  }
  auto path_creator = [this](const Eigen::Vector3d& pos, const Eigen::Quaterniond& ori) {
    nav_msgs::msg::Path path;
    path.header.stamp = this->node_->now();
    path.header.frame_id = "base_link";
    
    geometry_msgs::msg::PoseStamped pose;
    pose.header = path.header;
    pose.pose.position.x = pos.x();
    pose.pose.position.y = pos.y();
    pose.pose.position.z = pos.z();
    pose.pose.orientation.x = ori.x();
    pose.pose.orientation.y = ori.y();
    pose.pose.orientation.z = ori.z();
    pose.pose.orientation.w = ori.w();
    
    path.poses.push_back(pose);
    return path;
};
  auto left_it = trajectory_cmd_.find("left");
  auto right_it = trajectory_cmd_.find("right");
  auto chassis_it = trajectory_cmd_.find("chassis");
  auto trunk_it = trajectory_cmd_.find("trunk");
  if (right_it != trajectory_cmd_.end() && !right_it->second.poses.empty() && traj_pubs_["right_tcp_link"])
  {
    const auto right_trajectories = gaol_pose_target_trajectories_(right_it->second, observation);
    traj_pubs_["right_tcp_link"]->publishTargetTrajectories(right_trajectories);
    auto pose = right_it->second.poses.back().pose;
    Eigen::Vector3d right_ref_pos(pose.position.x, pose.position.y, pose.position.z);
    Eigen::Quaterniond right_ref_rot(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
    pubTF(right_ref_pos, right_ref_rot, "base_link", "right_reference_frame");
    pubCmd(cmd_publishers_["right"], "base_link", right_ref_pos, right_ref_rot);
    // trajectory_cmd_.erase(right_it);   
  }
  if (left_it != trajectory_cmd_.end() && !left_it->second.poses.empty() && traj_pubs_["left_tcp_link"])
  {
    const auto left_trajectories = gaol_pose_target_trajectories_(left_it->second, observation);
    traj_pubs_["left_tcp_link"]->publishTargetTrajectories(left_trajectories);
    auto pose = left_it->second.poses.back().pose;
    Eigen::Vector3d left_ref_pos(pose.position.x, pose.position.y, pose.position.z);
    Eigen::Quaterniond left_ref_rot(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
    pubTF(left_ref_pos, left_ref_rot, "base_link", "left_reference_frame");
    pubCmd(cmd_publishers_["left"], "base_link", left_ref_pos, left_ref_rot);
    // trajectory_cmd_.erase(left_it);
  }
  if (chassis_it != trajectory_cmd_.end() && !chassis_it->second.poses.empty() && traj_pubs_["base_link"])
  {
    const auto chassis_trajectories = gaol_pose_target_trajectories_(chassis_it->second, observation);
    traj_pubs_["base_link"]->publishTargetTrajectories(chassis_trajectories);
    auto pose = chassis_it->second.poses.back().pose;
    Eigen::Vector3d chassis_ref_pos(pose.position.x, pose.position.y, pose.position.z);
    Eigen::Quaterniond chassis_ref_rot(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
    pubTF(chassis_ref_pos, chassis_ref_rot, "map", "chassis_reference_frame");
    pubCmd(cmd_publishers_["base"], "map", chassis_ref_pos, chassis_ref_rot);
    // trajectory_cmd_.erase(chassis_it);
  }
  if (trunk_it != trajectory_cmd_.end() && !trunk_it->second.poses.empty() && traj_pubs_["trunk_4_link"])
  {
    const auto trunk_trajectories = gaol_pose_target_trajectories_(trunk_it->second, observation);
    traj_pubs_["trunk_4_link"]->publishTargetTrajectories(trunk_trajectories);
    auto pose = trunk_it->second.poses.back().pose;
    Eigen::Vector3d trunk_ref_pos(pose.position.x, pose.position.y, pose.position.z);
    Eigen::Quaterniond trunk_ref_rot(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
    pubTF(trunk_ref_pos, trunk_ref_rot, "base_link", "trunk_reference_frame");
    pubCmd(cmd_publishers_["trunk"], "base_link", trunk_ref_pos, trunk_ref_rot);
    // trajectory_cmd_.erase(trunk_it);
  }
}

void Tiangong2ProController::stateLoop()
{
  static rclcpp::Time last_state_time = rclcpp::Clock().now();
  rclcpp::Rate rate(200);
  while (rclcpp::ok())
  {
    switch (state_)
    {
    case TaskState::idle:
    {
      if (!trajectory_cmd_.empty())
      {
        state_ = TaskState::ready;
      }
    }
    break;
    case TaskState::ready:
    {
      trigger();
      state_ = TaskState::running;
    }
    break;
    case TaskState::running:
    {
      publishTrajectories();
      trigger();
    }
    break;
    case TaskState::stop:
    {
    }
    break;
    default:
      RCLCPP_ERROR_STREAM(node_->get_logger(), "qgrobot task state: unknown");
      break;
    }

    if (stop_thread_) { break; }
    rclcpp::Time now = rclcpp::Clock().now();
    rclcpp::Duration duration = now - last_state_time;
    last_state_time = now;
    if (duration.nanoseconds() > 100000000.0) {
      RCLCPP_WARN(node_->get_logger(),
                  "state_loop: more than 100ms, duration %.3fms _+_+_+_@_@_@_-_-_-_",
                  (double)duration.seconds() * 1000.0);
    } 
    rate.sleep();
  }
  RCLCPP_INFO(node_->get_logger(), "State loop thread exit");
}


void Tiangong2ProController::pubTF(const Eigen::Vector3d &pose, const Eigen::Quaterniond &orientation, std::string base_frame, std::string child_frame)
{
  geometry_msgs::msg::TransformStamped base_tf;
  base_tf.header.stamp = node_->get_clock()->now();
  base_tf.header.frame_id = base_frame;
  base_tf.child_frame_id = child_frame;
  base_tf.transform.translation = ros_msg_helpers::getVectorMsg(pose);
  base_tf.transform.rotation = ros_msg_helpers::getOrientationMsg(orientation);
  tfBroadcaster_.sendTransform(base_tf);
}

void Tiangong2ProController::pubCmd(rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr publisher,
                                std::string frame_id, const Eigen::Vector3d &pose, const Eigen::Quaterniond &orientation)
{
  geometry_msgs::msg::PoseStamped cmd_pose;
  cmd_pose.header.stamp = rclcpp::Clock().now();
  cmd_pose.header.frame_id = frame_id;
  cmd_pose.pose.position.x = pose(0);
  cmd_pose.pose.position.y = pose(1);
  cmd_pose.pose.position.z = pose(2);
  cmd_pose.pose.orientation.x = orientation.x();
  cmd_pose.pose.orientation.y = orientation.y();
  cmd_pose.pose.orientation.z = orientation.z();
  cmd_pose.pose.orientation.w = orientation.w();
  publisher->publish(cmd_pose);
}

void Tiangong2ProController::rolloutPolicy(const SystemObservation& curObservation, const scalar_t& timeStep, const PrimalSolution& policy, SystemObservation& nextObservation) {

  const auto activePrimalSolutionPtr = &policy;
  if (rolloutPtr_ == nullptr) {
    throw std::runtime_error("[MRT_BASE::rolloutPolicy] rollout class is not set! Use initRollout() to initialize it!");
  }

  if (activePrimalSolutionPtr == nullptr) {
    throw std::runtime_error("[MRT_BASE::rolloutPolicy] updatePolicy() should be called first!");
  }
  auto currentTime = curObservation.time;
  auto currentState = curObservation.state;
  if (currentTime > activePrimalSolutionPtr->timeTrajectory_.back()) {
    std::cerr << "The requested currentTime is greater than the received plan: " << std::to_string(currentTime) << ">"
              << std::to_string(activePrimalSolutionPtr->timeTrajectory_.back()) << "\n";
  }
  // perform a rollout
  scalar_array_t timeTrajectory;
  size_array_t postEventIndicesStock;
  vector_array_t stateTrajectory, inputTrajectory;
  const scalar_t finalTime = currentTime + timeStep;
  ModeSchedule tempSchedule = activePrimalSolutionPtr->modeSchedule_;
  rolloutPtr_->run(currentTime, currentState, finalTime, activePrimalSolutionPtr->controllerPtr_.get(),
                    tempSchedule, timeTrajectory, postEventIndicesStock, stateTrajectory, inputTrajectory);

  nextObservation.state = stateTrajectory.back();
  nextObservation.input = inputTrajectory.back();
  nextObservation.time = finalTime;
  nextObservation.mode = activePrimalSolutionPtr->modeSchedule_.modeAtTime(finalTime);
}

CollisionCheckResult Tiangong2ProController::checkSelfCollision(
    const SystemObservation &curObservation) {
  const auto start_time = node_->now();

  static const auto &model = pinocchio_interface_.getModel();
  static auto &data = pinocchio_interface_.getData();

  // 更新机器人状态
  pinocchio::forwardKinematics(model, data, curObservation.state);
  pinocchio::updateFramePlacements(model, data);
  pinocchio::updateGlobalPlacements(model, data);

  // 计算当前构型的碰撞距离
  const std::vector<hpp::fcl::DistanceResult> distanceArray =
      pinocchio_geometry_interface_->computeDistances(pinocchio_interface_);

  // 找出最小距离的link对
  CollisionCheckResult result;
  result.minDistance = std::numeric_limits<scalar_t>::max();

  for (size_t i = 0; i < distanceArray.size(); ++i) {
    if (distanceArray[i].min_distance < result.minDistance) {
      result.minDistance = distanceArray[i].min_distance;
      const auto &collisionPair =
          pinocchio_geometry_interface_->getGeometryModel().collisionPairs[i];
      result.firstLinkName = pinocchio_geometry_interface_->getGeometryModel()
                                 .geometryObjects[collisionPair.first]
                                 .name;
      result.secondLinkName = pinocchio_geometry_interface_->getGeometryModel()
                                  .geometryObjects[collisionPair.second]
                                  .name;
      result.nearestPoint1 = distanceArray[i].nearest_points[0];
      result.nearestPoint2 = distanceArray[i].nearest_points[1];
    }
  }

  return result;
}
void Tiangong2ProController::GenerateGeometryInterface(
    const PinocchioInterface &pinocchioInterface, const std::string &taskFile,
    const std::string &prefix) {
  std::vector<std::pair<size_t, size_t>> collisionObjectPairs;
  std::vector<std::pair<std::string, std::string>> collisionLinkPairs;

  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);

  // 加载配置
  collision_check_config_.enableCollisionCheck = false; // 默认不启用
  loadData::loadPtreeValue(pt, collision_check_config_.enableCollisionCheck,
                           prefix + ".enableCollisionCheck", true);
  loadData::loadPtreeValue(pt, collision_check_config_.minimumDistance,
                           prefix + ".minimumDistance", true);

  // 加载碰撞对
  bool loadSuccess = true;
  loadData::loadStdVectorOfPair(taskFile, prefix + ".collisionObjectPairs",
                                collisionObjectPairs, false);
  loadData::loadStdVectorOfPair(taskFile, prefix + ".collisionLinkPairs",
                                collisionLinkPairs, true);

  collision_check_config_.loadSuccess = loadSuccess;
  pinocchio_geometry_interface_ = std::make_unique<PinocchioGeometryInterface>(
      pinocchioInterface, collisionLinkPairs, collisionObjectPairs);
}
}
}

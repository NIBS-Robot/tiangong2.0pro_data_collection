#include "rclcpp/rclcpp.hpp"
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/fwd.hpp>
#include "pinocchio/algorithm/joint-configuration.hpp"
#include "pinocchio/algorithm/rnea-derivatives.hpp"
#include "pinocchio/parsers/urdf.hpp"
#include <ocs2_mpc/SystemObservation.h>
#include <ocs2_ros_interfaces/mrt/MRT_ROS_Dummy_Loop.h>
#include <ocs2_ros_interfaces/mrt/MRT_ROS_Interface.h>
#include <tiangong2pro_controller/MobileManipulatorInterface.h>
#include <tiangong2pro_controller/MobileManipulatorPinocchioMapping.h>
#include "tiangong2pro_controller_bringup/tiangong2pro_controller.hpp"
#include "tiangong2pro_controller_bringup/tiangong2pro_robot_state.hpp"
#include "tiangong2pro_controller_bringup/tiangong2pro_mrt_loop.hpp"
#include <sensor_msgs/msg/joint_state.hpp>


using namespace ocs2;
using namespace mobile_manipulator;

TargetTrajectories goalPoseToTargetTrajectories(
  const nav_msgs::msg::Path& path,
  const SystemObservation& observation)
{
  // Check if path is empty
  if (path.poses.empty()) {
    return { {}, {}, {} }; 
}

  scalar_array_t time_trajectory;
  time_trajectory.reserve(path.poses.size());

  vector_array_t state_trajectory;
  state_trajectory.reserve(path.poses.size());
  
  vector_array_t input_trajectory;
  input_trajectory.reserve(path.poses.size());

  for (const auto& pose_stamped : path.poses) {
    double time_second = pose_stamped.header.stamp.sec + pose_stamped.header.stamp.nanosec*1e-9;

    time_trajectory.push_back(time_second + observation.time);

    const auto& position = pose_stamped.pose.position;
    const auto& orientation = pose_stamped.pose.orientation;
    
    vector_t state(7);
    state << position.x, position.y, position.z,
              orientation.x, orientation.y, orientation.z, orientation.w;
    state_trajectory.push_back(state);

    input_trajectory.push_back(vector_t::Zero(observation.input.size()));
  }

  return {time_trajectory, state_trajectory, input_trajectory};
}


int main(int argc, char** argv)
{
  const std::string robotName = "mobile_manipulator";
  // Initialize ros node
  rclcpp::init(argc, argv);
  rclcpp::Node::SharedPtr node = rclcpp::Node::make_shared(
      robotName + "_mrt",
      rclcpp::NodeOptions()
          .allow_undeclared_parameters(true)
          .automatically_declare_parameters_from_overrides(true));

  // Get node parameters
  std::string taskFile = node->get_parameter("taskFile").as_string();
  std::string libFolder = node->get_parameter("libFolder").as_string();
  std::string urdfFile = node->get_parameter("urdfFile").as_string();
  bool debug = node->get_parameter("visualize").as_bool();
  RCLCPP_INFO(node->get_logger(), "debug: %d", debug);

  // Robot Interface
  mobile_manipulator::MobileManipulatorInterface interface(taskFile, libFolder, taskFile, urdfFile);
  MobileManipulatorPinocchioMapping pinocchio_mapping(interface.getManipulatorModelInfo());
  auto pinocchio_interface = interface.getPinocchioInterface();

  MRT_ROS_Interface mrt(robotName);
  mrt.initRollout(&interface.getRollout());
  mrt.launchNodes(node);

  auto tiangong2pro_controller = std::make_shared<Tiangong2ProController>(node, interface, &goalPoseToTargetTrajectories);
  auto tiangong2pro_robot_state = std::make_shared<Tiangong2Pro_motion::Tiangong2ProRobotState>(interface, debug);
  auto dummy = std::make_shared<ocs2::Tiangong2ProMrtLoop>(mrt, interface, tiangong2pro_controller);
  dummy->robot_state_ = tiangong2pro_robot_state;
  dummy->subscribeObservers({tiangong2pro_controller});
  tiangong2pro_robot_state->thread_work_->join();

  // initial state
  SystemObservation init_observation;
  init_observation.state = tiangong2pro_robot_state->getRealRobotState();
  // init_observation.state.setZero(interface.getManipulatorModelInfo().stateDim);
  init_observation.input.setZero(interface.getManipulatorModelInfo().inputDim);
  init_observation.time = 0.0;

  auto getArmEeFramePose = [&](size_t armIndex)
  {
    EndEffectorKinematics<scalar_t>* eeKinematics = interface.getExtendedReferenceManagerPtr()->getEEKinematics(armIndex);
    PinocchioEndEffectorKinematics* armKinematics = dynamic_cast<PinocchioEndEffectorKinematics*>(eeKinematics);
    armKinematics->setPinocchioInterface(pinocchio_interface);
    const auto& model = pinocchio_interface.getModel();
    auto& data = pinocchio_interface.getData();
    const auto q = pinocchio_mapping.getPinocchioJointPosition(init_observation.state);
    pinocchio::forwardKinematics(model, data, q);
    pinocchio::updateFramePlacements(model, data);
    std::vector<std::string> endEffectorIds_ = armKinematics->getIds();
    auto pose = armKinematics->getPosition(init_observation.state).front();
    auto referenceOrientation = armKinematics->getOrientation(init_observation.state).front();
    Eigen::VectorXd result(7);
    result << armKinematics->getPosition(init_observation.state).front(), referenceOrientation.coeffs();
    return result;
  };

  vector_t init_target(7);
  init_target.head(3) << 1, 0, 1;
  init_target.tail(4) << Eigen::Quaternion<scalar_t>(1, 0, 0, 0).coeffs();
  const vector_t zero_input = vector_t::Zero(interface.getManipulatorModelInfo().inputDim);
  const TargetTrajectories init_ref_trajectories({init_observation.time},
                                                  {init_target}, {zero_input});

  TargetTrajectories init_rarm_ref_trajectories({0.0}, {getArmEeFramePose(0)}, {init_observation.input});
  TargetTrajectories init_larm_ref_trajectories({0.0}, {getArmEeFramePose(1)}, {init_observation.input});

  vector_t chassisinitTarget(7);
  chassisinitTarget.head(3) << 0, 0, 0;
  chassisinitTarget.tail(4) << Eigen::Quaternion<scalar_t>(1, 0, 0, 0).coeffs();
  TargetTrajectories init_chassis_target_trajectories({0.0}, {chassisinitTarget}, {init_observation.input});

  vector_t trunkinitTarget(7);
  trunkinitTarget.head(3) << 0, 0, 0.949;
  trunkinitTarget.tail(4) << Eigen::Quaternion<scalar_t>(1, 0, 0, 0).coeffs();
  TargetTrajectories init_trunk_target_trajectories({0.0}, {trunkinitTarget}, {init_observation.input});

  // // Run dummy (loops while ros is ok)
  // dummy->run(init_observation, init_ref_trajectories,
  //          {init_rarm_ref_trajectories,
  //          init_larm_ref_trajectories,
  //          init_chassis_target_trajectories});

  // dummy->run(init_observation, init_ref_trajectories,
  //          {init_rarm_ref_trajectories,
  //          init_larm_ref_trajectories});

  dummy->run(init_observation, init_ref_trajectories,
           {init_rarm_ref_trajectories,
           init_larm_ref_trajectories,
           init_trunk_target_trajectories,
           init_chassis_target_trajectories});

  // Successful exit
  return 0;
}

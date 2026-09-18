#include <ocs2_ddp/GaussNewtonDDP_MPC.h>
#include <tiangong2pro_controller/MobileManipulatorInterface.h>
#include <tiangong2pro_controller_bringup/task/TaskReceiver.hpp>
#include <ocs2_ros_interfaces/mpc/MPC_ROS_Interface.h>
#include <ocs2_ros_interfaces/synchronized_module/RosReferenceManager.h>
#include <ocs2_core/misc/LoadData.h>

#include "rclcpp/rclcpp.hpp"

#include <ocs2_sqp/SqpMpc.h>
#include <ocs2_slp/SlpMpc.h>

using namespace ocs2;
using namespace mobile_manipulator;

int main(int argc, char** argv)
{
  const std::string robotName = "mobile_manipulator";

  // Initialize ros node
  rclcpp::init(argc, argv);
  rclcpp::Node::SharedPtr node = rclcpp::Node::make_shared(
      robotName + "_mpc",
      rclcpp::NodeOptions()
          .allow_undeclared_parameters(true)
          .automatically_declare_parameters_from_overrides(true));
  // Get node parameters
  std::string taskFile = node->get_parameter("taskFile").as_string();
  std::string libFolder = node->get_parameter("libFolder").as_string();
  std::string urdfFile = node->get_parameter("urdfFile").as_string();

  std::vector<std::string> targetFramesNames;
  loadData::loadStdVector(taskFile, "model_information.eeFrame", targetFramesNames, false);


  // Robot interface
  MobileManipulatorInterface interface(taskFile, libFolder, taskFile, urdfFile);

  // Task receiver
  auto taskReceiverPtr = std::make_shared<TaskReceiver>(
      node, interface.getSwitchedModelReferenceManagerPtr()->getControlStrategy(),
      robotName);

  // ROS ReferenceManager
  auto rosReferenceManagerPtr = std::make_shared<ocs2::RosReferenceManager>(robotName, interface.getReferenceManagerPtr());
  rosReferenceManagerPtr->subscribe(node, targetFramesNames);
  // rosReferenceManagerPtr->subscribe(node);

  // MPC
  ocs2::GaussNewtonDDP_MPC mpc(interface.mpcSettings(), interface.ddpSettings(), interface.getRollout(),
                               interface.getOptimalControlProblem(), interface.getInitializer());
  mpc.getSolverPtr()->setReferenceManager(rosReferenceManagerPtr);
  mpc.getSolverPtr()->addSynchronizedModule(taskReceiverPtr);

  // Launch MPC ROS node
  MPC_ROS_Interface mpcNode(mpc, robotName);
  mpcNode.launchNodes(node);
  // Successful exit
  return 0;
}

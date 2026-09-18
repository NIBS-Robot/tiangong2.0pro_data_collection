#include <tiangong2pro_controller_bringup/task/TaskKeyboardPublisher.hpp>
#include "rclcpp/rclcpp.hpp"

using namespace ocs2;
using namespace mobile_manipulator;

int main(int argc, char** argv)
{
  const std::string robotName = "mobile_manipulator";

  // Initialize ros node
  rclcpp::init(argc, argv);
  rclcpp::Node::SharedPtr node = rclcpp::Node::make_shared(
      robotName + "_mpc_mode_schedule",
      rclcpp::NodeOptions()
          .allow_undeclared_parameters(true)
          .automatically_declare_parameters_from_overrides(true));
  // Get node parameters
  const std::string taskCommandFile =
      node->get_parameter("taskCommandFile").as_string();
  std::cerr << "Loading task file: " << taskCommandFile << std::endl;

  TaskKeyboardPublisher taskCommand(node, taskCommandFile, robotName, true);

  while (rclcpp::ok()) {
    taskCommand.getKeyboardCommand();
  }

  // Successful exit
  return 0;
}

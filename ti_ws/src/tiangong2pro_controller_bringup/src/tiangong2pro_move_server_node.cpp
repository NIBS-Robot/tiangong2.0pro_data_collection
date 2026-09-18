#include "rclcpp/rclcpp.hpp"
#include "tiangong2pro_controller_bringup/tiangong2pro_move_server.hpp"

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  
  auto node = std::make_shared<rclcpp::Node>(
    "tiangong2pro_move_server",
    rclcpp::NodeOptions().allow_undeclared_parameters(true)
                        .automatically_declare_parameters_from_overrides(true)
  );
  
  auto server = std::make_shared<tiangong2pro_controller::Tiangong2ProMoveActionServer>(node);
  
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
} 
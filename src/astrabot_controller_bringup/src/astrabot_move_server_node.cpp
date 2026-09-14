#include "rclcpp/rclcpp.hpp"
#include "astrabot_controller_bringup/astrabot_move_server.hpp"

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  
  auto node = std::make_shared<rclcpp::Node>(
    "astrabot_move_server",
    rclcpp::NodeOptions().allow_undeclared_parameters(true)
                        .automatically_declare_parameters_from_overrides(true)
  );
  
  auto server = std::make_shared<astrabot_controller::AstrabotMoveActionServer>(node);
  
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
} 
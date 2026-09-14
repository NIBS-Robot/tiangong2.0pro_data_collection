#include "astrabot_controller_bringup/astrabot_interactive.hpp"


int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<AstrabotInteractive>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
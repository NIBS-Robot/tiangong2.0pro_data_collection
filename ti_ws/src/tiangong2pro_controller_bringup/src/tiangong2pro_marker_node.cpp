#include "tiangong2pro_controller_bringup/tiangong2pro_interactive.hpp"


int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<Tiangong2ProInteractive>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
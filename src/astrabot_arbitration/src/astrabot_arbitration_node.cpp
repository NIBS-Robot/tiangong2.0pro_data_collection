#include "rclcpp/rclcpp.hpp"
#include "astrabot_arbitration/astrabot_arbitration.hpp"


int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::NodeOptions node_options;
    rclcpp::Node::SharedPtr node = rclcpp::Node::make_shared("astrabot_arbitration");

    // rclcpp::executors::SingleThreadedExecutor executor;
    // executor.add_node(node);
    // std::thread([&executor]()
    //             { executor.spin(); })
    //             .detach();
    RCLCPP_INFO(node->get_logger(), "astrabot arbitration Node initialized successfully");

    astrabot_arbitration::AstrabotArbitration arb(node);

    rclcpp::spin(node);

    return 0;
}
#pragma once

#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/interactive_marker.hpp>
#include <visualization_msgs/msg/interactive_marker_control.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/interactive_marker_feedback.hpp>
#include <interactive_markers/interactive_marker_server.hpp>
#include <std_msgs/msg/string.hpp>
#include "tiangong2pro_controller/nlohmann/json.hpp"
#include <memory>

class Tiangong2ProInteractive : public rclcpp::Node
{
public:
    explicit Tiangong2ProInteractive(const std::string& node_name = "tiangong2pro_interactive");

private:
    std::shared_ptr<interactive_markers::InteractiveMarkerServer> right_server_;
    std::shared_ptr<interactive_markers::InteractiveMarkerServer> left_server_;
    std::shared_ptr<interactive_markers::InteractiveMarkerServer> base_server_;
    std::shared_ptr<interactive_markers::InteractiveMarkerServer> trunk_server_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;

    void createInteractiveMarkers();
    visualization_msgs::msg::InteractiveMarker createMarker(
	    const std::string& base_frame,
        const std::string& name,
        const std::array<double, 3>& position,
        const std::array<double, 4>& orientation);
    
    private:
    void rightProcessFeedback(
        std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback);
    void leftProcessFeedback(
        std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback);
    void baseProcessFeedback(
        std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback);
    void trunkProcessFeedback(
        std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback);
    
    void publishRightPoses(
        std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback);
    void publishLeftPoses(
        std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback);
    void publishBasePoses(
        std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback);
    void publishTrunkPoses(
        std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback);
};

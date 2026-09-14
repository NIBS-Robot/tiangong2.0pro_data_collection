#pragma once

#include <assert.h>

#include <iostream>
#include <fstream>
#include <map>
#include <vector>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include "astrabot_arbitration/msg/robot_ctrl_cmd.hpp"
#include "astrabot_arbitration/arbitration.hpp"
#include "astrabot_arbitration/nlohmann/json.hpp"
#include "astrabot_arbitration/DiagnosticUpdaterTemplate.hpp"
#include "astrabot_controller_interface/srv/trajectory_command.hpp"
#include "nav_msgs/msg/path.hpp"

#include "realtime_tools/realtime_buffer.hpp"
#include "realtime_tools/realtime_publisher.hpp"
#include "realtime_tools/realtime_server_goal_handle.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>

namespace astrabot_arbitration {

struct CtrlConfig {
    std::map<std::string, int> mode;
    std::map<std::string, int> config;
    double delay_time;
};
// struct CtrlConfig {
// 	int mode;
// 	int config;
// };


class AstrabotArbitration
{
public:
    AstrabotArbitration(const rclcpp::Node::SharedPtr& node);

    ~AstrabotArbitration();

	void referenceCmdCallback(const std_msgs::msg::String::SharedPtr msg);

	void referenceCmdCallback1(const astrabot_arbitration::msg::RobotCtrlCmd::SharedPtr msg);

	void pubReferencePose(std::vector<std::string> cur_ctrl_chain,
		std::vector<geometry_msgs::msg::PoseStamped> cur_ctrl_pose);
	void pubReferencePose(
		const std::shared_ptr<astrabot_controller_interface::srv::TrajectoryCommand::Request> request);
	
	void pubCtrlMode(std::vector<std::string> cur_ctrl_chain, std::vector<int> cur_ctrl_mode);
	
	void loadCmdConfig();
	void handleTrajectoryCommand(
        	const std::shared_ptr<astrabot_controller_interface::srv::TrajectoryCommand::Request> request,
        	std::shared_ptr<astrabot_controller_interface::srv::TrajectoryCommand::Response> response);
private:
	rclcpp::Node::SharedPtr node_;
	std::shared_ptr<Arbitration> arbitration_;
	rclcpp::Subscription<std_msgs::msg::String>::SharedPtr
	// rclcpp::Subscription<astrabot_arbitration::msg::RobotCtrlCmd>::SharedPtr
		ctrl_cmd_sub_;
	rclcpp::Publisher<std_msgs::msg::String>::SharedPtr reference_pub_;
	rclcpp::Publisher<std_msgs::msg::String>::SharedPtr ctrlmode_pub_;
	rclcpp::Service<astrabot_controller_interface::srv::TrajectoryCommand>::SharedPtr trajectory_service_;
	rclcpp::Client<astrabot_controller_interface::srv::TrajectoryCommand>::SharedPtr trajectory_client_;

	using RefPublisher = realtime_tools::RealtimePublisher<std_msgs::msg::String>;
	using RefPublisherPtr = std::unique_ptr<RefPublisher>;
	RefPublisherPtr ref_publisher_;
	// 诊断更新器
	std::shared_ptr<astrabot::DiagnosticUpdater<std::shared_ptr<rclcpp::Node>>> diagnostic_updater_;
	void updateArbitrationDiagnosticCb(astrabot::DiagnosticStatues& status);


	std::vector<std::string> ctrl_list_{"human_interv", "remote_operation", 
										"automated_ctrl", "policy_ctrl"};
	std::vector<std::string> ctrl_chain{"left_arm", "right_arm", "trunk", "chassis"};
	std::map<std::string, CtrlConfig> ctrl_config_;
    // std::map<std::string, CtrlConfig> configs;

	std::vector<std::string> cur_ctrl_chain_;
	std::vector<geometry_msgs::msg::PoseStamped> cur_ctrl_pose_;
};



}


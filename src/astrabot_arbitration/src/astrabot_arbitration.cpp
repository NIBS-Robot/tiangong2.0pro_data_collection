#include "astrabot_arbitration/astrabot_arbitration.hpp"



namespace astrabot_arbitration {


AstrabotArbitration::AstrabotArbitration(const rclcpp::Node::SharedPtr& node)
    : node_(node) {

    arbitration_ = std::make_shared<Arbitration>(node_);
    loadCmdConfig();

    ctrl_cmd_sub_ = node_->create_subscription<std_msgs::msg::String>(
    // ctrl_cmd_sub_ = node_->create_subscription<astrabot_arbitration::msg::RobotCtrlCmd>(
        "/reference/pose", 10, std::bind(&AstrabotArbitration::referenceCmdCallback, this, std::placeholders::_1));
    trajectory_service_ = node_->create_service<astrabot_controller_interface::srv::TrajectoryCommand>(
        "trajectory_command",
        std::bind(&AstrabotArbitration::handleTrajectoryCommand, this,
                    std::placeholders::_1, std::placeholders::_2));
    trajectory_client_ = node_->create_client<astrabot_controller_interface::srv::TrajectoryCommand>("trajectory_command_mpc");


    reference_pub_ = node_->create_publisher<std_msgs::msg::String>("/reference/cmd", 1);
    ref_publisher_ = std::make_unique<RefPublisher>(reference_pub_);
    ctrlmode_pub_ = node_->create_publisher<std_msgs::msg::String>("/astrabot/ctrlmode", 1);
    diagnostic_updater_ = std::make_shared<astrabot::DiagnosticUpdater<std::shared_ptr<rclcpp::Node>>>();
  
    diagnostic_updater_->start(node_,     // 节点指针,node_ptr_
                              "Astrabot_EVT",  // 硬件ID,hardware_id_
                              "mpc_arbitration",    // 当前诊断信息组名,group_
                              1.0,             // 诊断信息更新周期,update_period_
                              "1.0.0",           // 硬件版本,hardware_version_
                              "1.0.0",         // 软件版本,software_version_
                              "humble");       // ROS版本,ros_version_
    diagnostic_updater_->add_status_update_call(
        "Init", std::bind(&AstrabotArbitration::updateArbitrationDiagnosticCb, this,
                        std::placeholders::_1));
}

AstrabotArbitration::~AstrabotArbitration() {}


void AstrabotArbitration::referenceCmdCallback(const std_msgs::msg::String::SharedPtr msg) {
    static rclcpp::Time last_larm_time = rclcpp::Clock().now();
    static rclcpp::Time last_rarm_time = rclcpp::Clock().now();
    rclcpp::Time now = rclcpp::Clock().now();
    try {
        // astrabot_arbitration::msg::RobotCtrlCmd::SharedPtr cmd;
        auto cmd = std::make_shared<astrabot_arbitration::msg::RobotCtrlCmd>();

        cmd->header.stamp = node_->now();
        nlohmann::json data = nlohmann::json::parse(msg->data);
        if (data.contains("ctrl_name")) {
            cmd->ctrl_name = data["ctrl_name"];
        }
        if (data.contains("ctrl_priority")) {
            cmd->ctrl_priority = data["ctrl_priority"];
        }
        auto eigenToPoseStamped = [this](const Eigen::Vector3d& pos, const Eigen::Quaterniond& rot) {
            geometry_msgs::msg::PoseStamped pose;
            pose.header.stamp = node_->now();
            pose.pose.position.x = pos[0];
            pose.pose.position.y = pos[1];
            pose.pose.position.z = pos[2];
            pose.pose.orientation.w = rot.w();
            pose.pose.orientation.x = rot.x();
            pose.pose.orientation.y = rot.y();
            pose.pose.orientation.z = rot.z();
            return pose;
        };

        if (data.contains("left_arm")) {
            std::vector<double> left_pos = data["left_arm"]["position"];
            std::vector<double> left_ori = data["left_arm"]["orientation"];
            Eigen::Vector3d ref_l_pos(left_pos[0], left_pos[1], left_pos[2]);
            Eigen::Quaterniond ref_l_rot(left_ori[3], left_ori[0], left_ori[1], left_ori[2]);
            cmd->ctrl_chain.push_back("left_arm");
            cmd->ctrl_pose.push_back(eigenToPoseStamped(ref_l_pos, ref_l_rot));
            rclcpp::Duration l_duration = now - last_larm_time;
            last_larm_time = now;
            if (l_duration.nanoseconds() > 150000000.0) {
              RCLCPP_WARN(node_->get_logger(),
                          "\n***********************************ref_pose_larm: more than 150ms, duration %.3fms _+_+_+_&_&_&_-_-_-_",
                          (double)l_duration.seconds() * 1000.0);
            } 
        }
        if (data.contains("right_arm")) {
            std::vector<double> right_pos = data["right_arm"]["position"];
            std::vector<double> right_ori = data["right_arm"]["orientation"];
            Eigen::Vector3d ref_r_pos(right_pos[0], right_pos[1], right_pos[2]);
            Eigen::Quaterniond ref_r_rot(right_ori[3], right_ori[0], right_ori[1], right_ori[2]);
            cmd->ctrl_chain.push_back("right_arm");
            cmd->ctrl_pose.push_back(eigenToPoseStamped(ref_r_pos, ref_r_rot));
            rclcpp::Duration r_duration = now - last_rarm_time;
            last_rarm_time = now;
            if (r_duration.nanoseconds() > 150000000.0) {
              RCLCPP_WARN(node_->get_logger(),
                          "\n***********************************ref_pose_rarm: more than 150ms, duration %.3fms _+_+_+_&_&_&_-_-_-_",
                          (double)r_duration.seconds() * 1000.0);
            } 
        }
        if (data.contains("base_chassis")) {
            auto base_chassis = data["base_chassis"];
            std::vector<double> chassis_pos = base_chassis["position"];
            std::vector<double> chassis_ori = base_chassis["orientation"];
            Eigen::Vector3d ref_b_pos(chassis_pos[0], chassis_pos[1], chassis_pos[2]);
            Eigen::Quaterniond ref_b_rot(chassis_ori[3], chassis_ori[0], chassis_ori[1], chassis_ori[2]);
            cmd->ctrl_chain.push_back("base_chassis");
            cmd->ctrl_pose.push_back(eigenToPoseStamped(ref_b_pos, ref_b_rot));
        }
        if (data.contains("trunk")) {
            auto trunk = data["trunk"];
            std::vector<double> trunk_pos = trunk["position"];
            std::vector<double> trunk_ori = trunk["orientation"];
            Eigen::Vector3d ref_t_pos(trunk_pos[0], trunk_pos[1], trunk_pos[2]);
            Eigen::Quaterniond ref_t_rot(trunk_ori[3], trunk_ori[0], trunk_ori[1], trunk_ori[2]);
            cmd->ctrl_chain.push_back("trunk");
            cmd->ctrl_pose.push_back(eigenToPoseStamped(ref_t_pos, ref_t_rot));
        }

        referenceCmdCallback1(cmd);
    }
    catch (nlohmann::json::parse_error& e)
    {
      RCLCPP_ERROR(node_->get_logger(), "cv pose parse failed : %s", e.what());
    }
}

void AstrabotArbitration::handleTrajectoryCommand(
    const std::shared_ptr<astrabot_controller_interface::srv::TrajectoryCommand::Request> request,
    std::shared_ptr<astrabot_controller_interface::srv::TrajectoryCommand::Response> response) {
  if (request->ctrl_chain.size() != request->ctrl_pose.size()) {
    RCLCPP_ERROR(node_->get_logger(), "ctrl_chain and ctrl_pose size not match");
    return;
 }
   
    auto msg = std::make_shared<astrabot_arbitration::msg::RobotCtrlCmd>();
    msg->header = request->header;
    msg->ctrl_name = request->ctrl_name;
    msg->ctrl_priority = request->ctrl_priority;
    msg->ctrl_chain = request->ctrl_chain;

    switch (arbitration_->apply(*msg)) {
    case -1:
        break;
    case WBMPC_FAULT:
        break;
    case WBMPC_LOCK:
        break;
    case WBMPC_ESTOP:
        break;
    case WBMPC_UNLOCK:
        break;
    default:
        pubReferencePose(request);
        break;
    }
    response->success = true;  
   std::cout << "response sucess" << std::endl;
}

void AstrabotArbitration::referenceCmdCallback1(const astrabot_arbitration::msg::RobotCtrlCmd::SharedPtr msg) {
    if (msg->ctrl_chain.size() != msg->ctrl_pose.size()) {
        RCLCPP_ERROR(node_->get_logger(), "ctrl_chain and ctrl_pose size not match");
        return;
    }

    switch (arbitration_->apply(*msg)) {
        case -1:
            break;
        case WBMPC_FAULT:
            break;
        case WBMPC_LOCK:
            break;
        case WBMPC_ESTOP:
            break;
        case WBMPC_UNLOCK:
            break;
        default:
            cur_ctrl_chain_.clear();
            cur_ctrl_pose_.clear();
            for (size_t i = 0; i < msg->ctrl_chain.size(); i++) {
                cur_ctrl_chain_.push_back(msg->ctrl_chain[i]);
                cur_ctrl_pose_.push_back(msg->ctrl_pose[i]);
            }
            pubReferencePose(cur_ctrl_chain_, cur_ctrl_pose_);

            // pubCtrlMode(cur_ctrl_chain_, cur_ctrl_mode_);
            break;
    }
}


void AstrabotArbitration::loadCmdConfig() {
    RCLCPP_INFO(node_->get_logger(), "name: %s, name space: %s",
                    node_->get_name(), node_->get_namespace());
    std::string file_path = ament_index_cpp::get_package_share_directory("astrabot_arbitration") 
                    + "/config/cmd_config.json";
    // std::string file_path = "/home/vdu/4.evt1b/111.wbmpc_v1_ws/src/astrabot_controller/astrabot_arbitration/config/cmd_config.json";
    std::ifstream file(file_path);
    if (!file.is_open()) throw std::runtime_error("Cannot open file: " + file_path);

    nlohmann::json j;
    file >> j;

    std::map<std::string, CtrlConfig> configs;
    for (auto& [mode_name, mode_data] : j.items()) {
        CtrlConfig cfg;
        for (auto& [chain, val] : mode_data["mode"].items()) {
            cfg.mode[chain] = val.get<int>();
        }
        for (auto& [chain, val] : mode_data["config"].items()) {
            cfg.config[chain] = val.get<int>();
        }
        cfg.delay_time = mode_data["delay_time"].get<double>();

        configs[mode_name] = cfg;
    }
    ctrl_config_ = configs;
    std::cout << "loadCmdConfig" << std::endl;
}


void AstrabotArbitration::pubReferencePose(std::vector<std::string> cur_ctrl_chain,
                                        std::vector<geometry_msgs::msg::PoseStamped> cur_ctrl_pose) {
    assert(cur_ctrl_chain.size() == cur_ctrl_pose.size());
    nlohmann::json msg_data;
    for (size_t i = 0; i < cur_ctrl_chain.size(); i++) {
        msg_data[cur_ctrl_chain[i]]["position"] = {
            cur_ctrl_pose[i].pose.position.x, cur_ctrl_pose[i].pose.position.y,
            cur_ctrl_pose[i].pose.position.z};
        msg_data[cur_ctrl_chain[i]]["orientation"] = {
            cur_ctrl_pose[i].pose.orientation.x, cur_ctrl_pose[i].pose.orientation.y,
            cur_ctrl_pose[i].pose.orientation.z, cur_ctrl_pose[i].pose.orientation.w};
    }
    auto msg = std_msgs::msg::String();
    msg.data = msg_data.dump();
    // reference_pub_->publish(msg);
    if (ref_publisher_ && ref_publisher_->trylock()) {
        ref_publisher_->msg_ = msg;
        ref_publisher_->unlockAndPublish();
    }
}

void AstrabotArbitration::pubReferencePose(
    const std::shared_ptr<astrabot_controller_interface::srv::TrajectoryCommand::Request> request) {
    
    while (!trajectory_client_->wait_for_service(std::chrono::seconds(1))) {
        RCLCPP_WARN(node_->get_logger(), "Service unavailable, retry ");
    }

    trajectory_client_->async_send_request(
        request,
        [this](rclcpp::Client<astrabot_controller_interface::srv::TrajectoryCommand>::SharedFuture
                    future) {
            if (future.get()->success == 1) {
            RCLCPP_INFO(node_->get_logger(), " positions sent successfully");
            } else {
            RCLCPP_ERROR(node_->get_logger(), "Failed to send  positions");
            }
        });
}

void AstrabotArbitration::pubCtrlMode(std::vector<std::string> cur_ctrl_chain,
                                    std::vector<int> cur_ctrl_mode) {
    nlohmann::json msg_data;
    for (size_t i = 0; i < cur_ctrl_chain.size(); i++) {
        auto it = std::find(ctrl_list_.begin(), ctrl_list_.end(), cur_ctrl_chain[i]);
        if (it == ctrl_list_.end()) {
            RCLCPP_WARN(node_->get_logger(), "Can not find %s in ctrl_list_",
                        cur_ctrl_chain[i].c_str());
            return;
        }
        msg_data.push_back({{"chain_name", cur_ctrl_chain[i]}, {"mode", cur_ctrl_mode[i]}});
    }
    auto msg = std_msgs::msg::String();
    msg.data = msg_data.dump();
    ctrlmode_pub_->publish(msg);
}


void AstrabotArbitration::updateArbitrationDiagnosticCb(astrabot::DiagnosticStatues& status) {
    int priority = arbitration_->getCurrentPriority();
    std::string priority_name = ctrlPriorityToString(static_cast<CTRL_PRIORITY>(priority));
    status.add_info("current_ctrl_name", priority_name);
    status.add_info("current_priority", std::to_string(priority));
}


}

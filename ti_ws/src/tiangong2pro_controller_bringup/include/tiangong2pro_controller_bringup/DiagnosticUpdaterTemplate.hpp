#pragma once

#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <diagnostic_updater/diagnostic_updater.hpp>
#include <string>

namespace tiangong2pro {

// 用于保存键值对信息
class StatePair {
public:
    std::string key;
    std::string value;

    StatePair(const std::string& key_, const std::string& value_)
        : key(key_), value(value_) {}
};

// 诊断信息类，用于保存诊断信息
// 本类中，通过add_error、add_info、add_warn方法添加诊断信息
// 通过clear_error、clear_info、clear_warn方法清除诊断信息
// 通过set_summary_message方法设置诊断信息消息
// 通过set_summary_level方法设置诊断信息状态
class DiagnosticStatues {
public:


    unsigned char summary_level = diagnostic_updater::DiagnosticStatusWrapper::STALE;
    std::string summary_message = "";

    std::vector<std::string> error_list; // 错误列表
    std::vector<StatePair> info_list; // 信息列表
    std::vector<std::string> warn_list; // 警告列表

    // 添加错误信息
    void add_error(const std::string& error_message) {
        error_list.push_back(error_message);
    }

    // 添加信息
    void add_info(const std::string& key, const std::string& value) {
        info_list.emplace_back(key, value);
    }

    // 添加警告信息
    void add_warn(const std::string& warn_message) {
        warn_list.push_back(warn_message);
    }

    // 清除错误信息
    void clear_error() {
        error_list.clear();
    }

    // 清除信息
    void clear_info() {
        info_list.clear();
    }

    // 清除警告信息
    void clear_warn() {
        warn_list.clear();
    }

    // 设置诊断信息消息
    void set_summary_message(const std::string& message) {
        summary_message = message;
    }

    // 设置诊断信息状态
    void set_summary_level(const unsigned char& level) {
        summary_level = level;
    }

};


// 诊断信息更新器类，用于更新诊断信息
// 本类中，通过start方法启动诊断信息更新
// 通过add_status_update_call方法添加诊断信息更新回调函数
template<class NodePtrT>
class DiagnosticUpdater {

public:


    // 启动诊断信息更新
    // param node_ptr_: 节点指针
    // param hardware_id_: 硬件ID
    // param group_: 当前诊断信息组名，可能值为：Battery、Sensors/IMU、Sensors/Camera、Sensors/Ultrasonic...等
    // param update_period_: 诊断信息更新周期
    // param hardware_version_: 硬件版本
    // param software_version_: 软件版本
    // param ros_version_: ROS版本
    bool start(    
        NodePtrT node_ptr_,         // 节点指针
        std::string hardware_id_,   // 硬件ID
        std::string group_,         // 当前诊断信息组名
        double update_period_=1.0,  // 诊断信息更新周期
        std::string hardware_version_="1.0.0", // 硬件版本
        std::string software_version_="1.0.0", // 软件版本
        std::string ros_version_="humble" // ROS版本
    ){

        node_ptr = node_ptr_;
        hardware_id = hardware_id_;
        group = group_;
        hardware_version = hardware_version_;
        software_version = software_version_;
        ros_version = ros_version_;

        diagnostic_updater::Updater updater(node_ptr_, update_period_);

        updater_ptr = std::make_shared<diagnostic_updater::Updater>(node_ptr_, update_period_);
        updater_ptr->setHardwareID(hardware_id_);

        return true;
    }

    // 添加诊断信息更新回调函数
    // param name: 用于更新诊断信息的回调函数的名称，其值应为当前诊断信息组中的某个设备或模块的对应名称，如：ccu、imu_body、ultrasonic_front、arm_left、arm_right、gripper_left、gripper_right..等。
    // param update_call: 诊断信息更新回调函数
    void add_status_update_call(std::string name, std::function<void(DiagnosticStatues&)> update_call){
        std::string inner_name = std::string("{|") + group + "|" + name + "|}";
        
        update_call_map[inner_name] = update_call;
        updater_ptr->add(inner_name, this, &DiagnosticUpdater::update_call_);
    }

private:

    void update_call_(diagnostic_updater::DiagnosticStatusWrapper& status) {

        status.summary(diagnostic_updater::DiagnosticStatusWrapper::STALE, "");
        status.add("hardware_id", hardware_id);
        status.add("group", group);
        status.add("status_name", status.name);
        status.add("software_version", software_version);
        status.add("hardware_version", hardware_version);
        status.add("ros_version", ros_version);

        if (update_call_map.find(status.name) != update_call_map.end()) {
            if(update_call_map[status.name]){

                DiagnosticStatues diagnostic_status;

                update_call_map[status.name](diagnostic_status);

                for (const auto& error : diagnostic_status.error_list) { 
                    status.add("ERROR", error);
                }

                for (const auto& info : diagnostic_status.info_list) {
                    status.add(info.key, info.value);
                }

                for (const auto& warn : diagnostic_status.warn_list) {
                    status.add("warn", warn);
                }

                if(diagnostic_status.warn_list.empty() && diagnostic_status.error_list.empty()){
                    diagnostic_status.summary_level = diagnostic_updater::DiagnosticStatusWrapper::OK;
                }

                if(! diagnostic_status.warn_list.empty()){
                    diagnostic_status.summary_level = diagnostic_updater::DiagnosticStatusWrapper::WARN;
                }

                if(! diagnostic_status.error_list.empty()){
                    diagnostic_status.summary_level = diagnostic_updater::DiagnosticStatusWrapper::ERROR;
                }

                status.summary(diagnostic_status.summary_level, diagnostic_status.summary_message);
            }
        }
    }

    std::string hardware_id;
    std::string group;
    std::string hardware_version;
    std::string software_version;
    std::string ros_version;

    std::shared_ptr<diagnostic_updater::Updater> updater_ptr;
    NodePtrT node_ptr;

    std::map<std::string, std::function<void(DiagnosticStatues&)> > update_call_map;

    std::function<void(diagnostic_updater::DiagnosticStatusWrapper&)> update_call=nullptr;
};

} // namespace tiangong2pro
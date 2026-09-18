#pragma once

#include <rclcpp/rclcpp.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <thread>
#include <cmath>
#include <mutex>
#include "tiangong2pro_controller_bringup/DiagnosticUpdaterTemplate.hpp"



namespace ocs2 {
namespace mobile_manipulator {

enum JointControlStatus {
    Abnormal = 0,
    Normal = 1
};

class Tiangong2ProMotionMonitor {
public:
    Tiangong2ProMotionMonitor(double log_delay = 1.0);

    JointControlStatus checkJointControlStatus(const std::vector<double>& control_commands, const std::vector<double>& joint_states);

    /* Check joint control status based on tolerance and time 
    */
    JointControlStatus checkJointTolerance(const std::vector<double>& control_commands, const std::vector<double>& joint_states,
                             double threshold_angle = 1.0, double duration = 2.0);

    /* Check joint state is change 
    */
    JointControlStatus checkJointStatesData(const std::vector<double>& joint_states, double duration = 0.5);

    void updateMotionDiagnosticCb(tiangong2pro::DiagnosticStatues& status);
private:
    const rclcpp::Logger LOGGER = rclcpp::get_logger("Tiangong2Pro_Motion_Monitor");
    bool log_enable_ = false;
    double log_delay_ = 1.0;
    std::chrono::steady_clock::time_point log_time_;
    std::chrono::steady_clock::time_point last_joint_tolerance_update_time_;
    std::vector<double> last_joint_positions_ = {}; // Store last positions for each joint
    std::chrono::steady_clock::time_point last_joint_states_update_time_;

    std::mutex status_mutex_;
    JointControlStatus status_tolerance_;
    JointControlStatus status_joint_;
};

}
}

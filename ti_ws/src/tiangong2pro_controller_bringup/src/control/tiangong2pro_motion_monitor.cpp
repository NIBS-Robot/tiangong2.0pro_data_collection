#include "tiangong2pro_controller_bringup/tiangong2pro_motion_monitor.hpp"

namespace ocs2 {
namespace mobile_manipulator {

Tiangong2ProMotionMonitor::Tiangong2ProMotionMonitor(double log_hz) {
    if (log_hz > 0) {
        log_enable_ = true;
        log_delay_ = 1.0 / log_hz;
    }
    log_time_ = std::chrono::steady_clock::now();
}

JointControlStatus Tiangong2ProMotionMonitor::checkJointControlStatus(const std::vector<double>& control_commands, const std::vector<double>& joint_states) {
    auto status_tolerance = checkJointTolerance(control_commands, joint_states);
    auto status_joint = checkJointStatesData(joint_states);
    std::lock_guard<std::mutex> lock(status_mutex_);
    {
        status_tolerance_ = status_tolerance;
        status_joint_ = status_joint;
    }
    if (status_tolerance == JointControlStatus::Abnormal
            || status_joint == JointControlStatus::Abnormal) {
        if (log_enable_) {
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::duration<double>>(now - log_time_).count() > log_delay_) {
                RCLCPP_ERROR(LOGGER, "status_tolerance: %s, status_joint: %s", status_tolerance ? "Normal" : "Abnormal", status_joint ? "Normal" : "Abnormal");
                log_time_ = now;
            }
        }
        return JointControlStatus::Abnormal;
    }
    return JointControlStatus::Normal;
}

JointControlStatus Tiangong2ProMotionMonitor::checkJointTolerance(const std::vector<double>& control_commands, const std::vector<double>& joint_states,
                                        double threshold_angle, double duration) {
    assert(control_commands.size() == joint_states.size());
    for (size_t i = 0; i < joint_states.size(); ++i) {
        double deviation = std::fabs(joint_states[i] - control_commands[i]);
        if (deviation < threshold_angle)
            continue;

        auto now = std::chrono::steady_clock::now();
        double elapsed_time = std::chrono::duration_cast<std::chrono::seconds>(now - last_joint_tolerance_update_time_).count();
        if (elapsed_time >= duration)
            return JointControlStatus::Abnormal;
    }
    last_joint_tolerance_update_time_ = std::chrono::steady_clock::now();
    return JointControlStatus::Normal;
}

JointControlStatus Tiangong2ProMotionMonitor::checkJointStatesData(const std::vector<double>& joint_states, double duration) {
    assert(joint_states.size() > 0);
    if (last_joint_positions_.empty()) {
        last_joint_positions_ = joint_states;
        return JointControlStatus::Normal;
    }
    for (size_t i = 0; i < joint_states.size(); ++i) {
        if (joint_states[i] != last_joint_positions_[i]) {
            last_joint_positions_[i] = joint_states[i];
            continue;
        }

        auto now = std::chrono::steady_clock::now();
        double elapsed_time = std::chrono::duration_cast<std::chrono::seconds>(now - last_joint_states_update_time_).count();
        if (elapsed_time >= duration)
            return JointControlStatus::Abnormal;
    }
    last_joint_states_update_time_ = std::chrono::steady_clock::now();
    return JointControlStatus::Normal;
}

void Tiangong2ProMotionMonitor::updateMotionDiagnosticCb(tiangong2pro::DiagnosticStatues& status) {
    std::lock_guard<std::mutex> lock(status_mutex_);
    if (status_tolerance_ == JointControlStatus::Abnormal) {
        status.add_warn("status_tolerance: Abnormal");
    } else {
        status.add_info("status_tolerance: Normal", "ok");
    }
    if (status_joint_ == JointControlStatus::Abnormal) {
        status.add_warn("status_joint: Abnormal");
    } else {
        status.add_info("status_joint: Normal", "ok");
    }
}

}
}

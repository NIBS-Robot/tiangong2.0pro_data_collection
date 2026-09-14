#pragma once

#include <assert.h>

#include <iostream>
#include <map>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <stack>

// #include "astrabot_chassis_controller/types.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "lifecycle_msgs/msg/state.hpp"

#include "astrabot_arbitration/msg/robot_ctrl_cmd.hpp"



namespace astrabot_arbitration {


typedef enum {
  WBMPC_FAULT = 1,
  WBMPC_LOCK = 2,
  WBMPC_ESTOP = 3,
  WBMPC_UNLOCK = 4,
  WBMPC_HUMAN_INTERVENTION = 5,
  WBMPC_REMOTE_CTRL = 6,
  WBMPC_AUTOMATED_CTRL = 7,
  WBMPC_POLICY_CTRL = 8,
  WBMPC_SIMULATION_CTRL = 9,
  WBMPC_OTHER_CTRL = 30
} CTRL_PRIORITY;

static std::map<std::string, CTRL_PRIORITY> ctrlPriorityMap_ = {
  {"wbmpc_fault", WBMPC_FAULT},
  {"wbmpc_lock", WBMPC_LOCK},
  {"wbmpc_estop", WBMPC_ESTOP},
  {"wbmpc_unlock", WBMPC_UNLOCK},
  {"wbmpc_human_intervention", WBMPC_HUMAN_INTERVENTION},
  {"wbmpc_remote_ctrl", WBMPC_REMOTE_CTRL},
  {"wbmpc_automated_ctrl", WBMPC_AUTOMATED_CTRL},
  {"wbmpc_policy_ctrl", WBMPC_POLICY_CTRL},
  {"wbmpc_simulation_ctrl", WBMPC_SIMULATION_CTRL},
  {"wbmpc_other_ctrl", WBMPC_OTHER_CTRL}
};
static std::map<CTRL_PRIORITY, std::string> ctrlNameMap_ = {
  {WBMPC_FAULT, "wbmpc_fault"},
  {WBMPC_LOCK, "wbmpc_lock"},
  {WBMPC_ESTOP, "wbmpc_estop"},
  {WBMPC_UNLOCK, "wbmpc_unlock"},
  {WBMPC_HUMAN_INTERVENTION, "wbmpc_human_intervention"},
  {WBMPC_REMOTE_CTRL, "wbmpc_remote_ctrl"},
  {WBMPC_AUTOMATED_CTRL, "wbmpc_automated_ctrl"},
  {WBMPC_POLICY_CTRL, "wbmpc_policy_ctrl"},
  {WBMPC_SIMULATION_CTRL, "wbmpc_simulation_ctrl"},
  {WBMPC_OTHER_CTRL, "wbmpc_other_ctrl"}
};

static CTRL_PRIORITY ctrlNameToPriority(std::string ctrl_name) {
  auto it = ctrlPriorityMap_.find(ctrl_name);
  if (it != ctrlPriorityMap_.end()) {
    return it->second;
  } else {
    return WBMPC_OTHER_CTRL;
  }
}
static std::string ctrlPriorityToString(CTRL_PRIORITY ctrl_priority) {
  auto it = ctrlNameMap_.find(ctrl_priority);
  if (it != ctrlNameMap_.end()) {
    return it->second;
  } else {
    return "wbmpc_other_ctrl";
  }
}


typedef struct {
  std::string ctrl_name;
  int ctrl_priority;
  uint32_t valid;
} TypeARB;


class Arbitration {
  using RobotCtrlCmd = astrabot_arbitration::msg::RobotCtrlCmd;
 public:
  // Arbitration(const std::shared_ptr<rclcpp_lifecycle::LifecycleNode> & node)
  Arbitration(const std::shared_ptr<rclcpp::Node> & node)
      : node_(node) {
    for (int i = 0; i < 20; i++) {
      ownerList[i].valid = 1;
    }
    who_ = newOwner(WBMPC_OTHER_CTRL, ctrlPriorityToString(WBMPC_OTHER_CTRL));
    ownerStack_.push(who_);
    rclcpp::Time timeNow = node_->get_clock()->now();
    lastTime = timeNow.seconds();
    release_cnt = 0;
  }
  ~Arbitration() {}

  void setMsg(RobotCtrlCmd& /* msg */) {
    // msg.twist.linear.x = 0.0;
    // msg.twist.linear.y = 0.0;
    // msg.twist.angular.z = 0.0;
  }

  int apply(RobotCtrlCmd& msg) {
    CTRL_PRIORITY ret_status;
    std::string ctrl_name = msg.ctrl_name;
    rclcpp::Time cur_time = node_->get_clock()->now();
    // std::cout << "ctrl_name: " << ctrl_name << std::endl;
    auto priority = ctrlNameToPriority(ctrl_name);
    if (priority == WBMPC_OTHER_CTRL) {
      if (lastWarnTime_.nanoseconds() == 0 || 
          (cur_time - lastWarnTime_).seconds() >= 0.5) {
            RCLCPP_WARN(node_->get_logger(), "Invalid control name: %s, control priority: %d", ctrl_name.c_str(), priority);
            lastWarnTime_ = cur_time;
      }
    }
    // auto it = ctrlPriorityMap_.find(ctrl_name);

    rclcpp::Time timeNow = node_->get_clock()->now();  // 获取当前时间
    int currentTime = timeNow.seconds();

    if (currentTime - lastTime > 2) {
      if (ownerStack_.size() > 1) {
        owner_ = ownerStack_.top();
        if (owner_->ctrl_priority > WBMPC_UNLOCK) {
          release();
          release_cnt++;
          RCLCPP_INFO(node_->get_logger(), "-----time out release.-----");
        }
      }
    }

    switch (priority) {
      case WBMPC_FAULT:
        if (!ownerStack_.empty() && getCurrentPriority() != WBMPC_FAULT) {
          release();
        }
        who_ = newOwner(priority, ctrl_name);
        ownerStack_.push(who_);
        break;

      case WBMPC_LOCK:
        while (ownerStack_.size() > 1) {
          if (getCurrentPriority() <= WBMPC_LOCK) {
            break;
          }
          release();
        }
        who_ = newOwner(priority, ctrl_name);
        ownerStack_.push(who_);
        setMsg(msg);
        break;

      case WBMPC_ESTOP:
        while (ownerStack_.size() > 1) {
          if (getCurrentPriority() <= WBMPC_UNLOCK) {
            break;
          }
          release();
        }
        who_ = newOwner(priority, ctrl_name);
        ownerStack_.push(who_);
        setMsg(msg);
        break;

      case WBMPC_UNLOCK:
        while (!ownerStack_.empty()) {
          if (getCurrentPriority() == WBMPC_LOCK ||
              getCurrentPriority() == WBMPC_ESTOP) {
            release();
          } else if (getCurrentPriority() == WBMPC_FAULT ||
                     getCurrentPriority() == WBMPC_UNLOCK) {
            break;
          }
          who_ = newOwner(priority, ctrl_name);
          ownerStack_.push(who_);
          setMsg(msg);
        }
        break;

      default:  // WBMPC_HUMAN_INTERVENTION, WBMPC_REMOTE_CTRL, WBMPC_AUTOMATED_CTRL, WBMPC_POLICY_CTRL
        if (!ownerStack_.empty()) {
          if (getCurrentPriority() == WBMPC_UNLOCK) {
            release();
          }
          if (getCurrentPriority() < priority) {
            RCLCPP_INFO(node_->get_logger(), "-----less high priority.-----");
            return -1;
          } else if (getCurrentPriority() == priority) {
            lastTime = currentTime;
          } else {
            RCLCPP_INFO(node_->get_logger(), "-----more high priority.-----");
            who_ = newOwner(priority, ctrl_name);
            ownerStack_.push(who_);
            lastTime = currentTime;
          }
        } else {
          who_ = newOwner(priority, ctrl_name);
          ownerStack_.push(who_);
          lastTime = currentTime;
        }
        break;
    }
    return priority;
  }

  int getCurrentPriority() {
    if (ownerStack_.empty()) {
      return WBMPC_OTHER_CTRL;
    }
    return ownerStack_.top()->ctrl_priority;
  }


 private:
  // std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node_;
  std::shared_ptr<rclcpp::Node> node_;
  // std::map<std::string, int> ctrlPriorityMap_ = {
  //     {"wbmpc_fault", WBMPC_FAULT},
  //     {"wbmpc_lock", WBMPC_LOCK},
  //     {"wbmpc_estop", WBMPC_ESTOP},
  //     {"wbmpc_unlock", WBMPC_UNLOCK},
  //     {"wbmpc_human_intervention", WBMPC_HUMAN_INTERVENTION},
  //     {"wbmpc_remote_ctrl", WBMPC_REMOTE_CTRL},
  //     {"wbmpc_automated_ctrl", WBMPC_AUTOMATED_CTRL},
  //     {"wbmpc_policy_ctrl", WBMPC_POLICY_CTRL}};
  TypeARB ownerList[20];
  std::stack<TypeARB*> ownerStack_;
  TypeARB* who_;
  TypeARB* owner_;
  int lastTime;
  int release_cnt;
  rclcpp::Time lastWarnTime_;  // 上次警告打印的时间

  TypeARB* newOwner(int pri, std::string name) {
    try {
      for (int i = 0; i < 20; i++) {
        if (1 == ownerList[i].valid) {
          ownerList[i].valid = 0;
          ownerList[i].ctrl_priority = pri;
          ownerList[i].ctrl_name = name;
          return ownerList + i;
        }
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR(node_->get_logger(), "%s Exception caught: %s", __func__,
                   e.what());
    }
    return NULL;
  }

  int release() {
    try {
      if (!ownerStack_.empty()) {
        owner_ = ownerStack_.top();
        owner_->valid = 1;
        ownerStack_.pop();
        return 0;
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR(node_->get_logger(), "%s Exception caught: %s", __func__,
                   e.what());
    }
    return -1;
  }
};





}


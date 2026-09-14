#pragma once

#include <ocs2_ros_interfaces/mrt/MRT_ROS_Dummy_Loop.h>
#include "astrabot_controller/ManipulatorModelInfo.h"
#include "astrabot_controller_bringup/astrabot_robot_state.hpp"
#include "astrabot_controller_bringup/astrabot_controller.hpp"


namespace ocs2 {

class AstrabotMrtLoop: public MRT_ROS_Dummy_Loop 
{
 public:
  AstrabotMrtLoop(
    MRT_ROS_Interface& mrt, ocs2::mobile_manipulator::MobileManipulatorInterface& interface,
    std::shared_ptr<ocs2::mobile_manipulator::AstrabotController> controller);

  virtual ~AstrabotMrtLoop() = default;

 protected:
  void modifyObservation(SystemObservation& observation) override;

  public:
    std::shared_ptr<Astrabot_motion::AstrabotRobotState> robot_state_;
    const ocs2::mobile_manipulator::MobileManipulatorInterface& interface_;
    std::shared_ptr<ocs2::mobile_manipulator::AstrabotController> controller_;
};

}

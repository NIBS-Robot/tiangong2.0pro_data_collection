#pragma once

#include <ocs2_ros_interfaces/mrt/MRT_ROS_Dummy_Loop.h>
#include "tiangong2pro_controller/ManipulatorModelInfo.h"
#include "tiangong2pro_controller_bringup/tiangong2pro_robot_state.hpp"
#include "tiangong2pro_controller_bringup/tiangong2pro_controller.hpp"


namespace ocs2 {

class Tiangong2ProMrtLoop: public MRT_ROS_Dummy_Loop 
{
 public:
  Tiangong2ProMrtLoop(
    MRT_ROS_Interface& mrt, ocs2::mobile_manipulator::MobileManipulatorInterface& interface,
    std::shared_ptr<ocs2::mobile_manipulator::Tiangong2ProController> controller);

  virtual ~Tiangong2ProMrtLoop() = default;

 protected:
  void modifyObservation(SystemObservation& observation) override;

  public:
    std::shared_ptr<Tiangong2Pro_motion::Tiangong2ProRobotState> robot_state_;
    const ocs2::mobile_manipulator::MobileManipulatorInterface& interface_;
    std::shared_ptr<ocs2::mobile_manipulator::Tiangong2ProController> controller_;
};

}

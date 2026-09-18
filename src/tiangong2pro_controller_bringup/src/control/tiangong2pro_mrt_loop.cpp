#include "tiangong2pro_controller_bringup/tiangong2pro_mrt_loop.hpp"



namespace ocs2 {



Tiangong2ProMrtLoop::Tiangong2ProMrtLoop(
  MRT_ROS_Interface& mrt, ocs2::mobile_manipulator::MobileManipulatorInterface& interface,
  std::shared_ptr<ocs2::mobile_manipulator::Tiangong2ProController> controller)
  : MRT_ROS_Dummy_Loop(mrt, 
      interface.mpcSettings().mrtDesiredFrequency_, 
      interface.mpcSettings().mpcDesiredFrequency_),
    interface_(interface),
    controller_(controller)
{
}


void Tiangong2ProMrtLoop::modifyObservation(SystemObservation& observation)
{
  switch (interface_.getManipulatorModelInfo().manipulatorModelType)
  {
    case ocs2::mobile_manipulator::ManipulatorModelType::DefaultManipulator:
    {
      if (!controller_->isReferenceValid() && robot_state_->hasReceivedJointState()) {
      // if (!controller_->isReferenceValid()) {
        observation.state.tail(interface_.getManipulatorModelInfo().armDim) = robot_state_->getRealRobotArmState();
      }
    }
    break;
    case ocs2::mobile_manipulator::ManipulatorModelType::FloatingArmManipulator:
    {
    }
    break;
    case ocs2::mobile_manipulator::ManipulatorModelType::FullyActuatedFloatingArmManipulator:
    {
    }
    break;
    case ocs2::mobile_manipulator::ManipulatorModelType::WheelBasedMobileManipulator:
    {
    }
    break;
    case ocs2::mobile_manipulator::ManipulatorModelType::OmniWheelBasedMobileManipulator:
    {
      if (robot_state_->hasReceivedChassisState()) {
        observation.state.head(3) = robot_state_->getRealRobotChassisState();
      }
      // observation.state.head(6)[3] = 0.0;
      // observation.state.head(6)[4] = 0.0;
      // observation.state.head(6)[5] = 0.0;

    }
    break;
    default:
      throw std::invalid_argument("Invalid manipulator model type provided.");
      break;
  }
}


} // namespace ocs2


#pragma once

// OCS2
#include <ocs2_core/Types.h>
#include <ocs2_core/initialization/Initializer.h>
#include <ocs2_ddp/DDP_Settings.h>
#include <ocs2_mpc/MPC_Settings.h>
#include <ocs2_oc/rollout/TimeTriggeredRollout.h>
#include <ocs2_oc/synchronized_module/ReferenceManager.h>
#include <ocs2_robotic_tools/common/RobotInterface.h>

#include <tiangong2pro_controller/FactoryFunctions.h>
#include <ocs2_pinocchio_interface/PinocchioInterface.h>
#include "tiangong2pro_controller/ExtendedReferenceManager.h"
#include "tiangong2pro_controller/reference_manager/SwitchedModelReferenceManager.h"
#include "tiangong2pro_controller/common/ModelSettings.h"

#include <ocs2_slp/SlpSettings.h>
#include <ocs2_sqp/SqpSettings.h>

namespace ocs2 {
namespace mobile_manipulator {

/**
 * Mobile Manipulator Robot Interface class
 */
class MobileManipulatorInterface final : public RobotInterface {
 public:
  /**
   * Constructor
   *
   * @note Creates directory for generated library into if it does not exist.
   * @throw Invalid argument error if input task file or urdf file does not exist.
   *
   * @param [in] taskFile: The absolute path to the configuration file for the MPC.
   * @param [in] libraryFolder: The absolute path to the directory to generate CppAD library into.
   * @param [in] urdfFile: The absolute path to the URDF file for the robot.
   */
  MobileManipulatorInterface(const std::string& taskFile, const std::string& libraryFolder, const std::string& referenceFile, const std::string& urdfFile);

  const vector_t& getInitialState() { return initialState_; }

  ddp::Settings& ddpSettings() { return ddpSettings_; }

  mpc::Settings& mpcSettings() { return mpcSettings_; }

  slp::Settings& slpSettings() { return slpSettings_; }

  sqp::Settings& sqpSettings() { return sqpSettings_; }

  const OptimalControlProblem& getOptimalControlProblem() const override { return problem_; }

  std::shared_ptr<SwitchedModelReferenceManager> getSwitchedModelReferenceManagerPtr() const { return referenceManagerPtr_; }

  std::shared_ptr<ReferenceManagerInterface> getReferenceManagerPtr() const override { return referenceManagerPtr_; }

  //state ExtendedReferenceManager class
  std::shared_ptr<ExtendedReferenceManager> getExtendedReferenceManagerPtr() const { return extendedReferenceManagerPtr_; }

  const Initializer& getInitializer() const override { return *initializerPtr_; }

  const RolloutBase& getRollout() const { return *rolloutPtr_; }

  const PinocchioInterface& getPinocchioInterface() const { return *pinocchioInterfacePtr_; }

  const ManipulatorModelInfo& getManipulatorModelInfo() const { return manipulatorModelInfo_; }

 private:
  std::unique_ptr<StateInputCost> getQuadraticInputCost(const std::string& taskFile);
  // std::shared_ptr<TaskSchedule> loadTaskSchedule(const std::string& file, bool verbose) const;
  std::shared_ptr<ControlStrategy> loadControlStrategy(const std::string& file, bool verbose) const;
  std::unique_ptr<StateCost> getEndEffectorConstraint(const PinocchioInterface& pinocchioInterface, const std::string& taskFile,
                                                      const std::string& prefix, bool useCaching, const std::string& libraryFolder,
                                                      bool recompileLibraries,const ControlMode controlMode = ControlMode::QuickFollow);
  std::unique_ptr<StateCost> getTrunkEndEffectorConstraint(const PinocchioInterface& pinocchioInterface, const std::string& taskFile,
                                                      const std::string& prefix, bool useCaching, const std::string& libraryFolder,
                                                      bool recompileLibraries,const ControlMode controlMode = ControlMode::QuickFollow);
  std::unique_ptr<StateCost> getChassisConstraint(const PinocchioInterface& pinocchioInterface, const std::string& taskFile,
                                                      const std::string& prefix, bool usePreComputation, const std::string& libraryFolder,
                                                      bool recompileLibraries);
  std::unique_ptr<StateCost> getSelfCollisionConstraint(const PinocchioInterface& pinocchioInterface, const std::string& taskFile,
                                                        const std::string& urdfFile, const std::string& prefix, bool useCaching,
                                                        const std::string& libraryFolder, bool recompileLibraries);
  std::unique_ptr<StateInputCost> getJointLimitSoftConstraint(const PinocchioInterface& pinocchioInterface, const std::string& taskFile);
  std::unique_ptr<StateCost> getZmpConstraint(const PinocchioInterface& pinocchioInterface,const std::string& taskFile, 
                                                    const std::string& prefix,bool usePreComputation,const std::string& libraryFolder,
                                                    bool recompileLibraries); 
  std::unique_ptr<StateCost> getZmpBoxConstraint(const PinocchioInterface& pinocchioInterface,const std::string& taskFile, 
                                                    const std::string& prefix,bool usePreComputation,const std::string& libraryFolder,
                                                    bool recompileLibraries); 
  std::unique_ptr<StateCost> getUpperBodyConstraint(const PinocchioInterface& pinocchioInterface,const std::string& taskFile, 
                                                    const std::string& prefix,bool usePreComputation,const std::string& libraryFolder,
                                                    bool recompileLibraries); 
  std::unique_ptr<StateCost> getUpperBodyBoxConstraint(const PinocchioInterface& pinocchioInterface,const std::string& taskFile, 
                                                    const std::string& prefix,bool usePreComputation,const std::string& libraryFolder,
                                                    bool recompileLibraries); 
  std::unique_ptr<StateCost> getTrunkFrameBoxConstraint(const PinocchioInterface& pinocchioInterface,const std::string& taskFile, 
                                                    const std::string& prefix,bool usePreComputation,const std::string& libraryFolder,
                                                    bool recompileLibraries); 

  ModelSettings modelSettings_;
  ddp::Settings ddpSettings_;
  mpc::Settings mpcSettings_;
  slp::Settings slpSettings_;
  sqp::Settings sqpSettings_;

  OptimalControlProblem problem_;
  // std::shared_ptr<ReferenceManager> referenceManagerPtr_;
  std::shared_ptr<SwitchedModelReferenceManager> referenceManagerPtr_;

  //state ExtendedReferenceManager class
  std::shared_ptr<ExtendedReferenceManager> extendedReferenceManagerPtr_;

  std::unique_ptr<RolloutBase> rolloutPtr_;
  std::unique_ptr<Initializer> initializerPtr_;

  std::unique_ptr<PinocchioInterface> pinocchioInterfacePtr_;
  ManipulatorModelInfo manipulatorModelInfo_;

  vector_t initialState_;
};

}  // namespace mobile_manipulator
}  // namespace ocs2

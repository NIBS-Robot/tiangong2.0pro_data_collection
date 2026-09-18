
#include <string>
#include <pinocchio/fwd.hpp>  // forward declarations must be included first.
#include <pinocchio/multibody/joint/joint-composite.hpp>
#include <pinocchio/multibody/model.hpp>
#include "tiangong2pro_controller/MobileManipulatorInterface.h"

#include <ocs2_core/initialization/DefaultInitializer.h>
#include <ocs2_core/misc/LoadData.h>
#include <ocs2_core/misc/LoadStdVectorOfPair.h>
#include <ocs2_core/penalties/Penalties.h>
#include <ocs2_core/soft_constraint/StateInputSoftBoxConstraint.h>
#include <ocs2_core/soft_constraint/StateSoftConstraint.h>
#include <ocs2_oc/synchronized_module/ReferenceManager.h>
#include <ocs2_pinocchio_interface/PinocchioEndEffectorKinematics.h>
#include <ocs2_pinocchio_interface/PinocchioEndEffectorKinematicsCppAd.h>
#include <ocs2_pinocchio_interface/urdf.h>
#include <ocs2_self_collision/SelfCollisionConstraint.h>
#include <ocs2_self_collision/SelfCollisionConstraintCppAd.h>

#include "tiangong2pro_controller/soft_constraint/StateSoftBoxConstraint.h"
#include "tiangong2pro_controller/soft_constraint/StateSoftLimitConstraint.h"
#include "tiangong2pro_controller/ManipulatorModelInfo.h"
#include "tiangong2pro_controller/MobileManipulatorPreComputation.h"
#include "tiangong2pro_controller/constraint/robot_constraint/dual_arm/EndEffectorConstraint.h"
#include "tiangong2pro_controller/constraint/robot_constraint/dual_arm/TrunkEndEffectorConstraint.h"
#include "tiangong2pro_controller/constraint/MobileManipulatorSelfCollisionConstraint.h"
#include "tiangong2pro_controller/constraint/robot_constraint/trunk/ZmpConstraint.h"
#include "tiangong2pro_controller/constraint/robot_constraint/trunk/ZmpConstraint2.h"
#include "tiangong2pro_controller/constraint/robot_constraint/trunk/ZmpBoxConstraint2.h"
#include "tiangong2pro_controller/constraint/robot_constraint/trunk/UpperBodyConstraint.h"
#include "tiangong2pro_controller/constraint/robot_constraint/trunk/UpperBodyBoxConstraint.h"
#include "tiangong2pro_controller/constraint/robot_constraint/trunk/TrunkFrameBoxConstraint.h"
#include <tiangong2pro_controller/constraint/robot_constraint/chassis/ChassisPoseConstraint.h>
#include "tiangong2pro_controller/cost/QuadraticInputCost.h"
#include "tiangong2pro_controller/dynamics/DefaultManipulatorDynamics.h"
#include "tiangong2pro_controller/dynamics/FloatingArmManipulatorDynamics.h"
#include "tiangong2pro_controller/dynamics/FullyActuatedFloatingArmManipulatorDynamics.h"
#include "tiangong2pro_controller/dynamics/WheelBasedMobileManipulatorDynamics.h"
#include "tiangong2pro_controller/dynamics/OmniWheelBasedMobileManipulatorDynamics.h"

// Boost
#include <boost/filesystem/operations.hpp>
#include <boost/filesystem/path.hpp>

namespace ocs2 {
namespace mobile_manipulator {


MobileManipulatorInterface::MobileManipulatorInterface(const std::string& taskFile, 
                                                       const std::string& libraryFolder,
                                                       const std::string& referenceFile,
                                                       const std::string& urdfFile)
{
  boost::filesystem::path taskFilePath(taskFile);
  if (!boost::filesystem::exists(taskFilePath))
  {
    throw std::invalid_argument("[MobileManipulatorInterface] Task file not found: " + taskFilePath.string());
  }
  boost::filesystem::path urdfFilePath(urdfFile);
  if (!boost::filesystem::exists(urdfFilePath))
  {
    throw std::invalid_argument("[MobileManipulatorInterface] URDF file not found: " + urdfFilePath.string());
  }
  boost::filesystem::path libraryFolderPath(libraryFolder);
  boost::filesystem::create_directories(libraryFolderPath);

  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);
  ManipulatorModelType modelType = mobile_manipulator::loadManipulatorType(taskFile, "model_information.manipulatorModelType");
  std::vector<std::string> removeJointNames;
  loadData::loadStdVector<std::string>(taskFile, "model_information.removeJoints", removeJointNames, false);
  bool enableTrunk = false;
  loadData::loadPtreeValue(pt, enableTrunk, "model_information.enableTrunk", false);
  if (!enableTrunk) {
    std::vector<std::string> trunkJointNames;
    loadData::loadStdVector<std::string>(taskFile, "model_information.trunkJoints", trunkJointNames, false);
    removeJointNames.insert(removeJointNames.end(), trunkJointNames.begin(), trunkJointNames.end());
  }
  std::string baseFrame;
  std::vector<std::string> eeFrame;
  loadData::loadPtreeValue<std::string>(pt, baseFrame, "model_information.baseFrame", false);
  loadData::loadStdVector(taskFile, "model_information.eeFrame", eeFrame, false);

  // create pinocchio interface
  pinocchioInterfacePtr_.reset(new PinocchioInterface(createPinocchioInterface(urdfFile, modelType, removeJointNames)));

  // ManipulatorModelInfo
  manipulatorModelInfo_ = mobile_manipulator::createManipulatorModelInfo(*pinocchioInterfacePtr_, modelType, enableTrunk, baseFrame, eeFrame);

  bool usePreComputation = true;
  bool recompileLibraries = true;
  bool zmp_activate = false;
  loadData::loadPtreeValue(pt, usePreComputation, "model_settings.usePreComputation", false);
  loadData::loadPtreeValue(pt, recompileLibraries, "model_settings.recompileLibraries", false);
  loadData::loadPtreeValue(pt, zmp_activate, "zmp_constant.activate", false);

  // Default initial state
  initialState_.setZero(manipulatorModelInfo_.stateDim);
  const int baseStateDim = manipulatorModelInfo_.stateDim - manipulatorModelInfo_.armDim;
  const int armStateDim = manipulatorModelInfo_.armDim;

  // arm base DOFs initial state
  if (baseStateDim > 0)
  {
    vector_t initialBaseState = vector_t::Zero(baseStateDim);
    loadData::loadEigenMatrix(taskFile, "initialState.base." + modelTypeEnumToString(modelType), initialBaseState);
    initialState_.head(baseStateDim) = initialBaseState;
  }

  // arm joints DOFs velocity limits
  vector_t initialArmState = vector_t::Zero(armStateDim);
  loadData::loadEigenMatrix(taskFile, "initialState.arm", initialArmState);
  initialState_.tail(armStateDim) = initialArmState;

  bool verbose = true;
  // DDP-MPC settings
  modelSettings_ = loadModelSettings(taskFile, "model_settings", verbose);
  ddpSettings_ = ddp::loadSettings(taskFile, "ddp", false);
  mpcSettings_ = mpc::loadSettings(taskFile, "mpc", false);

  slpSettings_ = slp::loadSettings(taskFile, "slp", false);
  sqpSettings_ = sqp::loadSettings(taskFile, "sqp", false);

  // // Reference Manager
  // referenceManagerPtr_.reset(new ReferenceManager);
  // Mode schedule manager
  referenceManagerPtr_ = std::make_shared<SwitchedModelReferenceManager>(
      // loadTaskSchedule(referenceFile, verbose));
      loadControlStrategy(referenceFile, verbose));


  // Extended Reference Manager
  extendedReferenceManagerPtr_.reset(new ExtendedReferenceManager);

  /*
   * Optimal control problem
   */
  // Cost
  problem_.costPtr->add("inputCost", getQuadraticInputCost(taskFile));

  // Constraints
  // joint limits constraint
  problem_.softConstraintPtr->add("jointLimits", getJointLimitSoftConstraint(*pinocchioInterfacePtr_, taskFile));
  // end-effector state constraint
  // problem_.stateSoftConstraintPtr->add("endEffector", getEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "endEffector",
  //                                                                              usePreComputation, libraryFolder, recompileLibraries));
  // problem_.finalSoftConstraintPtr->add("finalEndEffector", getEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "finalEndEffector",
  //                                                                                   usePreComputation, libraryFolder, recompileLibraries));
  problem_.stateSoftConstraintPtr->add("rightEESoftConstraint", getEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "endEffector.rightEndEffector",
                                                                                usePreComputation, libraryFolder, recompileLibraries));
  problem_.stateSoftConstraintPtr->add("leftEESoftConstraint", getEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "endEffector.leftEndEffector",
                                                                                usePreComputation, libraryFolder, recompileLibraries));
  problem_.finalSoftConstraintPtr->add("rightFinalEndEffector", getEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "finalEndEffector.rightEndEffector",
                                                                                usePreComputation, libraryFolder, recompileLibraries));
  problem_.finalSoftConstraintPtr->add("leftFinalEndEffector", getEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "finalEndEffector.leftEndEffector",
                                                                                usePreComputation, libraryFolder, recompileLibraries));
  problem_.stateSoftConstraintPtr->add("rightEESoftConstraintSlowFollow", getEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "endEffector.rightEndEffector",
                                                                                usePreComputation, libraryFolder, recompileLibraries,ControlMode::SlowFollow));
  problem_.stateSoftConstraintPtr->add("leftEESoftConstraintSlowFollow", getEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "endEffector.leftEndEffector",
                                                                                usePreComputation, libraryFolder, recompileLibraries,ControlMode::SlowFollow));
  problem_.finalSoftConstraintPtr->add("rightFinalEndEffectorSlowFollow", getEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "finalEndEffector.rightEndEffector",
                                                                                usePreComputation, libraryFolder, recompileLibraries,ControlMode::SlowFollow));
  problem_.finalSoftConstraintPtr->add("leftFinalEndEffectorSlowFollow", getEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "finalEndEffector.leftEndEffector",
                                                                                usePreComputation, libraryFolder, recompileLibraries,ControlMode::SlowFollow));
for (const auto& ee : eeFrame) {
    if (ee == "base_link" && manipulatorModelInfo_.chassisDim > 0) {
      problem_.stateSoftConstraintPtr->add("chassisEESoftConstraint", getChassisConstraint(*pinocchioInterfacePtr_, taskFile, "endEffector.chassisEffector",
                                                                                    usePreComputation, libraryFolder, recompileLibraries));
      problem_.finalSoftConstraintPtr->add("chassisFinalEndEffector", getChassisConstraint(*pinocchioInterfacePtr_, taskFile, "finalEndEffector.chassisEffector",
                                                                                    usePreComputation, libraryFolder, recompileLibraries));
      continue;
    }
    if (ee == "trunk_4_link" && manipulatorModelInfo_.trunkDim > 0) {
      problem_.stateSoftConstraintPtr->add("trunkEESoftConstraint", getTrunkEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "endEffector.trunkEffector",
                                                                                    usePreComputation, libraryFolder, recompileLibraries));
      problem_.finalSoftConstraintPtr->add("trunkFinalEndEffector", getTrunkEndEffectorConstraint(*pinocchioInterfacePtr_, taskFile, "finalEndEffector.trunkEffector",
                                                                                    usePreComputation, libraryFolder, recompileLibraries));
      continue;
    }
  }

  // self-collision avoidance constraint
  bool activateSelfCollision = true;
  loadData::loadPtreeValue(pt, activateSelfCollision, "selfCollision.activate", false);
  if (activateSelfCollision)
  {
    problem_.stateSoftConstraintPtr->add(
        "selfCollision", getSelfCollisionConstraint(*pinocchioInterfacePtr_, taskFile, urdfFile, "selfCollision", usePreComputation,
                                                    libraryFolder, recompileLibraries));
  }
  if (zmp_activate == true)
  {
    // problem_.stateSoftConstraintPtr->add("zmp", getZmpConstraint(*pinocchioInterfacePtr_, taskFile, "zmp", usePreComputation,
    //                                                                  libraryFolder, recompileLibraries));
    // problem_.finalSoftConstraintPtr->add("zmp1", getZmpConstraint(*pinocchioInterfacePtr_, taskFile, "zmp", usePreComputation,
    //                                                                  libraryFolder, recompileLibraries));

    problem_.stateSoftConstraintPtr->add("zmpBox", getZmpBoxConstraint(*pinocchioInterfacePtr_, taskFile, "zmpbox", usePreComputation,
                                                                     libraryFolder, recompileLibraries));

    // 捡东西/trunk point临时取消
    // problem_.stateSoftConstraintPtr->add("upperbody", getUpperBodyConstraint(*pinocchioInterfacePtr_, taskFile, "upperbody", usePreComputation,
    //                                                                  libraryFolder, recompileLibraries));
    // problem_.finalSoftConstraintPtr->add("upperbody1", getUpperBodyConstraint(*pinocchioInterfacePtr_, taskFile, "upperbody", usePreComputation,
    //                                                                  libraryFolder, recompileLibraries));

    problem_.stateSoftConstraintPtr->add("upperbodyBox", getUpperBodyBoxConstraint(*pinocchioInterfacePtr_, taskFile, "upperbodybox", usePreComputation,
                                                                     libraryFolder, recompileLibraries));

    problem_.stateSoftConstraintPtr->add("trunkframeBox", getTrunkFrameBoxConstraint(*pinocchioInterfacePtr_, taskFile, "upperbodybox", usePreComputation,
                                                                     libraryFolder, recompileLibraries));
  }

  // Dynamics
  switch (manipulatorModelInfo_.manipulatorModelType)
  {
    case ManipulatorModelType::DefaultManipulator:
    {
      problem_.dynamicsPtr.reset(new DefaultManipulatorDynamics(manipulatorModelInfo_, "dynamics", libraryFolder, recompileLibraries, false));
      break;
    }
    case ManipulatorModelType::FloatingArmManipulator:
    {
      problem_.dynamicsPtr.reset(new FloatingArmManipulatorDynamics(manipulatorModelInfo_, "dynamics", libraryFolder, recompileLibraries, false));
      break;
    }
    case ManipulatorModelType::FullyActuatedFloatingArmManipulator:
    {
      problem_.dynamicsPtr.reset(new FullyActuatedFloatingArmManipulatorDynamics(manipulatorModelInfo_, "dynamics", libraryFolder, recompileLibraries, false));
      break;
    }
    case ManipulatorModelType::WheelBasedMobileManipulator:
    {
      problem_.dynamicsPtr.reset(new WheelBasedMobileManipulatorDynamics(manipulatorModelInfo_, "dynamics", libraryFolder, recompileLibraries, false));
      break;
    }
    case ManipulatorModelType::OmniWheelBasedMobileManipulator:
    {
      problem_.dynamicsPtr.reset(new OmniWheelBasedMobileManipulatorDynamics(manipulatorModelInfo_, "dynamics", libraryFolder, recompileLibraries, false));
      break;
    }
    default:
      throw std::invalid_argument("Invalid manipulator model type provided.");
  }

  /*
   * Pre-computation
   */
  if (usePreComputation)
  {
    problem_.preComputationPtr.reset(new MobileManipulatorPreComputation(*pinocchioInterfacePtr_, manipulatorModelInfo_));
  }

  // Rollout
  const auto rolloutSettings = rollout::loadSettings(taskFile, "rollout", false);
  rolloutPtr_.reset(new TimeTriggeredRollout(*problem_.dynamicsPtr, rolloutSettings));

  // Initialization
  initializerPtr_.reset(new DefaultInitializer(manipulatorModelInfo_.inputDim));
}


std::unique_ptr<StateInputCost> MobileManipulatorInterface::getQuadraticInputCost(const std::string& taskFile) {
  matrix_t R = matrix_t::Zero(manipulatorModelInfo_.inputDim, manipulatorModelInfo_.inputDim);
  const int baseInputDim = manipulatorModelInfo_.inputDim - manipulatorModelInfo_.armDim;
  const int armStateDim = manipulatorModelInfo_.armDim;

  // arm base DOFs input costs
  if (baseInputDim > 0)
  {
    matrix_t R_base = matrix_t::Zero(baseInputDim, baseInputDim);
    loadData::loadEigenMatrix(taskFile, "inputCost.R.base." + modelTypeEnumToString(manipulatorModelInfo_.manipulatorModelType), R_base);
    R.topLeftCorner(baseInputDim, baseInputDim) = R_base;
  }

  // arm joints DOFs input costs
  matrix_t R_arm = matrix_t::Zero(armStateDim, armStateDim);
  loadData::loadEigenMatrix(taskFile, "inputCost.R.arm", R_arm);
  R.bottomRightCorner(armStateDim, armStateDim) = R_arm;

  return std::make_unique<QuadraticInputCost>(std::move(R), manipulatorModelInfo_.stateDim);
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::shared_ptr<ControlStrategy> MobileManipulatorInterface::loadControlStrategy(
    const std::string& file,
    bool verbose) const {
  std::vector<std::string> chain_lists;
  loadData::loadStdVector<std::string>(file, "model_information.chain_lists", chain_lists, false);
  std::vector<ChainControlMode> chain_modes;
  for (const auto& chain_list : chain_lists) {
    const auto control_mode = loadChainControlMode(file, "model_information." + checkChainNumber(chain_list), false);
    for (const auto& mode : control_mode) {
      chain_modes.push_back(mode);
      std::cout << "Loaded control mode for chain " << chain_list << ": " << controlModeEnumToString(mode.control_mode) << std::endl;
    }
  }
  return std::make_shared<ControlStrategy>(chain_lists, chain_modes,*pinocchioInterfacePtr_);
}


std::unique_ptr<StateCost> MobileManipulatorInterface::getEndEffectorConstraint(const PinocchioInterface& pinocchioInterface,
                                                                                const std::string& taskFile, const std::string& prefix,
                                                                                bool usePreComputation, const std::string& libraryFolder,
                                                                                bool recompileLibraries,
                                                                                const ControlMode controlMode)
{
  scalar_t muPosition = 1.0;
  scalar_t muOrientation = 1.0;
  std::string name;
  int endEffectorBufferIndex;
  
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);
  loadData::loadPtreeValue(pt, muPosition, prefix + ".muPosition", false);
  loadData::loadPtreeValue(pt, muOrientation, prefix + ".muOrientation", false);
  loadData::loadPtreeValue(pt, name, prefix + ".frameName", false);
  loadData::loadPtreeValue(pt, endEffectorBufferIndex, prefix + ".bufferIndex", false);
  if(controlMode == ControlMode::SlowFollow) {
    loadData::loadPtreeValue(pt, muPosition, prefix + ".slowMuPosition", false);
    loadData::loadPtreeValue(pt, muOrientation, prefix + ".slowMuOrientation", false);
  }
  if (referenceManagerPtr_ == nullptr)
  {
    throw std::runtime_error("[getEndEffectorConstraint] referenceManagerPtr_ should be set first!");
  }

  std::unique_ptr<StateConstraint> constraint;
  if (usePreComputation) {
    MobileManipulatorPinocchioMapping pinocchioMapping(manipulatorModelInfo_);
    std::unique_ptr<PinocchioEndEffectorKinematics> eeKinematics;
    eeKinematics.reset(new PinocchioEndEffectorKinematics(pinocchioInterface, pinocchioMapping, {name}));
    constraint.reset(new EndEffectorConstraint(*eeKinematics, *referenceManagerPtr_, endEffectorBufferIndex, controlMode, manipulatorModelInfo_.baseFrame));

    extendedReferenceManagerPtr_->addEEKinematics(std::move(eeKinematics));
  } else {
    MobileManipulatorPinocchioMappingCppAd pinocchioMappingCppAd(manipulatorModelInfo_);
    std::unique_ptr<PinocchioEndEffectorKinematicsCppAd> eeKinematics;
    eeKinematics.reset(new PinocchioEndEffectorKinematicsCppAd(pinocchioInterface, pinocchioMappingCppAd, {name},
                                                     manipulatorModelInfo_.stateDim, manipulatorModelInfo_.inputDim,
                                                     name, libraryFolder, recompileLibraries, false));
    constraint.reset(new EndEffectorConstraint(*eeKinematics, *referenceManagerPtr_, endEffectorBufferIndex, controlMode, manipulatorModelInfo_.baseFrame));
  }

  std::vector<std::unique_ptr<PenaltyBase>> penaltyArray(6);
  std::generate_n(penaltyArray.begin(), 3, [&] { return std::make_unique<QuadraticPenalty>(muPosition); });
  std::generate_n(penaltyArray.begin() + 3, 3, [&] { return std::make_unique<QuadraticPenalty>(muOrientation); });

  return std::make_unique<StateSoftConstraint>(std::move(constraint), std::move(penaltyArray));
}


std::unique_ptr<StateCost> MobileManipulatorInterface::getTrunkEndEffectorConstraint(const PinocchioInterface& pinocchioInterface,
                                                                                const std::string& taskFile, const std::string& prefix,
                                                                                bool usePreComputation, const std::string& libraryFolder,
                                                                                bool recompileLibraries,
                                                                                const ControlMode controlMode)
{
  scalar_t muPosition = 1.0;
  scalar_t muOrientation = 1.0;
  std::string name;
  int endEffectorBufferIndex;
  
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);
  loadData::loadPtreeValue(pt, muPosition, prefix + ".muPosition", false);
  loadData::loadPtreeValue(pt, muOrientation, prefix + ".muOrientation", false);
  loadData::loadPtreeValue(pt, name, prefix + ".frameName", false);
  loadData::loadPtreeValue(pt, endEffectorBufferIndex, prefix + ".bufferIndex", false);
  if(controlMode == ControlMode::SlowFollow) {
    loadData::loadPtreeValue(pt, muPosition, prefix + ".slowMuPosition", false);
    loadData::loadPtreeValue(pt, muOrientation, prefix + ".slowMuOrientation", false);
  }
  if (referenceManagerPtr_ == nullptr)
  {
    throw std::runtime_error("[getTrunkEndEffectorConstraint] referenceManagerPtr_ should be set first!");
  }

  std::unique_ptr<StateConstraint> constraint;
  if (usePreComputation) {
    MobileManipulatorPinocchioMapping pinocchioMapping(manipulatorModelInfo_);
    std::unique_ptr<PinocchioEndEffectorKinematics> eeKinematics;
    eeKinematics.reset(new PinocchioEndEffectorKinematics(pinocchioInterface, pinocchioMapping, {name}));
    constraint.reset(new TrunkEndEffectorConstraint(*eeKinematics, *referenceManagerPtr_, endEffectorBufferIndex, controlMode, manipulatorModelInfo_.baseFrame));

    extendedReferenceManagerPtr_->addEEKinematics(std::move(eeKinematics));
  } else {
    MobileManipulatorPinocchioMappingCppAd pinocchioMappingCppAd(manipulatorModelInfo_);
    std::unique_ptr<PinocchioEndEffectorKinematicsCppAd> eeKinematics;
    eeKinematics.reset(new PinocchioEndEffectorKinematicsCppAd(pinocchioInterface, pinocchioMappingCppAd, {name},
                                                     manipulatorModelInfo_.stateDim, manipulatorModelInfo_.inputDim,
                                                     name, libraryFolder, recompileLibraries, false));
    constraint.reset(new TrunkEndEffectorConstraint(*eeKinematics, *referenceManagerPtr_, endEffectorBufferIndex, controlMode, manipulatorModelInfo_.baseFrame));
  }

  std::vector<std::unique_ptr<PenaltyBase>> penaltyArray(6);
  std::generate_n(penaltyArray.begin(), 3, [&] { return std::make_unique<QuadraticPenalty>(muPosition); });
  std::generate_n(penaltyArray.begin() + 3, 3, [&] { return std::make_unique<QuadraticPenalty>(muOrientation); });

  return std::make_unique<StateSoftConstraint>(std::move(constraint), std::move(penaltyArray));
}


std::unique_ptr<StateCost> MobileManipulatorInterface::getChassisConstraint(const PinocchioInterface& pinocchioInterface,
                                                                                const std::string& taskFile, const std::string& prefix,
                                                                                bool usePreComputation, const std::string& libraryFolder,
                                                                                bool recompileLibraries)
{
  scalar_t muPosition = 1.0;
  scalar_t muOrientation = 1.0;
  std::string name;
  int endEffectorBufferIndex;
  
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);
  loadData::loadPtreeValue(pt, muPosition, prefix + ".muPosition", false);
  loadData::loadPtreeValue(pt, muOrientation, prefix + ".muOrientation", false);
  loadData::loadPtreeValue(pt, name, prefix + ".frameName", false);
  loadData::loadPtreeValue(pt, endEffectorBufferIndex, prefix + ".bufferIndex", false);

  if (referenceManagerPtr_ == nullptr)
  {
    throw std::runtime_error("[getChassisConstraint] referenceManagerPtr_ should be set first!");
  }

  std::unique_ptr<StateConstraint> constraint;
  if (usePreComputation) {
    MobileManipulatorPinocchioMapping pinocchioMapping(manipulatorModelInfo_);
    // eeKinematics.reset(new PinocchioEndEffectorKinematics(pinocchioInterface, pinocchioMapping, {name}));
    // constraint.reset(new EndEffectorConstraint(*eeKinematics, *referenceManagerPtr_, endEffectorBufferIndex));
    constraint.reset(new ChassisPoseConstraint(*referenceManagerPtr_, endEffectorBufferIndex));
  } else {
    MobileManipulatorPinocchioMappingCppAd pinocchioMappingCppAd(manipulatorModelInfo_);
    // eeKinematics.reset(new PinocchioEndEffectorKinematicsCppAd(pinocchioInterface, pinocchioMappingCppAd, {name},
                                                    //  manipulatorModelInfo_.stateDim, manipulatorModelInfo_.inputDim,
                                                    //  name, libraryFolder, recompileLibraries, false));
    // constraint.reset(new EndEffectorConstraint(*eeKinematics, *referenceManagerPtr_, endEffectorBufferIndex));
    constraint.reset(new ChassisPoseConstraint(*referenceManagerPtr_, endEffectorBufferIndex));
  }

  std::vector<std::unique_ptr<PenaltyBase>> penaltyArray(3);
  std::generate_n(penaltyArray.begin(), 3, [&] { return std::make_unique<QuadraticPenalty>(muPosition); });
  // std::generate_n(penaltyArray.begin() + 3, 3, [&] { return std::make_unique<QuadraticPenalty>(muOrientation); });

  return std::make_unique<StateSoftConstraint>(std::move(constraint), std::move(penaltyArray));
}


std::unique_ptr<StateCost> MobileManipulatorInterface::getSelfCollisionConstraint(const PinocchioInterface& pinocchioInterface,
                                                                                  const std::string& taskFile, const std::string& urdfFile,
                                                                                  const std::string& prefix, bool usePreComputation,
                                                                                  const std::string& libraryFolder,
                                                                                  bool recompileLibraries) {
  std::vector<std::pair<size_t, size_t>> collisionObjectPairs;
  std::vector<std::pair<std::string, std::string>> collisionLinkPairs;
  scalar_t mu = 1e-2;
  scalar_t delta = 1e-3;
  scalar_t minimumDistance = 0.0;

  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);
  loadData::loadPtreeValue(pt, mu, prefix + ".mu", false);
  loadData::loadPtreeValue(pt, delta, prefix + ".delta", false);
  loadData::loadPtreeValue(pt, minimumDistance, prefix + ".minimumDistance", false);
  loadData::loadStdVectorOfPair(taskFile, prefix + ".collisionObjectPairs", collisionObjectPairs, false);
  loadData::loadStdVectorOfPair(taskFile, prefix + ".collisionLinkPairs", collisionLinkPairs, false);

  PinocchioGeometryInterface geometryInterface(pinocchioInterface, collisionLinkPairs, collisionObjectPairs);
  const size_t numCollisionPairs = geometryInterface.getNumCollisionPairs();

  std::unique_ptr<StateConstraint> constraint;
  if (usePreComputation)
  {
    constraint = std::make_unique<MobileManipulatorSelfCollisionConstraint>(MobileManipulatorPinocchioMapping(manipulatorModelInfo_),
                                                                            std::move(geometryInterface), minimumDistance);
  }
  else
  {
    constraint = std::make_unique<SelfCollisionConstraintCppAd>(
        pinocchioInterface, MobileManipulatorPinocchioMapping(manipulatorModelInfo_), std::move(geometryInterface), minimumDistance,
        "self_collision", libraryFolder, recompileLibraries, false);
  }

  auto penalty = std::make_unique<RelaxedBarrierPenalty>(RelaxedBarrierPenalty::Config{mu, delta});

  return std::make_unique<StateSoftConstraint>(std::move(constraint), std::move(penalty));
}


std::unique_ptr<StateInputCost> MobileManipulatorInterface::getJointLimitSoftConstraint(const PinocchioInterface& pinocchioInterface,
                                                                                        const std::string& taskFile) {
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);

  bool activateJointPositionLimit = true;
  loadData::loadPtreeValue(pt, activateJointPositionLimit, "jointPositionLimits.activate", false);

  const int baseStateDim = manipulatorModelInfo_.stateDim - manipulatorModelInfo_.armDim;
  const int armStateDim = manipulatorModelInfo_.armDim;
  const int baseInputDim = manipulatorModelInfo_.inputDim - manipulatorModelInfo_.armDim;
  const int armInputDim = manipulatorModelInfo_.armDim;
  const auto& model = pinocchioInterface.getModel();

  // Load position limits
  std::vector<StateInputSoftBoxConstraint::BoxConstraint> stateLimits;
  if (activateJointPositionLimit)
  {
    scalar_t muPositionLimits = 1e-2;
    scalar_t deltaPositionLimits = 1e-3;

    // arm joint DOF limits from the parsed URDF
    const vector_t lowerBound = model.lowerPositionLimit.tail(armStateDim);
    const vector_t upperBound = model.upperPositionLimit.tail(armStateDim);
    loadData::loadPtreeValue(pt, muPositionLimits, "jointPositionLimits.mu", false);
    loadData::loadPtreeValue(pt, deltaPositionLimits, "jointPositionLimits.delta", false);


    stateLimits.reserve(armStateDim);
    for (int i = 0; i < armStateDim; ++i)
    {
      StateInputSoftBoxConstraint::BoxConstraint boxConstraint;
      boxConstraint.index = baseStateDim + i;
      boxConstraint.lowerBound = lowerBound(i);
      boxConstraint.upperBound = upperBound(i);
      boxConstraint.penaltyPtr.reset(new RelaxedBarrierPenalty({muPositionLimits, deltaPositionLimits}));
      stateLimits.push_back(std::move(boxConstraint));
    }
  }

  // load velocity limits
  std::vector<StateInputSoftBoxConstraint::BoxConstraint> inputLimits;
  {
    vector_t lowerBound = vector_t::Zero(manipulatorModelInfo_.inputDim);
    vector_t upperBound = vector_t::Zero(manipulatorModelInfo_.inputDim);
    scalar_t muVelocityLimits = 1e-2;
    scalar_t deltaVelocityLimits = 1e-3;

    // Base DOFs velocity limits
    if (baseInputDim > 0)
    {
      vector_t lowerBoundBase = vector_t::Zero(baseInputDim);
      vector_t upperBoundBase = vector_t::Zero(baseInputDim);
      loadData::loadEigenMatrix(taskFile,
                                "jointVelocityLimits.lowerBound.base." + modelTypeEnumToString(manipulatorModelInfo_.manipulatorModelType),
                                lowerBoundBase);
      loadData::loadEigenMatrix(taskFile,
                                "jointVelocityLimits.upperBound.base." + modelTypeEnumToString(manipulatorModelInfo_.manipulatorModelType),
                                upperBoundBase);
      lowerBound.head(baseInputDim) = lowerBoundBase;
      upperBound.head(baseInputDim) = upperBoundBase;
    }

    // arm joint DOFs velocity limits
    vector_t lowerBoundArm = vector_t::Zero(armInputDim);
    vector_t upperBoundArm = vector_t::Zero(armInputDim);
    loadData::loadEigenMatrix(taskFile, "jointVelocityLimits.lowerBound.arm", lowerBoundArm);
    loadData::loadEigenMatrix(taskFile, "jointVelocityLimits.upperBound.arm", upperBoundArm);
    lowerBound.tail(armInputDim) = lowerBoundArm;
    upperBound.tail(armInputDim) = upperBoundArm;

    loadData::loadPtreeValue(pt, muVelocityLimits, "jointVelocityLimits.mu", false);
    loadData::loadPtreeValue(pt, deltaVelocityLimits, "jointVelocityLimits.delta", false);

    inputLimits.reserve(manipulatorModelInfo_.inputDim);
    for (int i = 0; i < manipulatorModelInfo_.inputDim; ++i)
    {
      StateInputSoftBoxConstraint::BoxConstraint boxConstraint;
      boxConstraint.index = i;
      boxConstraint.lowerBound = lowerBound(i);
      boxConstraint.upperBound = upperBound(i);
      boxConstraint.penaltyPtr.reset(new RelaxedBarrierPenalty({muVelocityLimits, deltaVelocityLimits}));
      inputLimits.push_back(std::move(boxConstraint));
    }
  }

  auto boxConstraints = std::make_unique<StateInputSoftBoxConstraint>(stateLimits, inputLimits);
  boxConstraints->initializeOffset(0.0, vector_t::Zero(manipulatorModelInfo_.stateDim), vector_t::Zero(manipulatorModelInfo_.inputDim));
  return boxConstraints;
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::unique_ptr<StateCost> MobileManipulatorInterface::getZmpConstraint(const PinocchioInterface& pinocchioInterface,
                                                                                const std::string& taskFile, const std::string& prefix,
                                                                                bool usePreComputation, const std::string& libraryFolder,
                                                                                bool recompileLibraries) {
  if (referenceManagerPtr_ == nullptr) {
    throw std::runtime_error("[getZmpConstraint] referenceManagerPtr_ should be set first!");
  }
  std::unique_ptr<StateConstraint> constraint;

  std::string name;
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);
  loadData::loadPtreeValue(pt, name, prefix + ".frameName", false);

  MobileManipulatorPinocchioMapping pinocchioMapping(manipulatorModelInfo_);
  std::unique_ptr<PinocchioWholeBodyKinematics> eeKinematics;
  eeKinematics.reset(new PinocchioWholeBodyKinematics(pinocchioInterface, pinocchioMapping));
  constraint = std::make_unique<ZmpConstraint>(*eeKinematics, *referenceManagerPtr_);
  extendedReferenceManagerPtr_->addWholeBodyKinematics(std::move(eeKinematics));

  std::vector<std::unique_ptr<PenaltyBase>> penaltyArray(1);
  std::generate_n(penaltyArray.begin(), 1, [&] { 
    // return std::make_unique<SquaredHingePenalty>(SquaredHingePenalty::Config{01.0, 0.01});
    // return std::make_unique<RelaxedBarrierPenalty>(RelaxedBarrierPenalty::Config{100.001, 0.01});
    return std::make_unique<QuadraticPenalty>(1000.003);
     });

  return std::make_unique<StateSoftConstraint>(std::move(constraint), std::move(penaltyArray));
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::unique_ptr<StateCost> MobileManipulatorInterface::getZmpBoxConstraint(const PinocchioInterface& pinocchioInterface,
                                                                                const std::string& taskFile, const std::string& prefix,
                                                                                bool usePreComputation, const std::string& libraryFolder,
                                                                                bool recompileLibraries) {
  if (referenceManagerPtr_ == nullptr) {
    throw std::runtime_error("[getZmpBoxConstraint] referenceManagerPtr_ should be set first!");
  }
  std::unique_ptr<StateConstraint> constraint;

  // std::string name;
  // boost::property_tree::ptree pt;
  // boost::property_tree::read_info(taskFile, pt);
  // loadData::loadPtreeValue(pt, name, prefix + ".frameName", false);

  MobileManipulatorPinocchioMapping pinocchioMapping(manipulatorModelInfo_);
  std::vector<StateSoftBoxConstraint::BoxConstraint> upperBodyConstraints;
    upperBodyConstraints.reserve(2);
      StateSoftBoxConstraint::BoxConstraint boxConstraint;
      boxConstraint.index = 0;
      boxConstraint.lowerBound = -0.1;
      boxConstraint.upperBound = 0.1;
      boxConstraint.penaltyPtr.reset(new RelaxedBarrierPenalty({1e-2, 1e-3}));
    upperBodyConstraints.push_back(std::move(boxConstraint));
  std::unique_ptr<PinocchioWholeBodyKinematics> eeKinematics;
  eeKinematics.reset(new PinocchioWholeBodyKinematics(pinocchioInterface, pinocchioMapping));
  constraint = std::make_unique<ZmpBoxConstraint2>(*eeKinematics, *referenceManagerPtr_);
  extendedReferenceManagerPtr_->addWholeBodyKinematics(std::move(eeKinematics));

  return std::make_unique<StateSoftBoxConstraint>(std::move(constraint), upperBodyConstraints);

}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::unique_ptr<StateCost> MobileManipulatorInterface::getUpperBodyConstraint(const PinocchioInterface& pinocchioInterface,
                                                                                const std::string& taskFile, const std::string& prefix,
                                                                                bool usePreComputation, const std::string& libraryFolder,
                                                                                bool recompileLibraries) {
  if (referenceManagerPtr_ == nullptr) {
    throw std::runtime_error("[getUpperBodyConstraint] referenceManagerPtr_ should be set first!");
  }
  std::unique_ptr<StateConstraint> constraint;

  std::string name;
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);
  loadData::loadPtreeValue(pt, name, prefix + ".frameName", false);

  MobileManipulatorPinocchioMapping pinocchioMapping(manipulatorModelInfo_);
  std::unique_ptr<PinocchioWholeBodyKinematics> eeKinematics;
  eeKinematics.reset(new PinocchioWholeBodyKinematics(pinocchioInterface, pinocchioMapping));
  constraint = std::make_unique<UpperBodyConstraint>(*eeKinematics, *referenceManagerPtr_);

  // std::vector<std::unique_ptr<PenaltyBase>> penaltyArray(2);
  // std::generate_n(penaltyArray.begin(), 2, [&] { 
  //   // return std::make_unique<RelaxedBarrierPenalty>(RelaxedBarrierPenalty::Config{0.003, 0.01});
  //   return std::make_unique<QuadraticPenalty>(0.503);
  // });
  // // std::generate_n(penaltyArray.begin(), 2, [&] { return std::make_unique<QuadraticPenalty>(01.7); });
  std::vector<std::unique_ptr<PenaltyBase>> penaltyArray(2);
  std::generate_n(penaltyArray.begin(), 1, [&] { return std::make_unique<QuadraticPenalty>(5); });
  std::generate_n(penaltyArray.begin() + 1, 1, [&] { return std::make_unique<QuadraticPenalty>(30); });

  return std::make_unique<StateSoftConstraint>(std::move(constraint), std::move(penaltyArray));
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::unique_ptr<StateCost> MobileManipulatorInterface::getUpperBodyBoxConstraint(const PinocchioInterface& pinocchioInterface,
                                                                                const std::string& taskFile, const std::string& prefix,
                                                                                bool usePreComputation, const std::string& libraryFolder,
                                                                                bool recompileLibraries) {
  if (referenceManagerPtr_ == nullptr) {
    throw std::runtime_error("[getUpperBodyBoxConstraint] referenceManagerPtr_ should be set first!");
  }
  std::unique_ptr<StateConstraint> constraint;

  std::string name;
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);
  loadData::loadPtreeValue(pt, name, prefix + ".frameName", false);

  MobileManipulatorPinocchioMapping pinocchioMapping(manipulatorModelInfo_);
  std::vector<StateSoftBoxConstraint::BoxConstraint> upperBodyConstraints;
    upperBodyConstraints.reserve(1);
    // upperbody pitch limit
      StateSoftBoxConstraint::BoxConstraint boxConstraint;
      boxConstraint.index = 0;
      boxConstraint.lowerBound = -0.3;
      boxConstraint.upperBound = 0.05;
      boxConstraint.penaltyPtr.reset(new RelaxedBarrierPenalty({1e-2, 0.001}));
    upperBodyConstraints.push_back(std::move(boxConstraint));
    // upperbody z pose limit
      StateSoftBoxConstraint::BoxConstraint boxConstraint2;
      boxConstraint2.index = 1;
      boxConstraint2.lowerBound = 0.20;
      boxConstraint2.upperBound = 0.962;
      boxConstraint2.penaltyPtr.reset(new RelaxedBarrierPenalty({0, 0.001}));
    // upperBodyConstraints.push_back(std::move(boxConstraint2));
  std::unique_ptr<PinocchioWholeBodyKinematics> eeKinematics;
  eeKinematics.reset(new PinocchioWholeBodyKinematics(pinocchioInterface, pinocchioMapping));
  constraint = std::make_unique<UpperBodyBoxConstraint>(*eeKinematics, *referenceManagerPtr_);
    
  return std::make_unique<StateSoftBoxConstraint>(std::move(constraint), upperBodyConstraints);
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::unique_ptr<StateCost> MobileManipulatorInterface::getTrunkFrameBoxConstraint(const PinocchioInterface& pinocchioInterface,
                                                                                const std::string& taskFile, const std::string& prefix,
                                                                                bool usePreComputation, const std::string& libraryFolder,
                                                                                bool recompileLibraries) {
  if (referenceManagerPtr_ == nullptr) {
    throw std::runtime_error("[getTrunkFrameBoxConstraint] referenceManagerPtr_ should be set first!");
  }
  std::unique_ptr<StateConstraint> constraint;

  // std::string name;
  // boost::property_tree::ptree pt;
  // boost::property_tree::read_info(taskFile, pt);
  // loadData::loadPtreeValue(pt, name, prefix + ".frameName", false);

  MobileManipulatorPinocchioMapping pinocchioMapping(manipulatorModelInfo_);
  std::vector<StateSoftBoxConstraint::BoxConstraint> upperBodyConstraints;
    upperBodyConstraints.reserve(2);
      StateSoftBoxConstraint::BoxConstraint boxConstraint;
      // trunk2与trunk3在x轴方向差值约束
      boxConstraint.index = 0;
      boxConstraint.lowerBound = -0.1;
      boxConstraint.upperBound = 0.3;
      boxConstraint.penaltyPtr.reset(new RelaxedBarrierPenalty({1e-2, 0.001}));
    upperBodyConstraints.push_back(std::move(boxConstraint));
    StateSoftBoxConstraint::BoxConstraint boxConstraint2;
      // trunk3与trunk2在z轴方向差值约束
      boxConstraint2.index = 1;
      boxConstraint2.lowerBound = 0.0;
      boxConstraint2.upperBound = 0.3;
      boxConstraint2.penaltyPtr.reset(new RelaxedBarrierPenalty({1e-2, 0.001}));
    upperBodyConstraints.push_back(std::move(boxConstraint2));
  std::unique_ptr<PinocchioWholeBodyKinematics> eeKinematics;
  eeKinematics.reset(new PinocchioWholeBodyKinematics(pinocchioInterface, pinocchioMapping));
  constraint = std::make_unique<TrunkFrameBoxConstraint>(*eeKinematics, *referenceManagerPtr_);
    
  return std::make_unique<StateSoftBoxConstraint>(std::move(constraint), upperBodyConstraints);
}


}
}

/******************************************************************************
Copyright (c) 2020, Farbod Farshidian. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

 * Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
******************************************************************************/

/******************************************************************************
Copyright (c) 2025 Astra Intelligence Pte. Ltd. All rights reserved.
******************************************************************************/

#include <tiangong2pro_controller/MobileManipulatorPreComputation.h>
#include <tiangong2pro_controller/constraint/robot_constraint/trunk/TrunkFrameBoxConstraint.h>

#include <ocs2_core/misc/LinearInterpolation.h>

namespace ocs2 {
namespace mobile_manipulator {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
TrunkFrameBoxConstraint::TrunkFrameBoxConstraint(const WholeBodyKinematics<scalar_t>& wholeBodyKinematics,
                                              const SwitchedModelReferenceManager& referenceManager)
  : StateConstraint(ConstraintOrder::Linear),
    wholeBodyKinematicsPtr_(wholeBodyKinematics.clone()),
    referenceManagerPtr_(&referenceManager)
{
  pinocchioEEKinPtr_ = dynamic_cast<PinocchioWholeBodyKinematics*>(wholeBodyKinematicsPtr_.get());
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
size_t TrunkFrameBoxConstraint::getNumConstraints(scalar_t time) const {
  return 2;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
vector_t TrunkFrameBoxConstraint::getValue(scalar_t time, const vector_t& state, const PreComputation& preComputation) const {
  // PinocchioWholeBodyKinematics requires pre-computation with shared PinocchioInterface.
  if (pinocchioEEKinPtr_ != nullptr) {
    const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
    pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
  }

  vector3_t trunk2_pose = wholeBodyKinematicsPtr_->getTrunk2Position(state);
  vector3_t trunk3_pose = wholeBodyKinematicsPtr_->getTrunk3Position(state);
  scalar_t constraint[2];
  constraint[0] = trunk2_pose[0] - trunk3_pose[0];
  constraint[1] = trunk3_pose[2] - trunk2_pose[2];

  return (vector_t(2) << constraint[0],constraint[1]).finished();
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
VectorFunctionLinearApproximation TrunkFrameBoxConstraint::getLinearApproximation(scalar_t time, const vector_t& state,
                                                                               const PreComputation& preComputation) const {
  // PinocchioWholeBodyKinematics requires pre-computation with shared PinocchioInterface.
  if (pinocchioEEKinPtr_ != nullptr) {
    const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
    pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
  }
  auto approximation = VectorFunctionLinearApproximation(2, state.rows(), 0);

  const auto trunk2PositionError =
      wholeBodyKinematicsPtr_->getTrunk2PositionLinearApproximation(state).front();
  const auto trunk3PositionError =
      wholeBodyKinematicsPtr_->getTrunk3PositionLinearApproximation(state).front();
  approximation.f[0] = trunk2PositionError.f[0] - trunk3PositionError.f[0];
  approximation.f[1] = trunk3PositionError.f[2] - trunk2PositionError.f[2];

  approximation.dfdx.row(0) = trunk2PositionError.dfdx.row(0) - trunk3PositionError.dfdx.row(0);
  approximation.dfdx.row(1) = trunk3PositionError.dfdx.row(2) - trunk2PositionError.dfdx.row(2);
  // if(!referenceManagerPtr_->getContactFlags(ChainNumber::Trunk, time)[0]) {
  //   approximation.dfdx.setZero();
  // }

  return approximation;
}

// vector_t TrunkFrameBoxConstraint::getCalculateState(scalar_t time, const vector_t& state, const PreComputation& preComp) const
// {
//   // PinocchioWholeBodyKinematics requires pre-computation with shared PinocchioInterface.
//   if (pinocchioEEKinPtr_ != nullptr) {
//     const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComp);
//     pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
//   }

//   vector3_t trunk_rpy = wholeBodyKinematicsPtr_->getTrunkOrientation(state);
//   vector3_t trunk_pose = wholeBodyKinematicsPtr_->getTrunkPosition(state);
//   scalar_t constraint[2];
//   // std::cout << "trunk_rpy: " << std::endl;
//   constraint[0] = trunk_rpy[1] * trunk_rpy[1];
//   // trunk_pose[2] = trunk_pose[2] - 0.78;
//   constraint[1] = trunk_pose[2] * trunk_pose[2];

//   std::cout << "trunk: " << trunk_rpy[1] << ", " << trunk_pose[2] << std::endl;
//   return (vector_t(2) << trunk_rpy[1],trunk_pose[2]).finished();

//   // return (vector_t(2) << constraint[0]*3000,constraint[1]*3000).finished();
// }

}  // namespace mobile_manipulator
}  // namespace ocs2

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
#include "tiangong2pro_controller/constraint/robot_constraint/trunk/ZmpConstraint.h"

#include <ocs2_core/misc/LinearInterpolation.h>

namespace ocs2 {
namespace mobile_manipulator {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
ZmpConstraint::ZmpConstraint(const WholeBodyKinematics<scalar_t>& wholeBodyKinematics,
                                             const SwitchedModelReferenceManager& ReferenceManager)
    : StateConstraint(ConstraintOrder::Linear),
    referenceManagerPtr_(&ReferenceManager),
    wholeBodyKinematicsPtr_(wholeBodyKinematics.clone())
{
  pinocchioEEKinPtr_ = dynamic_cast<PinocchioWholeBodyKinematics*>(wholeBodyKinematicsPtr_.get());
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
size_t ZmpConstraint::getNumConstraints(scalar_t time) const {
  return 1;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
vector_t ZmpConstraint::getValue(scalar_t time, const vector_t& state, const PreComputation& preComputation) const {
  // PinocchioEndEffectorKinematics requires pre-computation with shared PinocchioInterface.
  if (pinocchioEEKinPtr_ != nullptr) {
    const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
    pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
  }

  vector_t com_pos = wholeBodyKinematicsPtr_->getMass(state);
  vector_t constraint = DistConstraint(com_pos, state);
  return constraint;
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
vector_t ZmpConstraint::DistConstraint(vector_t com_pos, const vector_t& state)const
{
  scalar_t constraint[2];
  double x_limit = 0.15;
  double y_limit = 0.20;
  constraint[0] = x_limit * x_limit - (com_pos(0)-state[0]) * (com_pos(0)-state[0]);
  constraint[1] = y_limit * y_limit - (com_pos(1)-state[1]) * (com_pos(1)-state[1]);
  constraint[0] = com_pos(0)-state[0];
  constraint[0] = com_pos(0);
  return (vector_t(1) << constraint[0]).finished();
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
VectorFunctionLinearApproximation ZmpConstraint::getLinearApproximation(scalar_t time, const vector_t& state,
                                                                                const PreComputation& preComputation) const {
  // PinocchioEndEffectorKinematics requires pre-computation with shared PinocchioInterface.
  if (pinocchioEEKinPtr_ != nullptr) {
    const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
    pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
  }

  auto approximation = VectorFunctionLinearApproximation(1, state.rows(), 0);
  vector_t com_pos = wholeBodyKinematicsPtr_->getMass(state);
  approximation.f = DistConstraint(com_pos, state);
  const auto temp = wholeBodyKinematicsPtr_->getMassLinearApproximation(state).front();

  approximation.dfdx.row(0) = temp.dfdx.row(0);
  if(!referenceManagerPtr_->getContactFlags(ChainNumber::Trunk, time)[0]) {
    approximation.dfdx.setZero();
  }
  return approximation;
}
}  // namespace mobile_manipulator
}  // namespace ocs2

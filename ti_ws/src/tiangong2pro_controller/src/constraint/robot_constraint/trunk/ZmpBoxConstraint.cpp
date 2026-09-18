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
#include <tiangong2pro_controller/constraint/robot_constraint/trunk/ZmpBoxConstraint.h>

#include <ocs2_core/misc/LinearInterpolation.h>

namespace ocs2 {
namespace mobile_manipulator {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
ZmpBoxConstraint::ZmpBoxConstraint(const WholeBodyKinematics<scalar_t>& wholeBodyKinematics,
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
size_t ZmpBoxConstraint::getNumConstraints(scalar_t time) const {
  return 2;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
vector_t ZmpBoxConstraint::getValue(scalar_t time, const vector_t& state, const PreComputation& preComputation) const {
  // PinocchioWholeBodyKinematics requires pre-computation with shared PinocchioInterface.
  if (pinocchioEEKinPtr_ != nullptr) {
    const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
    pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
  }

  vector_t com_pos = wholeBodyKinematicsPtr_->getMass(state);
  com_pos.head(2) = com_pos.head(2) - state.head(2);
  vector_t constraint = (vector_t(2) << com_pos[0], com_pos[1]).finished();
  return constraint;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
VectorFunctionLinearApproximation ZmpBoxConstraint::getLinearApproximation(scalar_t time, const vector_t& state,
                                                                               const PreComputation& preComputation) const {
  // PinocchioWholeBodyKinematics requires pre-computation with shared PinocchioInterface.
  if (pinocchioEEKinPtr_ != nullptr) {
    const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
    pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
  }
  auto approximation = VectorFunctionLinearApproximation(2, state.rows(), 0);

  vector_t com_pos = wholeBodyKinematicsPtr_->getMass(state);
  // com_pos.head(2) = com_pos.head(2) - state.head(2);
  approximation.f[0] = com_pos[0] - state[0];
  approximation.f[1] = com_pos[1] - state[1];
  const auto temp = wholeBodyKinematicsPtr_->getMassLinearApproximation(state).front();

  approximation.dfdx.row(0) = temp.dfdx.row(0);
  approximation.dfdx.row(1) = temp.dfdx.row(1);
  if(!referenceManagerPtr_->getContactFlags(ChainNumber::Trunk, time)[0]) {
    approximation.dfdx.setZero();
  }
  return approximation;
}

}  // namespace mobile_manipulator
}  // namespace ocs2

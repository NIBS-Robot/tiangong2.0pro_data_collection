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

#pragma once

#include <memory>

#include "tiangong2pro_controller/kinematics/PinocchioWholeBodyKinematics.h"
#include "tiangong2pro_controller/kinematics/WholeBodyKinematics.h"
#include "tiangong2pro_controller/reference_manager/SwitchedModelReferenceManager.h"

#include <ocs2_core/constraint/StateConstraint.h>
#include <ocs2_oc/synchronized_module/ReferenceManager.h>

namespace ocs2 {
namespace mobile_manipulator {

class ZmpConstraint2 final : public StateConstraint {
 public:

  ZmpConstraint2(const WholeBodyKinematics<scalar_t>& wholeBodyKinematics, const SwitchedModelReferenceManager& referenceManager);
  ~ZmpConstraint2() override = default;
  ZmpConstraint2* clone() const override { return new ZmpConstraint2(*wholeBodyKinematicsPtr_, *referenceManagerPtr_); }

  size_t getNumConstraints(scalar_t time) const override;
  vector_t getValue(scalar_t time, const vector_t& state, const PreComputation& preComputation) const override;
  VectorFunctionLinearApproximation getLinearApproximation(scalar_t time, const vector_t& state,
                                                           const PreComputation& preComputation) const override;

 private:
  ZmpConstraint2(const ZmpConstraint2& other) = default;
  vector_t DistConstraint(vector_t com_pos)const;
  scalar_t getValue(scalar_t mu, scalar_t h,scalar_t delta) const ;
  /** Cached pointer to the pinocchio end effector kinematics. Is set to nullptr if not used. */
  PinocchioWholeBodyKinematics* pinocchioEEKinPtr_ = nullptr;
  scalar_t getDerivative(scalar_t mu,scalar_t h,scalar_t delta) const;
  std::unique_ptr<WholeBodyKinematics<scalar_t>> wholeBodyKinematicsPtr_;
  const SwitchedModelReferenceManager* referenceManagerPtr_;

};

}  // namespace mobile_manipulator
}  // namespace ocs2

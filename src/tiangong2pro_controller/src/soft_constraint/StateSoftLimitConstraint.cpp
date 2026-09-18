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

#include "tiangong2pro_controller/soft_constraint/StateSoftLimitConstraint.h"
#include <iostream>

namespace ocs2 {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
StateSoftLimitConstraint::BoxConstraint::BoxConstraint(const BoxConstraint& other)
    : index(other.index), lowerBound(other.lowerBound), upperBound(other.upperBound), penaltyPtr(other.penaltyPtr->clone()) {}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
StateSoftLimitConstraint::BoxConstraint& StateSoftLimitConstraint::BoxConstraint::operator=(const BoxConstraint& other) {
  this->index = other.index;
  this->lowerBound = other.lowerBound;
  this->upperBound = other.upperBound;
  this->penaltyPtr.reset(other.penaltyPtr->clone());
  return *this;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
StateSoftLimitConstraint::StateSoftLimitConstraint(std::unique_ptr<StateConstraint> constraintPtr,
                                              // std::vector<std::unique_ptr<PenaltyBase>> penaltyPtrArray,
                                              std::vector<BoxConstraint> stateBoxConstraints)
    : constraintPtr_(std::move(constraintPtr)),
      // penalty_(std::move(penaltyPtrArray)),
      stateBoxConstraints_(std::move(stateBoxConstraints)), offset_(0.0) {
  sortByIndex(stateBoxConstraints_);
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
StateSoftLimitConstraint::StateSoftLimitConstraint(const StateSoftLimitConstraint& other)
    : StateCost(other), constraintPtr_(other.constraintPtr_->clone()), stateBoxConstraints_(other.stateBoxConstraints_), offset_(other.offset_) {}

// /******************************************************************************************************/
// /******************************************************************************************************/
// /******************************************************************************************************/
// StateSoftLimitConstraint::StateSoftLimitConstraint(std::unique_ptr<StateConstraint> constraintPtr,
//                                               // std::unique_ptr<PenaltyBase> penaltyFunction,
//                                               std::vector<BoxConstraint> stateBoxConstraints)
//     : constraintPtr_(std::move(constraintPtr)),
//       // penalty_(std::move(penaltyFunction)),
//       stateBoxConstraints_(std::move(stateBoxConstraints)), offset_(0.0) {
//   sortByIndex(stateBoxConstraints_);
// }

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
StateSoftLimitConstraint* StateSoftLimitConstraint::clone() const {
  // return new StateSoftLimitConstraint(std::make_unique<StateConstraint>(*constraintPtr_), stateBoxConstraints_);
  return new StateSoftLimitConstraint(*this);
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
bool StateSoftLimitConstraint::isActive(scalar_t time) const {
  return true;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
void StateSoftLimitConstraint::sortByIndex(std::vector<BoxConstraint>& boxConstraints) const {
  std::sort(boxConstraints.begin(), boxConstraints.end(),
            [](const BoxConstraint& lhs, const BoxConstraint& rhs) { return lhs.index < rhs.index; });
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
// void StateSoftLimitConstraint::initializeOffset(scalar_t time, const vector_t& state) {
//   // offset_ = -getValue(time, state, stateBoxConstraints_);
// }

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
scalar_t StateSoftLimitConstraint::getValue(scalar_t time, const vector_t& state, const TargetTrajectories& targetTrajectories,
                            const PreComputation& preComp) const {
  scalar_t f = scalar_t(0.0);
  // vector_t calculateState = getCalculateState(t, h, preComp);
  for (const auto& boxConstraint : stateBoxConstraints_) {
    const auto i = boxConstraint.index;
    const auto& p = *boxConstraint.penaltyPtr;
    const scalar_t upperBoundDistance = boxConstraint.upperBound - constraintPtr_->getValue(time, state, preComp)(i);
    const scalar_t lowerBoundDistance = constraintPtr_->getValue(time, state, preComp)(i) - boxConstraint.lowerBound;

    const scalar_t upperBoundDistance_1 = (upperBoundDistance < 0.0) ? upperBoundDistance : 0.0;
    const scalar_t lowerBoundDistance_1 = (lowerBoundDistance < 0.0) ? lowerBoundDistance : 0.0;
    f += p.getValue(time, lowerBoundDistance_1) + p.getValue(time, upperBoundDistance_1);
    // f += p.getValue(time, lowerBoundDistance) + p.getValue(time, upperBoundDistance);
  }
  return f;
  // return getValue(time, state, stateBoxConstraints_, preComp) + offset_;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
ScalarFunctionQuadraticApproximation StateSoftLimitConstraint::getQuadraticApproximation(scalar_t time, const vector_t& state,
                                                                                            const TargetTrajectories&,
                                                                                            const PreComputation& preComp) const {
  VectorFunctionLinearApproximation h = constraintPtr_->getLinearApproximation(time, state, preComp);
  const auto numConstraints = h.f.rows();
  const auto stateDim = h.dfdx.cols();
  const auto inputDim = h.dfdu.cols();

  scalar_t penaltyValue = 0.0;
  vector_t penaltyDerivative(numConstraints);
  vector_t penaltySecondDerivative(numConstraints);
  for (const auto& boxConstraint : stateBoxConstraints_) {
    const auto i = boxConstraint.index;
    const auto& p = *boxConstraint.penaltyPtr;
    const scalar_t upperBoundDistance = boxConstraint.upperBound - constraintPtr_->getValue(time, state, preComp)(i);
    const scalar_t lowerBoundDistance = constraintPtr_->getValue(time, state, preComp)(i) - boxConstraint.lowerBound;

    const scalar_t upperBoundDistance_1 = (upperBoundDistance < 0.0) ? upperBoundDistance : 0.0;
    const scalar_t lowerBoundDistance_1 = (lowerBoundDistance < 0.0) ? lowerBoundDistance : 0.0;
    penaltyValue += p.getValue(time, lowerBoundDistance_1) + p.getValue(time, upperBoundDistance_1);
    penaltyDerivative(i) = p.getDerivative(time, lowerBoundDistance_1) - p.getDerivative(time, upperBoundDistance_1);
    penaltySecondDerivative(i) = p.getSecondDerivative(time, lowerBoundDistance_1) + p.getSecondDerivative(time, upperBoundDistance_1);
    
    // penaltyValue += p.getValue(time, lowerBoundDistance) + p.getValue(time, upperBoundDistance);
    // penaltyDerivative(i) = p.getDerivative(time, lowerBoundDistance) - p.getDerivative(time, upperBoundDistance);
    // penaltySecondDerivative(i) = p.getSecondDerivative(time, lowerBoundDistance) + p.getSecondDerivative(time, upperBoundDistance);
  }

  const matrix_t penaltySecondDev_dhdx = penaltySecondDerivative.asDiagonal() * h.dfdx;

  // to make sure that dfdux in the state-only case has a right size
  ScalarFunctionQuadraticApproximation penaltyApproximation(stateDim, inputDim);

  penaltyApproximation.f = penaltyValue;
  penaltyApproximation.dfdx.noalias() = h.dfdx.transpose() * penaltyDerivative;
  penaltyApproximation.dfdxx.noalias() = h.dfdx.transpose() * penaltySecondDev_dhdx;
  if (inputDim > 0) {
    penaltyApproximation.dfdu.noalias() = h.dfdu.transpose() * penaltyDerivative;
    penaltyApproximation.dfdux.noalias() = h.dfdu.transpose() * penaltySecondDev_dhdx;
    penaltyApproximation.dfduu.noalias() = h.dfdu.transpose() * penaltySecondDerivative.asDiagonal() * h.dfdu;
  }

  return penaltyApproximation;


  // switch (constraintPtr_->getOrder()) {
  //   case ConstraintOrder::Linear:
  //     return penalty_.getQuadraticApproximation(time, constraintPtr_->getLinearApproximation(time, state, preComp));
  //   case ConstraintOrder::Quadratic:
  //     return penalty_.getQuadraticApproximation(time, constraintPtr_->getQuadraticApproximation(time, state, preComp));
  //   default:
  //     throw std::runtime_error("[StateSoftConstraint] Unknown constraint Order");
  // }


  // auto cost = ScalarFunctionQuadraticApproximation::Zero(state.rows());
  // fillQuadraticApproximation(time, state, stateBoxConstraints_, cost.f, cost.dfdx, cost.dfdxx, preComp);
  // cost.f += offset_;
  // return cost;
}

// /******************************************************************************************************/
// /******************************************************************************************************/
// /******************************************************************************************************/
// scalar_t StateSoftLimitConstraint::getValue(scalar_t time, const vector_t& state, const TargetTrajectories& /* targetTrajectories */,
//                                           const PreComputation& preComp) const {
//   scalar_t f = scalar_t(0.0);
//   // vector_t calculateState = getCalculateState(t, h, preComp);
//   for (const auto& boxConstraint : stateBoxConstraints_) {
//     const auto i = boxConstraint.index;
//     const auto& p = *boxConstraint.penaltyPtr;
//     const scalar_t upperBoundDistance = boxConstraint.upperBound - constraintPtr_->getValue(time, state, preComp)(i);
//     const scalar_t lowerBoundDistance = constraintPtr_->getValue(time, state, preComp)(i) - boxConstraint.lowerBound;

//     f += p.getValue(time, lowerBoundDistance) + p.getValue(time, upperBoundDistance);
//   }
//   // auto boxConstraint = boxConstraints[1];
//   // const auto i = boxConstraint.index;
//   // const auto& p = *boxConstraint.penaltyPtr;
//   // const scalar_t upperBoundDistance = boxConstraint.upperBound - calculateState(i);
//   // const scalar_t lowerBoundDistance = calculateState(i) - boxConstraint.lowerBound;

//   // f += p.getValue(t, lowerBoundDistance) + p.getValue(t, upperBoundDistance);
//   return f;
// }

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
// std::tuple<scalar_t, vector_t, vector_t> StateSoftLimitConstraint::fillQuadraticApproximation(scalar_t t, const vector_t& h,
//                                                                                               const vector_t* l) const {
//                                                             //  scalar_t t, const vector_t& h,
//                                                             //  const std::vector<BoxConstraint>& boxConstraints, scalar_t& value,
//                                                             //  vector_t& firstDerivative, matrix_t& secondDerivative, const PreComputation& preComp) const {
//   // vector_t calculateState = getCalculateState(t, h, preComp);
//   const auto numConstraints = h.rows();
//   assert(penaltyPtrArray_.size() == 1 || penaltyPtrArray_.size() == numConstraints);

//   scalar_t penaltyValue = 0.0;
//   vector_t penaltyDerivative(numConstraints);
//   vector_t penaltySecondDerivative(numConstraints);
//   for (const auto& boxConstraint : stateBoxConstraints_) {
//     const auto i = boxConstraint.index;
//     const auto& p = *boxConstraint.penaltyPtr;
//     const scalar_t upperBoundDistance = boxConstraint.upperBound - constraintPtr_->getValue(i);
//     const scalar_t lowerBoundDistance = constraintPtr_->getValue(i) - boxConstraint.lowerBound;

//     penaltyValue += p.getValue(t, lowerBoundDistance) + p.getValue(t, upperBoundDistance);
//     penaltyDerivative(i) = p.getDerivative(t, lowerBoundDistance) - p.getDerivative(t, upperBoundDistance);
//     penaltySecondDerivative(i) = p.getSecondDerivative(t, lowerBoundDistance) + p.getSecondDerivative(t, upperBoundDistance);
//   }

//   return {penaltyValue, penaltyDerivative, penaltySecondDerivative};
//   // auto boxConstraint = boxConstraints[1];
//   // const auto i = boxConstraint.index;
//   // const auto& p = *boxConstraint.penaltyPtr;
//   // const scalar_t upperBoundDistance = boxConstraint.upperBound - calculateState(i);
//   // const scalar_t lowerBoundDistance = calculateState(i) - boxConstraint.lowerBound;

//   // value += p.getValue(t, lowerBoundDistance) + p.getValue(t, upperBoundDistance);
//   // firstDerivative(i) += p.getDerivative(t, lowerBoundDistance) - p.getDerivative(t, upperBoundDistance);
//   // secondDerivative(i, i) += p.getSecondDerivative(t, lowerBoundDistance) + p.getSecondDerivative(t, upperBoundDistance);
// }

}  // namespace ocs2

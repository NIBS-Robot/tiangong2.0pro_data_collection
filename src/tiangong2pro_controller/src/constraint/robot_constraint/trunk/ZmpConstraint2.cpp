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
#include <tiangong2pro_controller/constraint/robot_constraint/trunk/ZmpConstraint2.h>

#include <ocs2_core/misc/LinearInterpolation.h>

namespace ocs2 {
namespace mobile_manipulator {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
ZmpConstraint2::ZmpConstraint2(const WholeBodyKinematics<scalar_t>& wholeBodyKinematics,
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
size_t ZmpConstraint2::getNumConstraints(scalar_t time) const {
  return 2;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
vector_t ZmpConstraint2::getValue(scalar_t time, const vector_t& state, const PreComputation& preComputation) const {
  // PinocchioEndEffectorKinematics requires pre-computation with shared PinocchioInterface.
  if (pinocchioEEKinPtr_ != nullptr) {
    const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
    pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
  }

  vector_t com_pos = wholeBodyKinematicsPtr_->getMass(state);
  vector_t constraint = DistConstraint(com_pos);

  return constraint;
}
scalar_t ZmpConstraint2::getDerivative(scalar_t mu,scalar_t h,scalar_t delta) const {
  if (h > delta) {
    return -mu / h;
  } else {
    return mu * ((h - 2.0 * delta) / (delta * delta));
  };
}
scalar_t ZmpConstraint2::getValue(scalar_t mu, scalar_t h,scalar_t delta) const {
  if (h > delta) {
    // std::cerr << "h: " << h << " " << log(h)  << std::endl;
    return -mu * log(h);
  } else {
    const scalar_t delta_h = (h - 2.0 * delta) / delta;
    return mu *(-log(delta) + 0.5 * delta_h * delta_h - 0.5);
  };
  // if (h > delta) {
  //     // std::cerr << "h: " << h << " " << log(h)  << std::endl;
  //   return mu *1* log(h);
  // } else {
  //   const scalar_t delta_h = (h - 2.0 * delta) / delta;
  //   return mu *10* log(h);
  // };
}
vector_t ZmpConstraint2::DistConstraint(vector_t com_pos)const
{
  scalar_t constraint[3];
  scalar_t x_min_dist = com_pos(0) +0.2;
  scalar_t x_max_dist = 0.2 - com_pos(0);
  scalar_t y_min_dist = com_pos(1) +0.02;
  scalar_t y_max_dist = 0.02 - com_pos(1);

  static int i = 0;
  i++;
  if (i % 1000 == 0)
  {
   //std::cerr << "constraint " <<com_pos(0) << " " <<  getValue(0.05,x_min_dist,0.001) << " " << getValue(0.05,x_max_dist,0.001) << std::endl; 
  }

  constraint[0] = getValue(0.01,x_min_dist,0.001);
  constraint[0] += getValue(0.01,x_max_dist,0.001);
  constraint[1] = getValue(0.01,y_min_dist,0.001);
  constraint[1] += getValue(0.01,y_max_dist,0.001);

  // if (fabs(com_pos(0)) < 0.15)
  // {
  //   constraint[0] = com_pos(0) * com_pos(0) * 10;
  // }
  // else{
  //   constraint[0] = com_pos(0) * com_pos(0) * 50 ;
  // }
  // if (fabs(com_pos(1)) < 0.05)
  // {
  //   constraint[1] = com_pos(1) * com_pos(1) * 10;
  // }
  // else{
  //   constraint[1] = com_pos(1) * com_pos(1) * 50 ;
  // }

  //  constraint[1] = fabs(com_pos(1));
  // constraint[0] = -com_pos(0)*com_pos(0)*2;
  // if (fabs(com_pos(0)) > 0.19)
  // {
  //   constraint[0] *= 2;
  // }
  // constraint[1] = -com_pos(1)*com_pos(1)*2;
  // if (fabs(com_pos(1)) > 0.10)
  // {
  //   constraint[1] *= 2;
  // }
  // constraint[0] = getValue(0.1,0-com_pos(0)),0.01);
  // constraint[1] = getValue(0.1,0-fabs(com_pos(1)),0.01);

  // std::cerr << "constraint " <<  constraint[0]*constraint[0] << " " << constraint[1]*constraint[1] << std::endl; 
  return (vector_t(2) << constraint[0],constraint[1]).finished();
  // auto co_Pos_norm = sqrt(com_pos(0)*com_pos(0) + com_pos(1)*com_pos(1));
  // scalar_t constraint = 0.1;
  // static int i = 0;
  // i++;
  // if (i > 100)
  // {
  //   i=0;
  //   //std::cerr << "com_pos: " << com_pos.transpose() << " " << co_Pos_norm << " " << constraint << std::endl;
  // }
  // return (vector_t(1) << constraint).finished();
}
/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
VectorFunctionLinearApproximation ZmpConstraint2::getLinearApproximation(scalar_t time, const vector_t& state,
                                                                                const PreComputation& preComputation) const {
  // PinocchioEndEffectorKinematics requires pre-computation with shared PinocchioInterface.
  if (pinocchioEEKinPtr_ != nullptr) {
    const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
    pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
  }

  auto approximation = VectorFunctionLinearApproximation(2, state.rows(), 0);

  vector_t com_pos = wholeBodyKinematicsPtr_->getMass(state);
  approximation.f = DistConstraint(com_pos);
  const auto temp = wholeBodyKinematicsPtr_->getMassLinearApproximation(state).front();

  approximation.dfdx.row(0) = temp.dfdx.row(0);
  approximation.dfdx.row(1) = temp.dfdx.row(1);


  // if (fabs(com_pos(0)) < 0.15)
  // {
  //   approximation.dfdx.row(0) = approximation.dfdx.row(0) * 20 * com_pos(0);
  // }
  // else{
  //   approximation.dfdx.row(0) = approximation.dfdx.row(0) * 100 * com_pos(0);
  // }

  // if (fabs(com_pos(1)) < 0.05)
  // {
  //   approximation.dfdx.row(1) = approximation.dfdx.row(1) * 20 * com_pos(1);
  // }
  // else{
  //   approximation.dfdx.row(1) = approximation.dfdx.row(1) * 100 * com_pos(1);
  // }
  scalar_t x_min_dist = com_pos(0) + 0.2;
  scalar_t x_max_dist = 0.2 - com_pos(0);
  scalar_t y_min_dist = com_pos(1) +0.02;
  scalar_t y_max_dist = 0.02 - com_pos(1);

  auto Derivative1 = getDerivative(0.01,x_max_dist,0.001);
  auto Derivative2 = getDerivative(0.01,x_min_dist,0.001); 
  auto Derivative3 = getDerivative(0.01,y_max_dist,0.001);
  auto Derivative4 = getDerivative(0.01,y_min_dist,0.001);   
  approximation.dfdx.row(0) = approximation.dfdx.row(0) * (-Derivative1+Derivative2);
  approximation.dfdx.row(1) = approximation.dfdx.row(1) * (-Derivative3+Derivative4);
  if(!referenceManagerPtr_->getContactFlags(ChainNumber::Trunk, time)[0]) {
    approximation.dfdx.setZero();
  }
  
  // static int i = 0;
  // i++;
  //  if (i % 1000 == 0)
  //  {
  //    std::cerr << "@" << temp.dfdx << std::endl;
  //    std::cerr << "11!!!" << approximation.dfdx << std::endl;
  //   std::cerr << "22!!!!!!!!!!!" << temp.dfdx.row(1) << std::endl;
  //  }

     
  return approximation;
}
}  // namespace mobile_manipulator
}  // namespace ocs2

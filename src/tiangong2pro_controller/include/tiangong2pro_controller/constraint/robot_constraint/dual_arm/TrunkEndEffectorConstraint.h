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

#pragma once

#include <memory>
#include <pinocchio/fwd.hpp>

#include <pinocchio/algorithm/frames-derivatives.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>

#include <ocs2_pinocchio_interface/PinocchioEndEffectorKinematics.h>
#include <ocs2_robotic_tools/end_effector/EndEffectorKinematics.h>
#include "tiangong2pro_controller/reference_manager/SwitchedModelReferenceManager.h"

#include <ocs2_core/constraint/StateConstraint.h>
#include <ocs2_oc/synchronized_module/ReferenceManager.h>

namespace ocs2 {
namespace mobile_manipulator {

class TrunkEndEffectorConstraint final : public StateConstraint {
 public:
  using vector3_t = Eigen::Matrix<scalar_t, 3, 1>;
  using quaternion_t = Eigen::Quaternion<scalar_t>;

  // TrunkEndEffectorConstraint(const EndEffectorKinematics<scalar_t>& endEffectorKinematics, const ReferenceManager& referenceManager);
  TrunkEndEffectorConstraint(const EndEffectorKinematics<scalar_t>& endEffectorKinematics, const SwitchedModelReferenceManager& referenceManager,
                        const int& endEffectorBufferIndex, const ControlMode controlMode = ControlMode::QuickFollow,
                        const std::string& baseFrame = "base_link");
  ~TrunkEndEffectorConstraint() override = default;
  // TrunkEndEffectorConstraint* clone() const override { return new TrunkEndEffectorConstraint(*endEffectorKinematicsPtr_, *referenceManagerPtr_); }
  TrunkEndEffectorConstraint* clone() const override { return new TrunkEndEffectorConstraint(*endEffectorKinematicsPtr_, *referenceManagerPtr_, endEffectorBufferIndex_, controlMode_, baseFrame_); }

  bool isActive(scalar_t time) const override;
  size_t getNumConstraints(scalar_t time) const override;
  vector_t getValue(scalar_t time, const vector_t& state, const PreComputation& preComputation) const override;
  VectorFunctionLinearApproximation getLinearApproximation(scalar_t time, const vector_t& state,
                                                           const PreComputation& preComputation) const override;

 private:
  std::pair<vector_t, quaternion_t> transformToWorldFrame(
    const vector_t& position_in_base,      // base_link下的位置
    const quaternion_t& orientation_in_base,// base_link下的姿态
    const pinocchio::Model& model,         // pinocchio模型
    const pinocchio::Data& data            // pinocchio数据
  ) const;
  TrunkEndEffectorConstraint(const TrunkEndEffectorConstraint& other) = default;
  std::pair<vector_t, quaternion_t> interpolateEndEffectorPose(scalar_t time) const;
  std::pair<vector_t, quaternion_t> interpolateEndEffectorPoseExtend(scalar_t time) const;

  Eigen::Quaternion<scalar_t> clampYRotation(const Eigen::Quaternion<scalar_t>& quat, scalar_t maxAngleDeg);

  /** Cached pointer to the pinocchio end effector kinematics. Is set to nullptr if not used. */
  PinocchioEndEffectorKinematics* pinocchioEEKinPtr_ = nullptr;

  vector3_t eeDesiredPosition_;
  quaternion_t eeDesiredOrientation_;
  std::unique_ptr<EndEffectorKinematics<scalar_t>> endEffectorKinematicsPtr_;
  const SwitchedModelReferenceManager* referenceManagerPtr_;

  // each EE of a constraint/cost is associated with a Buffer in the ReferenceManager, the user has to define
  // a unique endEffectorBufferIndex_ >=0 that identifies this buffer.
  const int endEffectorBufferIndex_;

  // base frame used to transform the desired EE pose into world frame (default "base_link")
  const std::string baseFrame_;
 
  void clearJacobianBlock(VectorFunctionLinearApproximation& approximation, 
                        const ChainConfig& chain) const {
    approximation.dfdx.block(0, chain.stateOffset, 6, chain.stateDim).setZero();
  }

  ControlMode controlMode_ = ControlMode::QuickFollow;
  std::vector<ChainConfig> chainConfigs_;
};

}  // namespace mobile_manipulator
}  // namespace ocs2

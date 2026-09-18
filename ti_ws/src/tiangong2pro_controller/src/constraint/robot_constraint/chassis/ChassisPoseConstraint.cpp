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
#include <tiangong2pro_controller/constraint/robot_constraint/chassis/ChassisPoseConstraint.h>
#include <ocs2_robotic_tools/common/RotationTransforms.h>
#include <ocs2_core/misc/LinearInterpolation.h>

namespace ocs2 {
namespace mobile_manipulator {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
ChassisPoseConstraint::ChassisPoseConstraint(const SwitchedModelReferenceManager& referenceManager, const int& endEffectorBufferIndex)
    : StateConstraint(ConstraintOrder::Linear),
    //   endEffectorKinematicsPtr_(endEffectorKinematics.clone()),
      referenceManagerPtr_(&referenceManager),
      endEffectorBufferIndex_(endEffectorBufferIndex) {
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
size_t ChassisPoseConstraint::getNumConstraints(scalar_t time) const {
  return 3;
}

std::vector<double> ChassisPoseConstraint::quaternionToRPY(const Eigen::Quaterniond& q) const {
    // Convert quaternion to rotation matrix
    Eigen::Matrix3d rotationMatrix = q.toRotationMatrix();

    // Extract RPY angles from the rotation matrix
    double roll = std::atan2(rotationMatrix(2, 1), rotationMatrix(2, 2)); // Roll
    double pitch = std::asin(-rotationMatrix(2, 0)); // Pitch
    double yaw = std::atan2(rotationMatrix(1, 0), rotationMatrix(0, 0)); // Yaw
    return {roll, pitch, yaw};
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
vector_t ChassisPoseConstraint::getValue(scalar_t time, const vector_t& state, const PreComputation& preComputation) const {

  const auto desiredPositionOrientation = interpolateEndEffectorPoseExtend(time);

  vector_t constraint(3);
  vector3_t positions = vector3_t(state[0], state[1], 0.0);
  constraint.head<2>() = positions.head<2>() - desiredPositionOrientation.first.head<2>();

  scalar_t yaw = state[2];
  Eigen::AngleAxis<scalar_t> aaYaw(yaw, Eigen::Vector3d::UnitZ());
  quaternion_t currentQuat(aaYaw);
  auto desiredQuat = desiredPositionOrientation.second;
  vector3_t yawError = quaternionDistance(currentQuat, desiredQuat);
  constraint[2] = yawError.z();

  if(!referenceManagerPtr_->getContactFlags(ChainNumber::Chassis, time)[0]) {
    constraint.setZero();
  }
  return constraint;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
VectorFunctionLinearApproximation ChassisPoseConstraint::getLinearApproximation(scalar_t time, const vector_t& state,
                                                                                const PreComputation& preComputation) const {

  const auto desiredPositionOrientation = interpolateEndEffectorPoseExtend(time);

  auto approximation = VectorFunctionLinearApproximation(3, state.rows(), 0);
  approximation.setZero(3, state.rows(), 0);

  vector3_t positions = vector3_t(state[0], state[1], 0.0);
  approximation.f.head<2>() = positions.head<2>() - desiredPositionOrientation.first.head<2>();

  scalar_t yaw = state[2];
  Eigen::AngleAxis<scalar_t> aaYaw(yaw, Eigen::Vector3d::UnitZ());
  quaternion_t currentQuat(aaYaw);
  auto desiredQuat = desiredPositionOrientation.second;
  vector3_t yawError = quaternionDistance(currentQuat, desiredQuat);
  // constraint[2] = std::atan2(std::sin(delta_yaw),std::cos(delta_yaw));
  approximation.f[2]  = yawError.z();
  
  auto J = quaternionDistanceJacobian(currentQuat, desiredQuat);
  auto dQuat_dYaw = Eigen::Matrix<scalar_t, 4, 1>();
  dQuat_dYaw << 0,
              0,
              0.5 * std::cos(yaw / 2),
              -0.5 * std::sin(yaw / 2);
  scalar_t dError_dYaw = J.row(2) * dQuat_dYaw; 


  approximation.dfdx.topLeftCorner(3,3) = Eigen::Matrix<ocs2::scalar_t, 3, 3>::Identity();
  approximation.dfdx(2,2) = dError_dYaw;

  if(!referenceManagerPtr_->getContactFlags(ChainNumber::Chassis, time)[0]) {
    approximation.dfdx.setZero();
  }
  return approximation;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
auto ChassisPoseConstraint::interpolateEndEffectorPose(scalar_t time) const -> std::pair<vector_t, quaternion_t> {
  const auto& targetTrajectories = referenceManagerPtr_->getTargetTrajectories();
  const auto& timeTrajectory = targetTrajectories.timeTrajectory;
  const auto& stateTrajectory = targetTrajectories.stateTrajectory;

  vector_t position;
  quaternion_t orientation;

  if (stateTrajectory.size() > 1) {
    // Normal interpolation case
    int index;
    scalar_t alpha;
    std::tie(index, alpha) = LinearInterpolation::timeSegment(time, timeTrajectory);

    const auto& lhs = stateTrajectory[index];
    const auto& rhs = stateTrajectory[index + 1];
    const quaternion_t q_lhs(lhs.tail<4>());
    const quaternion_t q_rhs(rhs.tail<4>());

    position = alpha * lhs.head<3>() + (1.0 - alpha) * rhs.head<3>();
    orientation = q_lhs.slerp((1.0 - alpha), q_rhs);
  } else {  // stateTrajectory.size() == 1
    position = stateTrajectory.front().head<3>();
    orientation = quaternion_t(stateTrajectory.front().tail<4>());
  }

  return {position, orientation};
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
auto ChassisPoseConstraint::interpolateEndEffectorPoseExtend(scalar_t time) const -> std::pair<vector_t, quaternion_t> {
  const auto& targetTrajectories = referenceManagerPtr_->getFrameTargetTrajectories(endEffectorBufferIndex_);
  const auto& timeTrajectory = targetTrajectories.timeTrajectory;
  const auto& stateTrajectory = targetTrajectories.stateTrajectory;

  vector_t position;
  quaternion_t orientation;

  if (stateTrajectory.size() > 1) {
    // Normal interpolation case
    int index;
    scalar_t alpha;
    std::tie(index, alpha) = LinearInterpolation::timeSegment(time, timeTrajectory);

    const auto& lhs = stateTrajectory[index];
    const auto& rhs = stateTrajectory[index + 1];
    const quaternion_t q_lhs(lhs.tail<4>());
    const quaternion_t q_rhs(rhs.tail<4>());

    position = alpha * lhs.head<3>() + (1.0 - alpha) * rhs.head<3>();
    orientation = q_lhs.slerp((1.0 - alpha), q_rhs);
  } else {  // stateTrajectory.size() == 1
    position = stateTrajectory.front().head<3>();
    orientation = quaternion_t(stateTrajectory.front().tail<4>());
  }

  return {position, orientation};
}

scalar_t ChassisPoseConstraint::normalizeAngle(scalar_t angle) const{
    angle = fmod(angle + M_PI, 2 * M_PI);
    if (angle < 0) {
        angle += 2 * M_PI;
    }
    return angle - M_PI;
}

}  // namespace mobile_manipulator
}  // namespace ocs2

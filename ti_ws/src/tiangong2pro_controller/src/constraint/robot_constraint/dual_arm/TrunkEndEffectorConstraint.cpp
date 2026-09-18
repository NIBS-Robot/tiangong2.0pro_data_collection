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

#include <tiangong2pro_controller/MobileManipulatorPreComputation.h>
#include <tiangong2pro_controller/constraint/robot_constraint/dual_arm/TrunkEndEffectorConstraint.h>

#include <ocs2_core/misc/LinearInterpolation.h>

namespace ocs2 {
namespace mobile_manipulator {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
// TrunkEndEffectorConstraint::TrunkEndEffectorConstraint(const EndEffectorKinematics<scalar_t>& endEffectorKinematics,
//                                              const ReferenceManager& referenceManager)
//     : StateConstraint(ConstraintOrder::Linear),
//       endEffectorKinematicsPtr_(endEffectorKinematics.clone()),
//       referenceManagerPtr_(&referenceManager) {
//   if (endEffectorKinematics.getIds().size() != 1) {
//     throw std::runtime_error("[TrunkEndEffectorConstraint] endEffectorKinematics has wrong number of end effector IDs.");
//   }
//   pinocchioEEKinPtr_ = dynamic_cast<PinocchioEndEffectorKinematics*>(endEffectorKinematicsPtr_.get());
// }

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
TrunkEndEffectorConstraint::TrunkEndEffectorConstraint(const EndEffectorKinematics<scalar_t>& endEffectorKinematics,
                                             const SwitchedModelReferenceManager& referenceManager, const int& endEffectorBufferIndex,const ControlMode controlMode,
                                             const std::string& baseFrame)
    : StateConstraint(ConstraintOrder::Linear),
      endEffectorKinematicsPtr_(endEffectorKinematics.clone()),
      referenceManagerPtr_(&referenceManager),
      endEffectorBufferIndex_(endEffectorBufferIndex),
      controlMode_(controlMode),
      baseFrame_(baseFrame) {
        if (endEffectorKinematics.getIds().size() != 1) {
    throw std::runtime_error("[TrunkEndEffectorConstraint] endEffectorKinematics has wrong number of end effector IDs.");
  }
  pinocchioEEKinPtr_ = dynamic_cast<PinocchioEndEffectorKinematics*>(endEffectorKinematicsPtr_.get());
  chainConfigs_ = referenceManagerPtr_->getControlStrategy()->getChainConfigs();
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
bool TrunkEndEffectorConstraint::isActive(scalar_t time) const {

  const auto cur_mode = referenceManagerPtr_->getControlStrategy()->getChainControlMode(chainNumber2String(endEffectorBufferIndex_));
  if(controlMode_ == ControlMode::SlowFollow && cur_mode.control_mode != controlMode_) {
    return false;
  }
  if(controlMode_ != ControlMode::SlowFollow && cur_mode.control_mode == ControlMode::SlowFollow) {
    return false;
  }
  return true;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
size_t TrunkEndEffectorConstraint::getNumConstraints(scalar_t time) const {
  return 6;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
vector_t TrunkEndEffectorConstraint::getValue(scalar_t time, const vector_t& state, const PreComputation& preComputation) const {
  // PinocchioEndEffectorKinematics requires pre-computation with shared PinocchioInterface.
  if (pinocchioEEKinPtr_ != nullptr) {
    const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
    pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
  }

  // const auto desiredPositionOrientation = interpolateEndEffectorPose(time);
  // const auto desiredPositionOrientation = interpolateEndEffectorPoseExtend(time);
  const auto desiredPositionOrientationWorld  = interpolateEndEffectorPoseExtend(time);
  const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
  const auto& pinocchioInterface = preCompMM.getPinocchioInterface();
  auto& model = pinocchioInterface.getModel();
  auto& data = pinocchioInterface.getData();
  
  //转换到世界坐标系
  const auto desiredPositionOrientation = transformToWorldFrame(desiredPositionOrientationWorld.first, desiredPositionOrientationWorld.second, model, data);

  vector_t state_tmp = state;
  // state_tmp.head<3>().setZero();

  vector_t constraint(6);
  constraint.head<3>() = endEffectorKinematicsPtr_->getPosition(state_tmp).front() - desiredPositionOrientation.first;
  constraint.tail<3>() = endEffectorKinematicsPtr_->getOrientationError(state_tmp, {desiredPositionOrientation.second}).front();

  // Clear constraint if end effector is not in contact
  if (endEffectorBufferIndex_ < 3 && !referenceManagerPtr_->getContactFlags(endEffectorBufferIndex_, time)[0]) {
    constraint.setZero();
  }
  return constraint;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
VectorFunctionLinearApproximation TrunkEndEffectorConstraint::getLinearApproximation(scalar_t time, const vector_t& state,
                                                                                const PreComputation& preComputation) const {
  // PinocchioEndEffectorKinematics requires pre-computation with shared PinocchioInterface.
  if (pinocchioEEKinPtr_ != nullptr) {
    const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
    pinocchioEEKinPtr_->setPinocchioInterface(preCompMM.getPinocchioInterface());
  }

  // const auto desiredPositionOrientation = interpolateEndEffectorPose(time);
  // const auto desiredPositionOrientation = interpolateEndEffectorPoseExtend(time);
  const auto desiredPositionOrientationWorld  = interpolateEndEffectorPoseExtend(time);
  const auto& preCompMM = cast<MobileManipulatorPreComputation>(preComputation);
  const auto& pinocchioInterface = preCompMM.getPinocchioInterface();
  auto& model = pinocchioInterface.getModel();
  auto& data = pinocchioInterface.getData();
  
  //转换到世界坐标系
  const auto desiredPositionOrientation = transformToWorldFrame(desiredPositionOrientationWorld.first, desiredPositionOrientationWorld.second, model, data);

  auto approximation = VectorFunctionLinearApproximation(6, state.rows(), 0);

  vector_t state_tmp = state;
  // state_tmp.head<3>().setZero();
  
  const auto eePosition = endEffectorKinematicsPtr_->getPositionLinearApproximation(state_tmp).front();
  approximation.f.head<3>() = eePosition.f - desiredPositionOrientation.first;
  approximation.dfdx.topRows<3>() = eePosition.dfdx;

  const auto eeOrientationError =
      endEffectorKinematicsPtr_->getOrientationErrorLinearApproximation(state_tmp, {desiredPositionOrientation.second}).front();
  approximation.f.tail<3>() = eeOrientationError.f;
  approximation.dfdx.bottomRows<3>() = eeOrientationError.dfdx;
  // approximation.dfdx.topLeftCorner(6, 3).setZero();

  // Clear Jacobian for current end effector if not in contact
  if (endEffectorBufferIndex_ < 3 && !referenceManagerPtr_->getContactFlags(endEffectorBufferIndex_, time)[0]) {
    approximation.dfdx.setZero();
  }

  // Clear Jacobian blocks for disabled chains
  for (const auto& chain : chainConfigs_) {
    if (!referenceManagerPtr_->getContactFlags(chain.index, time)[1] && chain.index != endEffectorBufferIndex_) {
      clearJacobianBlock(approximation, chain);
    }
  }
  return approximation;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
auto TrunkEndEffectorConstraint::interpolateEndEffectorPose(scalar_t time) const -> std::pair<vector_t, quaternion_t> {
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
auto TrunkEndEffectorConstraint::interpolateEndEffectorPoseExtend(scalar_t time) const -> std::pair<vector_t, quaternion_t> {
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
    position[2] = std::max(0.2, std::min(position[2], 0.95));

    orientation = quaternion_t(stateTrajectory.front().tail<4>());
    // orientation = clampYRotation(orientation, 10.0);
  
  // 转换为弧度
  scalar_t maxAngleRad = 20.0 * M_PI / 180.0;
  scalar_t minAngleRad = -5.0 * M_PI / 180.0;
  
  // 归一化四元数
  scalar_t norm = std::sqrt(orientation.w()*orientation.w() + orientation.x()*orientation.x()
                            + orientation.y()*orientation.y() + orientation.z()*orientation.z());
  scalar_t w = orientation.w() / norm;
  scalar_t y = orientation.y() / norm;
  
  // 提取Y轴旋转角度
  scalar_t currentAngle = 2.0 * std::atan2(y, w);
  
  // 限制角度
  scalar_t clampedAngle = std::max(minAngleRad, std::min(maxAngleRad, currentAngle));
  
  // 重构四元数
  scalar_t halfAngle = clampedAngle * 0.5;
  orientation = Eigen::Quaternion<scalar_t>(std::cos(halfAngle), 0.0, std::sin(halfAngle), 0.0);

  }

  return {position, orientation};
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
Eigen::Quaternion<scalar_t> TrunkEndEffectorConstraint::clampYRotation(const Eigen::Quaternion<scalar_t>& quat, scalar_t maxAngleDeg) {
  // 转换为弧度
  scalar_t maxAngleRad = maxAngleDeg * M_PI / 180.0;
  
  // 归一化四元数
  scalar_t norm = std::sqrt(quat.w()*quat.w() + quat.x()*quat.x() + quat.y()*quat.y() + quat.z()*quat.z());
  scalar_t w = quat.w() / norm;
  scalar_t y = quat.y() / norm;
  
  // 提取Y轴旋转角度
  scalar_t currentAngle = 2.0 * std::atan2(y, w);
  
  // 限制角度
  scalar_t clampedAngle = std::max(-maxAngleRad, std::min(maxAngleRad, currentAngle));
  
  // 重构四元数
  scalar_t halfAngle = clampedAngle * 0.5;
  return Eigen::Quaternion<scalar_t>(std::cos(halfAngle), 0.0, std::sin(halfAngle), 0.0);
}
std::pair<vector_t, quaternion_t> TrunkEndEffectorConstraint::transformToWorldFrame(
    const vector_t &position_in_base, const quaternion_t &orientation_in_base,
    const pinocchio::Model &model, const pinocchio::Data &data) const{
    // 获取base帧在世界坐标系下的变换
    const auto world_M_base = data.oMf[model.getFrameId(baseFrame_)];

    // 将动态向量转换为固定大小的Vector3
    typename pinocchio::SE3::Vector3 fixed_position = position_in_base.head<3>();

    // 创建base_link坐标系下的SE3变换
    pinocchio::SE3 desired_M_base = pinocchio::SE3(
        orientation_in_base.matrix(),  // 使用四元数的旋转矩阵表示
        fixed_position                 // 使用固定大小的Vector3
    );

    // 转换到世界坐标系
    pinocchio::SE3 desired_M_world = world_M_base * desired_M_base;
    // pinocchio::SE3 desired_M_world = world_M_base.act(desired_M_base);

    // 返回世界坐标系下的位置和姿态
    vector_t position_world(3);
    position_world = desired_M_world.translation();
    return {
        position_world,
        quaternion_t(desired_M_world.rotation())
    };
}

}  // namespace mobile_manipulator
}  // namespace ocs2

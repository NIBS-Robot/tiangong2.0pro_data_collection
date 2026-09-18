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
Copyright (c) 2025, Astra Intelligence Pte. Ltd. All rights reserved.
******************************************************************************/

#include <pinocchio/fwd.hpp>

#include <pinocchio/algorithm/frames-derivatives.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>

#include <ocs2_robotic_tools/common/AngularVelocityMapping.h>
#include <ocs2_robotic_tools/common/RotationTransforms.h>
#include <ocs2_robotic_tools/common/SkewSymmetricMatrix.h>

#include "tiangong2pro_controller/kinematics/PinocchioWholeBodyKinematics.h"
#include "tiangong2pro_controller/MobileManipulatorPinocchioMapping.h"
namespace ocs2 {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
PinocchioWholeBodyKinematics::PinocchioWholeBodyKinematics(const PinocchioInterface& pinocchioInterface,
                                                               const PinocchioStateInputMapping<scalar_t>& mapping)
    : pinocchioInterfacePtr_(nullptr), mappingPtr_(mapping.clone()) {
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
PinocchioWholeBodyKinematics::PinocchioWholeBodyKinematics(const PinocchioWholeBodyKinematics& rhs)
    : WholeBodyKinematics<scalar_t>(rhs),
      pinocchioInterfacePtr_(nullptr),
      mappingPtr_(rhs.mappingPtr_->clone()) {}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
PinocchioWholeBodyKinematics* PinocchioWholeBodyKinematics::clone() const {
  return new PinocchioWholeBodyKinematics(*this);
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
auto PinocchioWholeBodyKinematics::getMass(const vector_t& state) const -> vector3_t  {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::Data& data = pinocchioInterfacePtr_->getData();
  vector3_t position;
  position << data.com[0][0], data.com[0][1], data.com[0][2];

  return position;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::vector<VectorFunctionLinearApproximation> PinocchioWholeBodyKinematics::getMassLinearApproximation(const vector_t& state) const {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::ReferenceFrame rf = pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED;
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();
  // const pinocchio::Data& data = pinocchioInterfacePtr_->getData();
  // TODO(mspieler): Need to copy here because getFrameJacobian() modifies data. Will be fixed in pinocchio version 3.
  const pinocchio::Data data = pinocchio::Data(pinocchioInterfacePtr_->getData());

  std::vector<VectorFunctionLinearApproximation> positions;

  matrix_t J = matrix_t::Zero(3, model.nq);
  J = data.Jcom;

  VectorFunctionLinearApproximation pos;
  vector3_t position;
  position << data.com[0][0], data.com[0][1], data.com[0][2];
  pos.f = position;
  // pos.dfdx = J.eval();
	std::tie(pos.dfdx, std::ignore) = mappingPtr_->getOcs2Jacobian(state, J.topRows<3>(), matrix_t::Zero(3, model.nv));
  positions.emplace_back(std::move(pos));
  
  return positions;
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
auto PinocchioWholeBodyKinematics::getTrunkPosition(const vector_t& state) const -> vector3_t {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::Data& data = pinocchioInterfacePtr_->getData();
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();

  pinocchio::FrameIndex base_frame_id = model.getFrameId("base_link");
  pinocchio::FrameIndex frame_id = model.getFrameId("trunk_4_link");
  
  std::vector<vector3_t> positions;
  positions.emplace_back(data.oMf[frame_id].translation());
  // 获取trunk_4_link在base_link坐标系中的位置
  return data.oMf[base_frame_id].actInv(data.oMf[frame_id].translation());
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::vector<VectorFunctionLinearApproximation> PinocchioWholeBodyKinematics::getTrunkPositionLinearApproximation(const vector_t& state) const {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::ReferenceFrame rf = pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED;
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();
  pinocchio::Data data = pinocchio::Data(pinocchioInterfacePtr_->getData());

  std::vector<VectorFunctionLinearApproximation> positions;

	matrix_t J = matrix_t::Zero(6, model.nq);
  pinocchio::FrameIndex base_frame_id = model.getFrameId("base_link");
	pinocchio::FrameIndex frameId = model.getFrameId("trunk_4_link");
	pinocchio::getFrameJacobian(model, data, frameId, rf, J);

	VectorFunctionLinearApproximation pos;
	pos.f = data.oMf[base_frame_id].actInv(data.oMf[frameId].translation());
	std::tie(pos.dfdx, std::ignore) = mappingPtr_->getOcs2Jacobian(state, J.topRows<3>(), matrix_t::Zero(3, model.nv));
  auto* derivedPtr = dynamic_cast<const mobile_manipulator::MobileManipulatorPinocchioMappingTpl<scalar_t>*>(mappingPtr_.get());
  if(derivedPtr && derivedPtr->getManipulatorModelInfo().chassisDim > 0) {
		pos.dfdx.row(0).head<3>() = matrix_t::Zero(1, 3);
		pos.dfdx.row(1).head<3>() = matrix_t::Zero(1, 3);
    pos.dfdx.row(2).head<3>() = matrix_t::Zero(1, 3);
	}
  positions.emplace_back(std::move(pos));

  return positions;
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
auto PinocchioWholeBodyKinematics::getTrunkOrientation(const vector_t& state) const -> vector3_t {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::Data& data = pinocchioInterfacePtr_->getData();
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();

  // 获取坐标系索引
  const pinocchio::FrameIndex base_id = model.getFrameId("base_link");
  const pinocchio::FrameIndex trunk_id = model.getFrameId("trunk_4_link");

  // 获取位姿变换
  const pinocchio::SE3& T_base_world = data.oMf[base_id];  // 基座在世界坐标系中的位姿
  const pinocchio::SE3& T_trunk_world = data.oMf[trunk_id]; // 躯干在世界坐标系中的位姿
  // 计算躯干在基座坐标系中的相对位姿
  const pinocchio::SE3 T_trunk_base = T_base_world.actInv(T_trunk_world);
  // 转换为相对四元数
  const Eigen::Quaterniond q_trunk_base = matrixToQuaternion(T_trunk_base.rotation());
  // 计算相对于基座坐标系的姿态误差（基座自身四元数应为单位四元数）
  const vector3_t error = quaternionDistance(q_trunk_base, Eigen::Quaterniond::Identity());
  return error;
}
/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::vector<VectorFunctionLinearApproximation> PinocchioWholeBodyKinematics::getTrunkOrientationLinearApproximation(const vector_t& state) const {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::ReferenceFrame rf = pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED;
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();
  pinocchio::Data data = pinocchio::Data(pinocchioInterfacePtr_->getData());

  std::vector<VectorFunctionLinearApproximation> errors;
	VectorFunctionLinearApproximation err;
  pinocchio::FrameIndex base_id = model.getFrameId("base_link");
	pinocchio::FrameIndex trunk_id = model.getFrameId("trunk_4_link");

  const pinocchio::SE3& T_base_world = data.oMf[base_id];  // 基座在世界系的位姿
  const pinocchio::SE3& T_trunk_world = data.oMf[trunk_id]; // 躯干在世界系的位姿
  const pinocchio::SE3 T_trunk_base = T_base_world.actInv(T_trunk_world); // 躯干在基座系的相对位姿

  const Eigen::Quaterniond q_trunk_base = matrixToQuaternion(T_trunk_base.rotation());
  const vector3_t error = quaternionDistance(q_trunk_base, Eigen::Quaterniond::Identity());
  err.f = error;

  matrix_t J = matrix_t::Zero(6, model.nq);
  pinocchio::getFrameJacobian(model, data, trunk_id, rf, J);
  const matrix_t J_angular_world = J.bottomRows(3);
  // 2. 转换到 base_link 系
  const Eigen::Matrix3d R_world_base = data.oMf[base_id].rotation().transpose();
  const matrix_t J_angular_base = R_world_base * J_angular_world;


  const matrix_t J_error = quaternionDistanceJacobian(q_trunk_base, Eigen::Quaterniond::Identity())
                          * angularVelocityToQuaternionTimeDerivative(q_trunk_base) 
                          * J_angular_base;
  std::tie(err.dfdx, std::ignore) = mappingPtr_->getOcs2Jacobian(state, J_error,matrix_t::Zero(3, model.nv));
  // TODO 注释掉对底盘的梯度
  errors.emplace_back(std::move(err));
  return errors;
}


/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
auto PinocchioWholeBodyKinematics::getTrunk2Position(const vector_t& state) const -> vector3_t {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::Data& data = pinocchioInterfacePtr_->getData();
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();

  // 获取base_link和trunk_2_link的frame ID
  pinocchio::FrameIndex base_frame_id = model.getFrameId("base_link");
  pinocchio::FrameIndex trunk2_frame_id = model.getFrameId("trunk_2_link");
  
  // 获取trunk_2_link在base_link坐标系中的位置
  return data.oMf[base_frame_id].actInv(data.oMf[trunk2_frame_id].translation());
}
/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::vector<VectorFunctionLinearApproximation> PinocchioWholeBodyKinematics::getTrunk2PositionLinearApproximation(const vector_t& state) const {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::ReferenceFrame rf = pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED;
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();
  pinocchio::Data data = pinocchio::Data(pinocchioInterfacePtr_->getData());

  std::vector<VectorFunctionLinearApproximation> positions;

	matrix_t J = matrix_t::Zero(6, model.nq);
	pinocchio::FrameIndex frameId = model.getFrameId("trunk_2_link");
	pinocchio::getFrameJacobian(model, data, frameId, rf, J);

	VectorFunctionLinearApproximation pos;
	pos.f = data.oMf[frameId].translation();
	std::tie(pos.dfdx, std::ignore) = mappingPtr_->getOcs2Jacobian(state, J.topRows<3>(), matrix_t::Zero(3, model.nv));
  auto* derivedPtr = dynamic_cast<const mobile_manipulator::MobileManipulatorPinocchioMappingTpl<scalar_t>*>(mappingPtr_.get());
  if(derivedPtr && derivedPtr->getManipulatorModelInfo().chassisDim > 0) {
		pos.dfdx.row(0).head<3>() = matrix_t::Zero(1, 3);
		pos.dfdx.row(1).head<3>() = matrix_t::Zero(1, 3);
    pos.dfdx.row(2).head<3>() = matrix_t::Zero(1, 3);
	}
  positions.emplace_back(std::move(pos));

  return positions;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
auto PinocchioWholeBodyKinematics::getBasePosition(const vector_t& state) const -> vector3_t {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::Data& data = pinocchioInterfacePtr_->getData();
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();

  pinocchio::FrameIndex frame_id = model.getFrameId("base_link");
  
  std::vector<vector3_t> positions;
  positions.emplace_back(data.oMf[frame_id].translation());
  return data.oMf[frame_id].translation();
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::vector<VectorFunctionLinearApproximation> PinocchioWholeBodyKinematics::getBasePositionLinearApproximation(const vector_t& state) const {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::ReferenceFrame rf = pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED;
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();
  pinocchio::Data data = pinocchio::Data(pinocchioInterfacePtr_->getData());

  std::vector<VectorFunctionLinearApproximation> positions;

	matrix_t J = matrix_t::Zero(6, model.nq);
	pinocchio::FrameIndex frameId = model.getFrameId("base_link");
	pinocchio::getFrameJacobian(model, data, frameId, rf, J);

	VectorFunctionLinearApproximation pos;
	pos.f = data.oMf[frameId].translation();
	std::tie(pos.dfdx, std::ignore) = mappingPtr_->getOcs2Jacobian(state, J.topRows<3>(), matrix_t::Zero(3, model.nv));
	positions.emplace_back(std::move(pos));

  return positions;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
auto PinocchioWholeBodyKinematics::getTrunk3Position(const vector_t& state) const -> vector3_t {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::Data& data = pinocchioInterfacePtr_->getData();
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();

  // 获取base_link和trunk_3_link的frame ID
  pinocchio::FrameIndex base_frame_id = model.getFrameId("base_link");
  pinocchio::FrameIndex trunk3_frame_id = model.getFrameId("trunk_3_link");
  
  // 获取trunk_3_link在base_link坐标系中的位置
  return data.oMf[base_frame_id].actInv(data.oMf[trunk3_frame_id].translation());
}
/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::vector<VectorFunctionLinearApproximation> PinocchioWholeBodyKinematics::getTrunk3PositionLinearApproximation(const vector_t& state) const {
  if (pinocchioInterfacePtr_ == nullptr) {
    throw std::runtime_error("[PinocchioWholeBodyKinematics] pinocchioInterfacePtr_ is not set. Use setPinocchioInterface()");
  }

  const pinocchio::ReferenceFrame rf = pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED;
  const pinocchio::Model& model = pinocchioInterfacePtr_->getModel();
  pinocchio::Data data = pinocchio::Data(pinocchioInterfacePtr_->getData());

  std::vector<VectorFunctionLinearApproximation> positions;

	matrix_t J = matrix_t::Zero(6, model.nq);
	pinocchio::FrameIndex frameId = model.getFrameId("trunk_3_link");
	pinocchio::getFrameJacobian(model, data, frameId, rf, J);

	VectorFunctionLinearApproximation pos;
	pos.f = data.oMf[frameId].translation();
	std::tie(pos.dfdx, std::ignore) = mappingPtr_->getOcs2Jacobian(state, J.topRows<3>(), matrix_t::Zero(3, model.nv));
  auto* derivedPtr = dynamic_cast<const mobile_manipulator::MobileManipulatorPinocchioMappingTpl<scalar_t>*>(mappingPtr_.get());
  if(derivedPtr && derivedPtr->getManipulatorModelInfo().chassisDim > 0) {
		pos.dfdx.row(0).head<3>() = matrix_t::Zero(1, 3);
		pos.dfdx.row(1).head<3>() = matrix_t::Zero(1, 3);
    pos.dfdx.row(2).head<3>() = matrix_t::Zero(1, 3);
	}
  positions.emplace_back(std::move(pos));

  return positions;
}

}

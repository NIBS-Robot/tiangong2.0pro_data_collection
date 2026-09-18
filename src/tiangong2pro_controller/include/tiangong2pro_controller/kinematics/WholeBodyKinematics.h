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

#include <string>
#include <vector>

#include <string>
#include <utility>

#include <ocs2_core/Types.h>

namespace ocs2 {

/**
 * Whole Body Kinematics.aa
 *
 * This class uses caching of computation done on the pinocchio::Data in PinocchiInterface.
 * See in the method documentation which pinocchio functions are required to update pinocchio::Data.
 *
 * Example:
 *   WholeBodyKinematics kinematics(pinocchioInterface, mapping, {"END_EFFECTOR_NAME"});
 *   pinocchio::forwardKinematics(pinocchioInterface.getModel(), pinocchioInterface.getData(), q);
 *   pinocchio::updateFramePlacements(pinocchioInterface.getModel(), pinocchioInterface.getData());
 *   kinematics.setPinocchioInterface(pinocchioInterface);
 *   const auto pos = kinematics.getPosition(x);
 */
template <typename SCALAR_T>
class WholeBodyKinematics {
public:
  using vector3_t = Eigen::Matrix<SCALAR_T, 3, 1>;
  using matrix3x_t = Eigen::Matrix<SCALAR_T, 3, Eigen::Dynamic>;
  using vector_t = Eigen::Matrix<SCALAR_T, Eigen::Dynamic, 1>;
  using quaternion_t = Eigen::Quaternion<SCALAR_T>;

  /** Constructor
   * @param [in] pinocchioInterface: pinocchio interface.
   * @param [in] mapping: mapping from OCS2 to pinocchio state.
   */
  WholeBodyKinematics() = default;

  virtual ~WholeBodyKinematics() = default;
  virtual WholeBodyKinematics* clone() const = 0;
  WholeBodyKinematics& operator=(const WholeBodyKinematics&) = delete;

  virtual vector3_t getMass(const vector_t& state) const;
  virtual std::vector<VectorFunctionLinearApproximation> getMassLinearApproximation(const vector_t& state) const;

  virtual vector3_t getTrunkPosition(const vector_t& state) const;
  virtual std::vector<VectorFunctionLinearApproximation> getTrunkPositionLinearApproximation(
      const vector_t& state) const;

  virtual vector3_t getTrunkOrientation(const vector_t& state) const;
  virtual std::vector<VectorFunctionLinearApproximation> getTrunkOrientationLinearApproximation(
      const vector_t& state) const;

  virtual vector3_t getBasePosition(const vector_t& state) const;
  virtual std::vector<VectorFunctionLinearApproximation> getBasePositionLinearApproximation(
      const vector_t& state) const;

  virtual vector3_t getTrunk2Position(const vector_t& state) const;
  virtual std::vector<VectorFunctionLinearApproximation> getTrunk2PositionLinearApproximation(
      const vector_t& state) const;

  virtual vector3_t getTrunk3Position(const vector_t& state) const;
  virtual std::vector<VectorFunctionLinearApproximation> getTrunk3PositionLinearApproximation(
      const vector_t& state) const;

protected:
  WholeBodyKinematics(const WholeBodyKinematics&) = default;

};

}  // namespace ocs2

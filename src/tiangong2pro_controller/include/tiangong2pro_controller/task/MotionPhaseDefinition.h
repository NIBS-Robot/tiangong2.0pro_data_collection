/******************************************************************************
Copyright (c) 2021, Farbod Farshidian. All rights reserved.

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

#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <boost/property_tree/info_parser.hpp>
#include <boost/property_tree/ptree.hpp>

#include <ocs2_core/misc/LoadData.h>

#include "tiangong2pro_controller/common/Types.h"

namespace ocs2 {
namespace mobile_manipulator {

enum ChainNumber {
  LeftArm = 1,
  RightArm = 0,
  Trunk = 2,
  Chassis = 3
};

struct ChainConfig {
  int index;              // Chain index in contact flags
  int stateOffset;        // Offset in state vector
  int stateDim;          // Dimension in state vector
  std::string name;      // Chain name for debugging
};
/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
inline contact_flag_t modeNumber2StanceLeg(const size_t& modeNumber) {
  contact_flag_t whole_body_model;  // {left_arm point, right_arm point, trunk point, chassis point, left_arm motion, right_arm motion, trunk motion, chassis motion}

  switch (modeNumber) {
    case 0:
      whole_body_model = contact_flag_t{true, true, false, false, true, true, false, false};
      break;  // 0:  dual arm
    case 1:
      whole_body_model = contact_flag_t{true, false, false, false, true, false, true, false};
      break;  // 1:  dual arm & trunk
    case 2:
      whole_body_model = contact_flag_t{true, true, false, false, true, true, false, true};
      break;  // 2:  dual arm & trunk & chassis
    case 3:
      whole_body_model = contact_flag_t{true, true, false, true, true, true, true, true};
      break;  // 3:  dual arm & trunk & single chassis
  }

  return whole_body_model;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
inline size_t stanceLeg2ModeNumber(const contact_flag_t& whole_body_model) {
  // return static_cast<size_t>(stanceLegs[3]) + 2 * static_cast<size_t>(stanceLegs[2]) + 4 * static_cast<size_t>(stanceLegs[1]) +
  //        8 * static_cast<size_t>(stanceLegs[0]);
  return 0;
}

inline std::string checkChainNumber(const std::string chain_name) {
  if (chain_name == "left_arm") {
    return "left_arm";
  } else if (chain_name == "right_arm") {
    return "right_arm";
  } else if (chain_name == "trunk") {
    return "trunk";
  } else if (chain_name == "chassis") {
    return "chassis";
  } else {
    throw std::runtime_error("Invalid chain name");
  }
}
/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
inline std::string chainNumber2String(const size_t& modeNumber) {
  // build the map from mode number to name
  std::map<size_t, std::string> modeToName;
  modeToName[LeftArm] = "left_arm";
  modeToName[RightArm] = "right_arm";
  modeToName[Trunk] = "trunk";
  modeToName[Chassis] = "chassis";

  return modeToName[modeNumber];
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
inline size_t string2ChainNumber(const std::string& modeString) {
  // build the map from name to mode number
  std::map<std::string, size_t> nameToMode;
  nameToMode["left_arm"] = LeftArm;
  nameToMode["right_arm"] = RightArm;
  nameToMode["trunk"] = Trunk;
  nameToMode["chassis"] = Chassis;

  return nameToMode[modeString];
}

}  // namespace mobile_manipulator
}  // end of namespace ocs2
